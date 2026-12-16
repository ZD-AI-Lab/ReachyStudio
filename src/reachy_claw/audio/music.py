"""Playing music through the robot's own speaker.

Everything expensive happens once, on upload. An MP3 arrives, ffmpeg decodes
it, downmixes to mono, resamples to the speaker's rate and normalises the
loudness, and a plain 16-bit WAV goes to disk. Playing it back is then a file
read: no decoder, no resampler, no vendor call, nothing that can be slow in
front of an audience.

Normalising is not a nicety. A track mastered louder than the robot's own
voice makes the demo lurch between a shout and a mumble, and the fix at that
point is fiddling with the volume between presses.

The head bobbing along is nearly free: the daemon already computes an
audio-reactive wobble and layers it on top of whatever pose the arbiter holds,
so the same switch used while speaking gives music a beat.
"""

from __future__ import annotations

import asyncio
import logging
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from ..backend.base import RobotBackend
from ..core.errors import InvalidArgument
from .sink import AudioSink, PlaybackStats

logger = logging.getLogger("reachy_claw.audio.music")

#: What ffmpeg is asked to produce. The speaker runs at 16kHz, so resampling
#: here means never resampling during playback.
TARGET_RATE = 16000
CHUNK_FRAMES = 3200          # 200ms, small enough for the stop button to bite


class IngestError(RuntimeError):
    """The uploaded file could not be turned into something playable."""


@dataclass(slots=True)
class Ingested:
    seconds: float
    path: Path


@dataclass(slots=True)
class Played:
    stats: PlaybackStats
    #: Recorded, not inferred from how much audio went out. Comparing lengths
    #: would call a track that simply ended early "stopped".
    stopped: bool


async def ingest(
    data: bytes,
    destination: Path,
    *,
    max_seconds: float = 120.0,
    loudness_lufs: float = -16.0,
    rate: int = TARGET_RATE,
) -> Ingested:
    """Decode, downmix, resample, normalise and trim, once.

    `rate` is the speaker's for music, because resampling here means never
    resampling during playback. A recording to clone a voice from is not
    played, it is analysed, and the model that analyses it wants its own rate
    — so that caller passes one.
    """
    if not data:
        raise IngestError("文件是空的")

    destination.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0",
        "-t", f"{max_seconds:.0f}",
        "-ac", "1", "-ar", str(rate),
        "-af", f"loudnorm=I={loudness_lufs}:TP=-1.5:LRA=11",
        "-f", "wav", "-y", str(destination),
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, umask=0o077,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise IngestError(
            "找不到 ffmpeg。上传要靠它解码，装一个：brew install ffmpeg"
        ) from exc

    _, stderr = await process.communicate(data)
    if process.returncode != 0 or not destination.exists():
        detail = stderr.decode("utf-8", "replace").strip().splitlines()
        raise IngestError(
            "ffmpeg 无法解码这个文件"
            + (f"：{detail[-1][:200]}" if detail else "")
        )

    with wave.open(str(destination), "rb") as handle:
        frames = handle.getnframes()
        seconds = frames / handle.getframerate()
    if seconds <= 0.05:
        destination.unlink(missing_ok=True)
        raise IngestError("解码出来几乎没有声音，检查一下这个文件")
    logger.info("ingested %s (%.1fs)", destination.name, seconds)
    return Ingested(seconds=seconds, path=destination)


class Stopped(Exception):
    """Playback ended because someone asked it to."""


class MusicPlayer:
    """One track at a time, stoppable, and never stopped mid-push.

    The first version cancelled the playing task. That is wrong here in two
    ways, and both showed up on hardware within minutes.

    Cancellation lands wherever the task happens to be, including inside the
    SDK's push into the robot's audio chain. This project has already seen
    what a half-initialised chain does: it accepts samples and silently drops
    them, so playback reports success and nothing comes out. So stopping is
    cooperative — a flag the frame reader checks between chunks, which ends
    playback within one chunk and never interrupts a push.

    Tracking is by generation rather than by a task handle, because two
    windows existed where a stop hit nothing and the track it was aimed at
    started anyway. Both were seen on hardware, and both produced the same
    symptom: a track playing that nothing could stop, over which every later
    press pushed audio into a fight it could not win.

    The first window was between "stop whoever is playing" and "start mine".
    The second was longer and worse: a song is announced before it starts, and
    during those two seconds of speech nothing was registered as playing, so a
    stop arrived, found nothing, and the music began immediately afterwards.

    So intent is registered before the announcement — `arm()` — and every stop
    bumps the generation. A play whose generation is stale does not start.
    """

    def __init__(self, sink: AudioSink, backend: RobotBackend) -> None:
        self._sink = sink
        self._backend = backend
        self._lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._playing = False
        self._armed = False
        self._generation = 0

    @property
    def playing(self) -> bool:
        """True from the moment something is committed to play, which includes
        the announcement before a song — otherwise a stop during it is a stop
        against nothing."""
        return self._playing or self._armed

    def arm(self) -> int:
        """Claim the speaker before the announcement, and take a token.

        Pass the token to play(). If a stop lands in between, the token is
        stale and playback never begins.
        """
        self._generation += 1
        self._armed = True
        return self._generation

    async def play(self, path: Path, *, max_seconds: float = 120.0,
                   wobble: bool = True, token: int | None = None,
                   lead_s: float | None = None) -> Played:
        if not path.exists():
            self._armed = False
            raise InvalidArgument(
                f"这首曲子的音频文件不见了：{path.name}",
                remedy="在控制台里把它删掉再重新上传。",
            )
        mine = self.arm() if token is None else token
        # Displace whoever is playing, then wait for the speaker. Holding the
        # lock across the whole of playback is what makes "one track at a
        # time" true rather than merely intended.
        self._stop.set()
        async with self._lock:
            if mine != self._generation:
                # Stopped, or replaced by a later press, while we waited.
                return Played(stats=PlaybackStats(), stopped=True)
            self._stop.clear()
            self._armed = False
            self._playing = True
            if wobble:
                await self._backend.set_wobbling(True)
            try:
                stats = await self._sink.play(
                    _frames(path, self._stop),
                    source_rate=TARGET_RATE,
                    source_channels=1,
                    max_seconds=max_seconds,
                    lead_s=lead_s,
                )
                return Played(stats=stats, stopped=self._stop.is_set())
            finally:
                self._playing = False
                if wobble:
                    await self._backend.set_wobbling(False)

    async def stop(self) -> bool:
        """End playback, and anything committed to start, then wait for the
        speaker to actually be free."""
        if not self.playing:
            return False
        self._generation += 1       # invalidates anything already armed
        self._armed = False
        self._stop.set()
        async with self._lock:      # granted only once playback has returned
            self._stop.clear()
        return True


async def _frames(path: Path, stop: asyncio.Event) -> AsyncIterator[bytes]:
    """Read the WAV in small pieces, off the event loop.

    The stop flag is checked here rather than enforced by cancellation, so
    playback always ends between two pushes.
    """
    handle = wave.open(str(path), "rb")
    try:
        while not stop.is_set():
            chunk = await asyncio.to_thread(handle.readframes, CHUNK_FRAMES)
            if not chunk:
                return
            yield chunk
    finally:
        handle.close()
