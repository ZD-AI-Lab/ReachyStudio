"""The voice that does not need a network.

Thinking, seeing, hearing and speaking all reach a cloud, and at a venue the
network is the thing least likely to hold. Of those four, a mute robot is the
one an audience notices: a robot that cannot think can still nod, and one that
cannot see can say so, but one that cannot speak is a prop.

macOS synthesises speech locally, in Chinese, with no key and no network, and
writes exactly the format the robot's speaker wants — 16 kHz mono 16-bit PCM,
no resampling. The voice is not the cloned one and everybody will hear that.
It is still the difference between a different voice and no voice.

Not streaming: `say` writes a file and then it exists. For a fallback that is
the right trade — the utterance is a second late rather than absent — and the
sink is fed the whole buffer in the chunks it expects.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
import wave
from collections.abc import AsyncIterator
from pathlib import Path

logger = logging.getLogger("reachy_claw.audio.tts.system")

SAMPLE_RATE = 16000
CHANNELS = 1

#: Fed to the sink in slices this size, so the speaker starts before the whole
#: buffer has been handed over and the event loop is never blocked.
_CHUNK_BYTES = 3200          # 100 ms at 16 kHz, 16-bit mono

#: Chinese voices macOS ships, best first. Named rather than discovered so the
#: robot sounds the same on every machine that has them.
_VOICES = ("Tingting", "Meijia", "Sinji", "Li-mu", "Yu-shu")


def available() -> bool:
    return shutil.which("say") is not None


class SystemTTS:
    """macOS `say`. No key, no network, no streaming."""

    def __init__(self, voice: str = "", rate_wpm: int = 165) -> None:
        self._voice = voice
        self._rate = rate_wpm

    @property
    def name(self) -> str:
        return f"say:{self._voice or 'default'}"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def channels(self) -> int:
        return CHANNELS

    async def _pick_voice(self) -> str:
        """The first Chinese voice this machine actually has.

        Asking rather than assuming: the exhibition laptop is not this
        machine, and a voice name that is not installed makes `say` fail with
        a message about the voice rather than saying anything.
        """
        if self._voice:
            return self._voice
        try:
            proc = await asyncio.create_subprocess_exec(
                "say", "-v", "?",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await proc.communicate()
            installed = out.decode(errors="replace")
        except Exception as exc:
            logger.warning("could not list voices: %s", exc)
            installed = ""
        for name in _VOICES:
            if name in installed:
                self._voice = name
                break
        else:
            self._voice = ""      # let `say` use the system default
        logger.info("local voice: %s", self._voice or "(system default)")
        return self._voice

    @property
    def gain(self) -> float:
        """`say` is louder than the cloud voice: measured 0.54-0.71 against
        0.42-0.48, so it needs a smaller lift or it would clip where the other
        one does not."""
        return 1.3

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Synthesise to a file, then hand it over in speaker-sized chunks.

        `instruction` and `pitch` are accepted and ignored — `say` takes no
        direction. Speaking flatly is a degraded performance; refusing to
        speak is a broken robot, and this provider exists for the moment the
        good voice is already unreachable.
        """
        voice = await self._pick_voice()
        with tempfile.TemporaryDirectory(prefix="reachy-say-") as work:
            path = Path(work) / "speech.wav"
            command = ["say", "--file-format=WAVE", "--data-format=LEI16@16000",
                       "-r", str(self._rate), "-o", str(path)]
            if voice:
                command += ["-v", voice]
            command.append(text)

            proc = await asyncio.create_subprocess_exec(
                *command,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
            )
            _out, err = await proc.communicate()
            if proc.returncode != 0 or not path.exists():
                raise RuntimeError(
                    f"say failed: {err.decode(errors='replace').strip()[:200]}"
                )

            def _read() -> bytes:
                with wave.open(str(path)) as handle:
                    if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != CHANNELS:
                        raise RuntimeError(
                            f"say produced {handle.getframerate()}Hz x "
                            f"{handle.getnchannels()}, expected "
                            f"{SAMPLE_RATE}Hz mono"
                        )
                    return handle.readframes(handle.getnframes())

            pcm = await asyncio.to_thread(_read)

        for start in range(0, len(pcm), _CHUNK_BYTES):
            yield pcm[start : start + _CHUNK_BYTES]
            await asyncio.sleep(0)      # never hold the loop through a long line

    async def aclose(self) -> None:
        return None
