"""Feeding the robot's speaker.

Sprint 0 measured the output device at 16000 Hz. Providers rarely match that
exactly, so this is the one place rate conversion happens.

Pacing matters as much as format. Pushing faster than real time overruns the
robot's buffer; pushing slower leaves audible gaps. So the sink keeps a fixed
lead ahead of playback and sleeps to hold it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import asyncio
import numpy as np

from ..backend.base import RobotBackend

logger = logging.getLogger("reachy_claw.audio.sink")

#: How often `on_progress` is called while audio is playing. Half a second
#: costs one rearmed timer and keeps any watchdog, however short somebody
#: sets it, from firing under an utterance that is still coming out.
PROGRESS_EVERY_S = 0.5


@dataclass(slots=True)
class PlaybackStats:
    first_audio_ms: float | None = None
    audio_seconds: float = 0.0
    wall_seconds: float = 0.0
    chunks: int = 0
    underruns: int = 0
    gap_seconds: float = 0.0


class AudioSink:
    """Streams PCM to the robot's speaker at real time."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        lead_s: float = 0.25,
        max_seconds: float = 60.0,
        warmup_s: float = 0.25,
    ) -> None:
        self._backend = backend
        self._lead_s = lead_s
        self._max_seconds = max_seconds
        self._warmup_s = warmup_s
        self._rate: int | None = None
        self._channels: int | None = None
        self._device_open = False

    async def prepare(self) -> tuple[int, int]:
        """Query and cache the speaker's format, and warm the resampler.

        Importing scipy costs ~400ms. Paying that on the first utterance would
        land squarely on first-audio latency, which is the number the listener
        actually feels, so it is paid up front instead.
        """
        if self._rate is None or self._channels is None:
            self._rate, self._channels = await self._backend.audio_output_format()
            logger.info("speaker format: %d Hz x %d", self._rate, self._channels)
            await asyncio.to_thread(self._warm_resampler)
        await self._open_device()
        return self._rate, self._channels

    async def _open_device(self) -> None:
        """Open the playback device once and leave it open.

        The SDK's GStreamer appsrc is not ready the instant start_playing()
        returns: pushing immediately makes it log "AppSrc is not initialized"
        and silently drop those samples, so the beginning of every utterance
        was being swallowed. Opening the device per utterance would also put
        that negotiation on the first-audio path, which is the one number a
        listener actually feels. So it is opened once, at startup, and stays
        open until the controller shuts down.
        """
        if self._device_open:
            return
        await self._backend.start_playing()
        await asyncio.sleep(self._warmup_s)
        self._device_open = True
        logger.info("speaker device open")

    async def close(self) -> None:
        if not self._device_open:
            return
        self._device_open = False
        try:
            await self._backend.stop_playing()
        except Exception as exc:
            logger.warning("stop_playing failed: %s", exc)

    @staticmethod
    def _warm_resampler() -> None:
        try:
            from scipy.signal import resample_poly

            resample_poly(np.zeros(64, dtype=np.float32), 2, 3)
        except Exception as exc:  # pragma: no cover
            logger.debug("resampler warm-up skipped: %s", exc)

    async def play(
        self,
        chunks: AsyncIterator[bytes],
        *,
        source_rate: int,
        source_channels: int = 1,
        max_seconds: float | None = None,
        lead_s: float | None = None,
        gain: float = 1.0,
        on_progress=None,
    ) -> PlaybackStats:
        """`max_seconds` and `lead_s` override the defaults for this one call.

        Speech and music want different limits: a sentence longer than a
        minute is a bug, a song shorter than one is a jingle.

        They want different leads too, and for a subtler reason. The lead does
        not affect when sound starts — the first chunk goes out immediately
        either way — it decides how much audio is sitting in the robot ahead
        of the speaker. More of it survives a network hiccup without a gap;
        less of it means a stop takes effect sooner, because what is already
        over there still plays. Measured on this LAN, pushes leave here on
        time to within 6ms, so a gap the listener hears came from the link or
        the robot, and a thicker buffer is the only thing on this side that
        helps.
        """
        # Called every PROGRESS_EVERY_S of playback, so that whoever is
        # watching for a stuck state can tell "still speaking" from "died
        # holding the microphone". Reported on the robot: a story longer than
        # the 30 s speaking watchdog kept talking while the head stopped
        # moving — the state had fallen back to IDLE under it, because
        # nothing said the utterance was still going.
        limit = self._max_seconds if max_seconds is None else max_seconds
        lead = self._lead_s if lead_s is None else lead_s
        gain = max(0.1, min(4.0, float(gain)))
        target_rate, _ = await self.prepare()
        stats = PlaybackStats()
        started = time.perf_counter()
        #: Where the robot's playback of this call would be at audio time 0.
        #: Moves forward whenever the robot has run out of audio to play — a
        #: slow first chunk, or a pause between two sentences still being
        #: synthesised — because the robot does not wait out the gap in its
        #: timeline, it plays the next chunk the moment it arrives. Timed from
        #: `started` alone, a one-second gap left every later push a second
        #: less paced than it should be and the tail wait a second short:
        #: the call returned, and the microphone reopened, while the robot was
        #: still talking.
        origin = started
        last_progress = started
        try:
            async for raw in chunks:
                if not raw:
                    continue
                samples = self._to_float_mono(raw, source_channels)
                if source_rate != target_rate:
                    samples = self._resample(samples, source_rate, target_rate)
                if samples.size == 0:
                    continue
                if gain != 1.0:
                    # Measured, the cloud voice peaks at 0.42-0.48 of full
                    # scale — more than half the range unused, which was being
                    # made up for by running the robot's own speaker near
                    # maximum, where a small driver distorts. Raising it here
                    # and lowering the hardware is the same loudness with less
                    # of it spent on distortion.
                    #
                    # A fixed factor rather than normalising each utterance:
                    # normalising means knowing the peak of the whole sentence
                    # before playing any of it, which costs the streaming
                    # start — first audio would go from 350ms to the length of
                    # a synthesis. The clip below is the safety net for a line
                    # that comes back louder than the ones I measured.
                    samples = np.clip(samples * gain, -0.98, 0.98)

                now = time.perf_counter()
                if stats.audio_seconds < now - origin:
                    gap = now - origin - stats.audio_seconds
                    # Initial synthesis latency is not a playback gap. Ignore
                    # scheduling jitter below 50 ms, but measure real stalls
                    # after speech starts, including stalls within a sentence.
                    if stats.chunks and gap >= 0.05:
                        stats.underruns += 1
                        stats.gap_seconds += gap
                    origin = now - stats.audio_seconds
                await self._backend.push_audio(samples)
                if on_progress is not None and now - last_progress >= PROGRESS_EVERY_S:
                    last_progress = now
                    try:
                        await on_progress()
                    except Exception:
                        logger.debug("progress callback failed", exc_info=True)
                stats.chunks += 1
                if stats.first_audio_ms is None:
                    stats.first_audio_ms = (time.perf_counter() - started) * 1000

                stats.audio_seconds += samples.size / target_rate
                if stats.audio_seconds > limit:
                    logger.warning("playback exceeded %.0fs; stopping", limit)
                    break

                # Hold a fixed lead: never more than lead_s ahead of real time.
                ahead = stats.audio_seconds - (time.perf_counter() - origin)
                if ahead > lead:
                    await asyncio.sleep(ahead - lead)

            # Let the tail actually play out before closing the device.
            remaining = stats.audio_seconds - (time.perf_counter() - origin)
            if remaining > 0:
                await asyncio.sleep(remaining)
        finally:
            stats.wall_seconds = time.perf_counter() - started
        return stats

    # -- conversion -----------------------------------------------------
    @staticmethod
    def _to_float_mono(raw: bytes, channels: int) -> np.ndarray:
        if len(raw) % 2:
            raw = raw[:-1]              # drop a split sample rather than crash
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            usable = (pcm.size // channels) * channels
            pcm = pcm[:usable].reshape(-1, channels).mean(axis=1)
        return pcm

    @staticmethod
    def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        from math import gcd

        divisor = gcd(source_rate, target_rate)
        up, down = target_rate // divisor, source_rate // divisor
        try:
            from scipy.signal import resample_poly

            return resample_poly(samples, up, down).astype(np.float32)
        except ImportError:  # pragma: no cover - scipy ships with the SDK
            n = int(round(samples.size * target_rate / source_rate))
            positions = np.linspace(0, samples.size - 1, n, dtype=np.float64)
            return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)
