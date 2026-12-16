"""Fall back to a second recogniser when the first cannot be reached.

With both ears and mouth in the cloud, a venue with bad wifi leaves the robot
deaf and mute at once. The local engine is already built and costs nothing to
keep, so a network failure degrades accuracy instead of removing hearing.

Only reachability failures fall through. A recogniser that answers and heard
nothing has done its job, and retrying elsewhere would just spend time to
arrive at the same silence.
"""

from __future__ import annotations

import logging

import numpy as np

from .base import ASRProvider, Transcript

logger = logging.getLogger("reachy_claw.audio.asr.fallback")


class FallbackASR:
    def __init__(self, primary: ASRProvider, backup: ASRProvider) -> None:
        self._primary = primary
        self._backup = backup
        self.fell_back = 0

    @property
    def name(self) -> str:
        return f"{self._primary.name}→{self._backup.name}"

    @property
    def sample_rate(self) -> int:
        # Both must agree, or audio recorded for one would be wrong for the
        # other at exactly the moment things are already going badly.
        if self._primary.sample_rate != self._backup.sample_rate:
            raise ValueError(
                f"{self._primary.name} wants {self._primary.sample_rate}Hz but "
                f"{self._backup.name} wants {self._backup.sample_rate}Hz"
            )
        return self._primary.sample_rate

    async def warmup(self) -> None:
        for provider in (self._primary, self._backup):
            warm = getattr(provider, "warmup", None)
            if warm is not None:
                try:
                    await warm()
                except Exception as exc:
                    logger.warning("warm-up failed for %s: %s", provider.name, exc)

    @property
    def can_stream(self) -> bool:
        return hasattr(self._primary, "open_stream")

    @property
    def continuous_barge_in(self) -> bool:
        """The primary's answer, because the primary is whose stream opens.

        Reading the backup's here would feed the robot's whole reply to a
        metered cloud service for a local fallback's benefit — and the
        fallback only ever hears a whole recording, never a watch.
        """
        return bool(getattr(self._primary, "continuous_barge_in", False))

    async def open_stream(self):
        """The primary's stream. If it fails the listener transcribes the kept
        recording through `transcribe`, which is where falling back happens."""
        return await self._primary.open_stream()

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        try:
            return await self._primary.transcribe(audio, sample_rate)
        except Exception as exc:
            self.fell_back += 1
            logger.warning(
                "%s unavailable (%s); falling back to %s",
                self._primary.name, exc, self._backup.name,
            )
        return await self._backup.transcribe(audio, sample_rate)

    async def aclose(self) -> None:
        for provider in (self._primary, self._backup):
            try:
                await provider.aclose()
            except Exception:
                logger.debug("closing %s failed", provider.name, exc_info=True)
