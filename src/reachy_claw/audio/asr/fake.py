"""An ASR provider that needs no model and no network."""

from __future__ import annotations

import asyncio

import numpy as np

from .base import Transcript


class FakeASR:
    """Returns a canned transcript, or silence for a silent recording."""

    def __init__(
        self,
        text: str = "你好，你看看我手里拿的是什么",
        *,
        latency_s: float = 0.05,
        silence_rms: float = 0.001,
        fail_with: Exception | None = None,
    ) -> None:
        self._text = text
        self._latency_s = latency_s
        self._silence_rms = silence_rms
        self._fail_with = fail_with
        self.calls: list[int] = []
        self.closed = False

    @property
    def name(self) -> str:
        return "fake"

    @property
    def sample_rate(self) -> int:
        return 16000

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        self.calls.append(int(audio.size))
        if self._fail_with is not None:
            raise self._fail_with
        await asyncio.sleep(self._latency_s)

        rms = float(np.sqrt((audio.astype(np.float64) ** 2).mean())) if audio.size else 0.0
        text = "" if rms < self._silence_rms else self._text
        return Transcript(
            text=text,
            language="zh",
            duration_s=audio.size / sample_rate if sample_rate else 0.0,
            latency_ms=self._latency_s * 1000,
        )

    async def aclose(self) -> None:
        self.closed = True
