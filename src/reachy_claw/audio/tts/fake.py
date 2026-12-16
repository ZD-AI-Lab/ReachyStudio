"""A TTS provider that needs no network, no API key and no model.

This is to speech what FakeBackend is to the robot: it keeps the whole test
suite runnable offline, and it makes first-audio latency testable by letting a
test choose how long the "vendor" takes to produce its first chunk.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator


class FakeTTS:
    """Emits a tone whose length scales with the text."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        first_chunk_delay_s: float = 0.05,
        chunk_ms: int = 40,
        seconds_per_char: float = 0.12,
        fail_with: Exception | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._first_chunk_delay_s = first_chunk_delay_s
        self._chunk_ms = chunk_ms
        self._seconds_per_char = seconds_per_char
        self._fail_with = fail_with
        self.calls: list[str] = []
        self.closed = False

    @property
    def name(self) -> str:
        return "fake"

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def channels(self) -> int:
        return 1

    #: Accepted and ignored: the tone has no speaking rate, and a provider
    #: that raises here would make the setting undebuggable in fake mode.
    speed: float = 1.0
    #: A tone is already at the level it was written at.
    gain: float = 1.0

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        self.calls.append(text)
        if self._fail_with is not None:
            raise self._fail_with

        await asyncio.sleep(self._first_chunk_delay_s)

        total = max(int(self._sample_rate * len(text) * self._seconds_per_char), 1)
        per_chunk = max(int(self._sample_rate * self._chunk_ms / 1000), 1)
        phase = 0.0
        step = 2 * math.pi * 220.0 / self._sample_rate

        emitted = 0
        while emitted < total:
            n = min(per_chunk, total - emitted)
            buf = bytearray()
            for _ in range(n):
                value = int(12000 * math.sin(phase))
                buf += int(value).to_bytes(2, "little", signed=True)
                phase += step
            emitted += n
            yield bytes(buf)
            await asyncio.sleep(0)

    async def aclose(self) -> None:
        self.closed = True
