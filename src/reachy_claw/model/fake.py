"""A vision provider that never leaves the machine.

Used by the tests and by the console before a key is filled in, so every path
around the model can be exercised without a network or an account.
"""

from __future__ import annotations

import time

from .base import Description


class FakeVision:
    name = "fake"

    def __init__(self, text: str = "我看到一面白色的墙，上面挂着一块写满字的白板。") -> None:
        self._text = text
        self.calls: list[tuple[int, str]] = []

    async def describe(self, jpeg: bytes, prompt: str) -> Description:
        started = time.perf_counter()
        self.calls.append((len(jpeg), prompt))
        return Description(
            text=self._text,
            model="fake",
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def aclose(self) -> None:
        return None
