"""Who has the microphone.

There is one capture stream from the robot. Everything that listens once — a
conversation turn, the console's recognition test, the MCP listen tool — goes
through `controller.listen`. The wake word listens forever, from underneath.
Two readers on one stream do not share it; each gets whichever chunks it
happens to pull first, so both hear half of every sentence and neither says so.

So there are two kinds of user:

* **Foreground** — listens for a bounded time and must get every sample.
  Waits for the background user to let go, then has the stream to itself.
* **Background** — the wake listener. Holds the stream only while nobody in
  the foreground wants it, checks before every chunk, and steps aside by
  stopping its recording and reporting that it has.

The rule is one-directional on purpose: the background never makes the
foreground wait for more than the moment it takes to notice. A wake word that
cost a conversation turn its first half-second would be a worse robot than one
with no wake word at all.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

#: How long a foreground user waits for the background to let go before it
#: records anyway. The listener checks before every 20ms chunk, so this is a
#: backstop for a listener that is stuck, not an expected delay.
YIELD_TIMEOUT_S = 2.0


class MicrophoneGate:
    def __init__(self) -> None:
        self._wanted = 0
        #: Set while nobody in the foreground wants the stream.
        self._free = asyncio.Event()
        self._free.set()
        #: Set while the background is not recording.
        self._released = asyncio.Event()
        self._released.set()

    # -- foreground --------------------------------------------------------
    @asynccontextmanager
    async def foreground(self):
        self._wanted += 1
        self._free.clear()
        try:
            try:
                await asyncio.wait_for(self._released.wait(), YIELD_TIMEOUT_S)
            except TimeoutError:
                # Recording anyway beats a turn that never starts. The log
                # line is how a stuck listener gets noticed.
                import logging
                logging.getLogger("reachy_claw.microphone").warning(
                    "the background listener did not release the microphone "
                    "within %.1fs; recording anyway", YIELD_TIMEOUT_S,
                )
            yield
        finally:
            self._wanted -= 1
            if self._wanted == 0:
                self._free.set()

    # -- background --------------------------------------------------------
    @property
    def wanted(self) -> bool:
        """Should the background user stop now?"""
        return self._wanted > 0

    def recording(self) -> None:
        """The background user has started its recording."""
        self._released.clear()

    def released(self) -> None:
        """The background user has stopped its recording."""
        self._released.set()

    async def wait_until_free(self) -> None:
        await self._free.wait()
