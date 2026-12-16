"""The TTS boundary.

Streaming is the whole point of this interface. The robot's speaker is fed in
chunks, so a provider that streams lets it start talking a few hundred
milliseconds after the agent decides what to say, instead of after the entire
utterance has been synthesised. For a robot standing in front of someone that
is the difference between "it answered" and "it froze".

Providers exchange **16-bit little-endian PCM**, the format essentially every
TTS API can emit. Rate and channel conversion to whatever the robot's speaker
wants happens once, in AudioSink.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable


@runtime_checkable
class TTSProvider(Protocol):
    """Implemented per vendor. Swapping vendors touches only one file."""

    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int:
        """Rate of the PCM this provider emits."""
        ...

    @property
    def channels(self) -> int: ...

    def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Yield 16-bit PCM chunks as they are synthesised.

        Must yield the first chunk as early as possible: the time to that
        chunk is what the listener actually experiences as latency.

        `instruction` is a plain-language direction for how to say it — "in a
        disappointed tone" — so that the voice can agree with what the robot's
        head and antennas are already doing. A provider that cannot take
        direction ignores it rather than failing: speaking flatly is a
        degraded performance, refusing to speak is a broken robot.
        """
        ...

    async def aclose(self) -> None:
        """Release sockets, sessions or model handles."""
        ...
