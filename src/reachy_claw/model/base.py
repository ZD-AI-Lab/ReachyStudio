"""What the Bridge needs from a vision model.

Deliberately narrow. The robot does not need a chat client; it needs one
sentence about what is in front of it, fast enough that a person watching does
not decide it has crashed. Everything the vendor offers beyond that — long
context, tool calling, grounding — stays out until something actually uses it.

Same shape as TTSProvider and ASRProvider, for the same reason: the provider
is chosen in the console at runtime, so a venue with a blocked endpoint is a
setting to change rather than a build to redo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class Description:
    text: str
    model: str
    latency_ms: float
    #: When the first characters arrived. This is the number that decides
    #: whether speech can start before the model has finished, and measured
    #: it is less than half the total.
    first_token_ms: float | None = None
    #: What the vendor charged us for, when it says. Useful at an exhibition,
    #: where the same button gets pressed a few hundred times in a day.
    input_tokens: int | None = None
    output_tokens: int | None = None
    #: True when the model deliberated before answering. Worth surfacing: it
    #: is the difference between a 1s answer and an 8s one.
    thought: bool = False


@runtime_checkable
class VisionProvider(Protocol):
    name: str

    async def describe(self, jpeg: bytes, prompt: str) -> Description:
        """Describe a JPEG frame in one short sentence.

        Raises a BridgeError subclass on failure; callers turn that into an
        envelope with a remedy, never into silence.
        """
        ...

    async def aclose(self) -> None: ...
