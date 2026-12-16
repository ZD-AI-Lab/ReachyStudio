"""The wake-word boundary.

V0.1 froze wake words, and this crosses that line deliberately: with no screen
in the interaction loop, something has to decide when a turn begins, and in a
room where several people are talking that cannot be "someone spoke".

Engines are swappable for the same reason TTS and ASR are. The final Chinese
phrase will most likely need a different engine from the one used to measure
how hostile the room is, and that measurement should not have to be redone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True, slots=True)
class Detection:
    phrase: str
    score: float
    at: float                    # monotonic seconds
    #: Direction of arrival when the phrase fired, if the robot reported one.
    #: Speech from the side is usually a conversation the robot is not part of.
    angle_rad: float | None = None


@runtime_checkable
class WakeWordDetector(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    @property
    def frame_samples(self) -> int:
        """How many mono samples the engine wants per call."""
        ...

    def feed(self, frame: "np.ndarray") -> Detection | None:
        """Push one frame of int16 mono audio. Returns a detection or None."""
        ...

    def reset(self) -> None: ...
