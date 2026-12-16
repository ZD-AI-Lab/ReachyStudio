"""The robot abstraction.

Two rules shape this interface:

1. Nothing above this layer sees a 4x4 matrix, a joint angle or an SDK object.
   Poses are plain degrees; the backend converts.  This is what keeps
   "the agent never touches joints" true all the way down.
2. Every method is async.  The Reachy SDK is synchronous and some of its calls
   block for seconds, so the real backend pushes them onto threads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # numpy is a transitive dependency; keep the import lazy
    import numpy as np


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Head pose in degrees / metres. All-zero is the neutral pose."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def scaled(self, factor: float) -> HeadPose:
        """Scale the rotation for intensity. Translation is left alone."""
        return HeadPose(
            self.x, self.y, self.z,
            self.roll * factor, self.pitch * factor, self.yaw * factor,
        )


NEUTRAL = HeadPose()


@dataclass(slots=True)
class RobotStatus:
    connected: bool
    daemon_version: str | None = None
    robot_name: str | None = None
    wireless: bool | None = None
    control_mode: str | None = None
    head_pose: HeadPose | None = None
    antennas: tuple[float, float] | None = None
    body_yaw: float | None = None
    extra: dict = field(default_factory=dict)


@runtime_checkable
class RobotBackend(Protocol):
    """Implemented by ReachyBackend (real hardware) and FakeBackend (tests)."""

    async def connect(self) -> None: ...

    async def disconnect(self) -> None: ...

    def is_connected(self) -> bool: ...

    async def get_status(self) -> RobotStatus: ...

    async def goto(
        self,
        head: HeadPose | None = None,
        antennas: tuple[float, float] | None = None,
        body_yaw: float | None = None,
        duration: float = 0.5,
    ) -> None:
        """Interpolated move. Returns when the daemon has accepted the move."""
        ...

    async def set_target(
        self,
        head: HeadPose | None = None,
        antennas: tuple[float, float] | None = None,
        body_yaw: float | None = None,
    ) -> None:
        """Immediate target, no interpolation. Used for the fastest reactions."""
        ...

    async def audio_output_format(self) -> tuple[int, int]:
        """(sample_rate, channels) the robot's speaker expects."""
        ...

    async def start_playing(self) -> None: ...

    async def push_audio(self, samples: "np.ndarray") -> None:
        """Push float32 mono samples. The SDK adapts them to the device."""
        ...

    async def stop_playing(self) -> None: ...

    async def set_wobbling(self, enabled: bool) -> None:
        """Audio-reactive head wobble, computed by the daemon.

        It is an offset added on top of whatever pose we command, not a second
        controller competing for the head, so it layers over the arbiter rather
        than fighting it.
        """
        ...

    async def sound_direction(self) -> float | None:
        """Direction of the voice in radians, or None if nobody is speaking.

        0 = left, pi/2 = front. The daemon reports an angle continuously, but
        while nobody is talking it is the last one it latched — measured in a
        quiet room it sat frozen at a single value for minutes. So the angle
        is only returned when the daemon's own speech detector agrees there is
        a voice; otherwise this is None.
        """
        ...

    async def motors_enabled(self) -> bool:
        """Whether the motors will actually move.

        A robot with disabled motors accepts every command and moves for none
        of them, so this has to be checkable rather than assumed.
        """
        ...

    async def enable_motors(self) -> None: ...

    async def audio_input_format(self) -> tuple[int, int]:
        """(sample_rate, channels) the robot's microphone delivers."""
        ...

    async def clear_input_buffer(self) -> None:
        """Drop buffered microphone audio.

        Measured on hardware: without this, a 5s recording returns 14.66s of
        audio — about ten seconds of it from before the user started speaking.
        """
        ...

    async def start_recording(self) -> None: ...

    async def get_audio_chunk(self) -> "np.ndarray | None":
        """Next captured chunk, or None if nothing is ready. Non-blocking."""
        ...

    async def stop_recording(self) -> None: ...

    async def get_frame(self) -> "np.ndarray | None":
        """Newest camera frame as BGR uint8, or None if none is ready.

        Non-blocking by contract: Probe C measured this returning None on about
        two thirds of calls, so callers poll rather than wait.
        """
        ...
