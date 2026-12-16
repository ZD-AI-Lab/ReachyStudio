"""In-memory backend.

Sprint 0 spent most of its time blocked on hardware, contention and a loose
FPC cable.  Everything above the backend boundary must be testable without any
of that, so FakeBackend records calls and simulates time.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from .base import NEUTRAL, HeadPose, RobotStatus


@dataclass(slots=True)
class Call:
    kind: str
    head: HeadPose | None
    antennas: tuple[float, float] | None
    body_yaw: float | None
    duration: float
    t: float


class FakeBackend:
    """A RobotBackend that never touches hardware.

    ``speed`` scales simulated move durations so tests do not sleep for real:
    0.0 makes moves instantaneous.
    """

    def __init__(
        self,
        *,
        speed: float = 0.0,
        fail_on_connect: Exception | None = None,
        frame_size: tuple[int, int] = (240, 320),
        frames_available: bool = True,
    ):
        self._connected = False
        self._frame_size = frame_size
        self._frames_available = frames_available
        self._frame_counter = 0
        self.audio_rate = 16000
        self.audio_channels = 2
        self.pushed_audio: list = []
        self.playing = False
        self.play_started = 0
        self.dropped_before_start = 0
        self.mic_rate = 16000
        self.mic_channels = 2
        self.recording = False
        self.clears = 0
        # Two independent buffers, as on real hardware: clearing the daemon's
        # does nothing for the SDK's client-side appsink, which is why the
        # source has to drain locally as well.
        self.backlog_chunks = 0     # client-side appsink (~10s cap)
        #: How loud that backlog is. Zero is the usual case — it stands for
        #: audio recorded before anyone spoke. Louder stands for the case that
        #: cost an evening: somebody who started talking before the recording
        #: was opened, whose words are in the backlog and nowhere else.
        self.backlog_amplitude = 0.0
        self.drained_chunks = 0
        self._mic_phase = 0.0
        self._mic_next = 0.0
        self.motors_on = True
        self.enable_calls = 0
        self.wobbling = False
        self.wobble_calls: list[bool] = []
        self.doa_angle: float | None = None
        #: When the imaginary person in the room speaks, in seconds from the
        #: start of a recording. Quiet before and after, so endpointing has
        #: something to endpoint.
        self.speech_from = 0.5
        self.speech_until = 2.2
        self._recording_since = 0.0
        self._speed = speed
        self._fail_on_connect = fail_on_connect
        self.calls: list[Call] = []
        self.head: HeadPose = NEUTRAL
        self.antennas: tuple[float, float] = (0.0, 0.0)
        self.body_yaw: float = 0.0
        self.connect_count = 0
        self.disconnect_count = 0

    async def connect(self) -> None:
        self.connect_count += 1
        if self._fail_on_connect is not None:
            raise self._fail_on_connect
        self._connected = True

    async def disconnect(self) -> None:
        self.disconnect_count += 1
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    async def get_status(self) -> RobotStatus:
        return RobotStatus(
            connected=self._connected,
            daemon_version="fake",
            robot_name="fake_reachy",
            wireless=True,
            control_mode="enabled" if self.motors_on else "disabled",
            head_pose=self.head,
            antennas=self.antennas,
            body_yaw=self.body_yaw,
        )

    def _apply(self, head, antennas, body_yaw) -> None:
        if head is not None:
            self.head = head
        if antennas is not None:
            self.antennas = antennas
        if body_yaw is not None:
            self.body_yaw = body_yaw

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5) -> None:
        loop = asyncio.get_running_loop()
        self.calls.append(Call("goto", head, antennas, body_yaw, duration, loop.time()))
        if self._speed > 0:
            await asyncio.sleep(duration * self._speed)
        # Disabled motors accept the command and move for none of it, exactly
        # as the real robot does.
        if self.motors_on:
            self._apply(head, antennas, body_yaw)

    async def set_target(self, head=None, antennas=None, body_yaw=None) -> None:
        loop = asyncio.get_running_loop()
        self.calls.append(Call("set_target", head, antennas, body_yaw, 0.0, loop.time()))
        self._apply(head, antennas, body_yaw)

    async def set_wobbling(self, enabled: bool) -> None:
        self.wobbling = enabled
        self.wobble_calls.append(enabled)

    async def sound_direction(self) -> float | None:
        return self.doa_angle


    async def motors_enabled(self) -> bool:
        return self.motors_on

    async def enable_motors(self) -> None:
        self.enable_calls += 1
        self.motors_on = True

    async def audio_input_format(self) -> tuple[int, int]:
        return (self.mic_rate, self.mic_channels)

    async def clear_input_buffer(self) -> None:
        """Clears the daemon's buffer only — deliberately not the local one."""
        self.clears += 1

    async def start_recording(self) -> None:
        import asyncio as _asyncio
        self.recording = True
        self._mic_next = _asyncio.get_running_loop().time()
        self._recording_since = self._mic_next

    async def stop_recording(self) -> None:
        self.recording = False

    async def get_audio_chunk(self):
        if not self._connected:
            from ..core.errors import NotConnected
            raise NotConnected("Not connected to the robot")
        if not self.recording:
            return None
        import asyncio as _asyncio

        import numpy as np

        n = int(self.mic_rate * 0.02) * self.mic_channels
        # Backlog drains as fast as it is pulled, exactly as the daemon's does.
        if self.backlog_chunks > 0:
            self.backlog_chunks -= 1
            self.drained_chunks += 1
            if self.backlog_amplitude:
                at = self.backlog_chunks * n
                wave = np.sin(np.arange(at, at + n) * 0.05, dtype=np.float32)
                return (wave * self.backlog_amplitude).astype(np.float32)
            return np.zeros(n, dtype=np.float32)
        # Live audio arrives at real time, so the fake must too — otherwise a
        # recording loop spins and collects far more than it asked for.
        now = _asyncio.get_running_loop().time()
        if now < self._mic_next:
            return None
        self._mic_next = max(self._mic_next + 0.02, now)

        # A room, not a test tone. Quiet, then somebody speaks, then quiet
        # again — which is what endpointing exists to notice. A continuous
        # tone is indistinguishable from a noisy room, and a detector that
        # calibrates against it is right to hear nobody.
        elapsed = now - self._recording_since
        if not (self.speech_from <= elapsed < self.speech_until):
            return np.full(n, 0.001, dtype=np.float32) * np.sin(
                np.arange(n, dtype=np.float32)
            )
        step = 2 * np.pi * 200.0 / self.mic_rate
        idx = np.arange(n, dtype=np.float32)
        chunk = (0.2 * np.sin(self._mic_phase + step * idx)).astype(np.float32)
        self._mic_phase += step * n
        return chunk

    async def audio_output_format(self) -> tuple[int, int]:
        return (self.audio_rate, self.audio_channels)

    async def start_playing(self) -> None:
        self.playing = True
        self.play_started += 1

    async def push_audio(self, samples) -> None:
        if not self._connected:
            from ..core.errors import NotConnected
            raise NotConnected("Not connected to the robot")
        if not self.playing:
            # The real SDK logs "AppSrc is not initialized" and drops these,
            # which swallowed the start of every utterance until Sprint 4a.
            self.dropped_before_start += 1
        self.pushed_audio.append(samples)

    async def stop_playing(self) -> None:
        self.playing = False

    @property
    def pushed_samples(self) -> int:
        return sum(len(chunk) for chunk in self.pushed_audio)

    async def get_frame(self):
        """A synthetic frame that changes every call, so staleness is testable."""
        if not self._frames_available or not self._connected:
            return None
        import numpy as np

        h, w = self._frame_size
        self._frame_counter += 1
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)
        frame[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
        marker = self._frame_counter % max(w - 10, 1)
        frame[:, marker : marker + 10, 2] = 255
        return frame

    # -- test helpers ---------------------------------------------------
    def kinds(self) -> list[str]:
        return [c.kind for c in self.calls]

    def reset_calls(self) -> None:
        self.calls.clear()
