"""Regression tests for two defects found during Sprint 1 hardware acceptance.

Both appeared only when the connection dropped mid-motion:

1. A motion that failed was reported to the agent as a success.
2. The ambient animation was respawned against the dead backend, producing a
   hot loop — 139k failure log lines in 35 seconds on the real robot.
"""

import asyncio

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import ErrorCode, NotConnected
from reachy_claw.motion.arbiter import MotionArbiter, Outcome
from reachy_claw.motion.presets import PRESETS
from reachy_claw.state.manager import State


class DroppingBackend(FakeBackend):
    """A backend whose connection dies after `alive_calls` moves."""

    def __init__(self, alive_calls: int = 0, **kw):
        super().__init__(**kw)
        self._alive_calls = alive_calls
        self.attempts = 0

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5):
        self.attempts += 1
        if self.attempts > self._alive_calls:
            self._connected = False
            raise NotConnected("Not connected to the robot")
        await super().goto(head, antennas, body_yaw, duration)


async def test_failed_motion_is_never_reported_as_success():
    controller = ReachyController(Config(), DroppingBackend(alive_calls=0))
    await controller.connection.connect()
    result = await controller.play_motion("nod")

    assert result.ok is False, "a motion that never moved must not report success"
    assert result.error.code is ErrorCode.NOT_CONNECTED
    await controller.arbiter.close()


async def test_broken_backend_does_not_respawn_the_animation():
    """One failure must not become an unbounded loop of failures."""
    # alive_calls=0 so the very first frame fails: with the bug the arbiter
    # respawned the animation immediately and span. Looping animations are
    # paced per keyframe, so a later-failing backend would simply still be
    # mid-frame here and prove nothing.
    backend = DroppingBackend(alive_calls=0, speed=0.0)
    arbiter = MotionArbiter(backend)
    await arbiter.play_ambient(PRESETS["thinking"])
    await asyncio.sleep(0.3)

    assert backend.attempts < 20, f"hot loop: {backend.attempts} attempts in 0.3s"
    assert arbiter.current_motion is None
    await arbiter.close()


async def test_safety_reset_is_skipped_when_disconnected():
    """The recovery path must not itself raise against a dead connection."""
    backend = DroppingBackend(alive_calls=0)
    arbiter = MotionArbiter(backend)

    with pytest.raises(NotConnected):
        await arbiter.submit(PRESETS["nod"])

    assert backend.is_connected() is False
    await arbiter.close()


async def test_state_animation_failure_leaves_the_state_machine_usable():
    backend = DroppingBackend(alive_calls=0, speed=0.0)
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    await controller.state.enter(State.THINKING)
    await asyncio.sleep(0.2)

    # The animation gave up, but state handling still works.
    assert controller.arbiter.current_motion is None
    await controller.state.to_idle()
    assert controller.state.current is State.IDLE
    await controller.arbiter.close()


class SdkTimeoutBackend(FakeBackend):
    """Reproduces the SDK raising a plain TimeoutError of its own."""

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5):
        raise TimeoutError("Task did not complete in time.")


async def test_backend_timeout_is_not_mistaken_for_the_arbiter_time_box():
    """Python 3.11 merged asyncio.TimeoutError into TimeoutError.

    On hardware this made an SDK timeout look like our own motion time-box
    expiring, so the tool reported success while the robot had not moved.
    """
    backend = SdkTimeoutBackend()
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=5.0)

    with pytest.raises(TimeoutError):
        await arbiter.submit(PRESETS["nod"])

    await arbiter.close()


async def test_a_motion_that_timed_out_is_reported_as_a_failure():
    backend = SdkTimeoutBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    result = await controller.play_motion("nod")

    assert result.ok is False, "a motion that did not happen must not report ok"
    assert result.error.remedy
    await controller.arbiter.close()


async def test_arbiter_time_box_still_reports_timeout():
    """Our own time-box must keep working, and return the robot to neutral."""
    from reachy_claw.backend.base import HeadPose
    from reachy_claw.motion.presets import Category, Keyframe, MotionPreset

    slow = MotionPreset(
        "slow", (Keyframe(head=HeadPose(pitch=10.0), duration=5.0),),
        category=Category.ACTION,
    )
    backend = FakeBackend(speed=1.0)
    arbiter = MotionArbiter(backend, motion_max_s=0.15)

    assert await arbiter.submit(slow) is Outcome.TIMEOUT
    assert backend.head == HeadPose()
    await arbiter.close()


@pytest.mark.asyncio
async def test_a_dead_signalling_server_is_not_reported_as_a_busy_robot(monkeypatch):
    """The error that sent an operator after the wrong machine.

    The robot was power-cycled, the daemon came back, and the WebRTC
    signalling server it hands every client to did not. The SDK failed inside
    `get_producer_list` with a bare ConnectionRefusedError, and "refused" was
    in the list of hints meaning somebody else held the robot — so the console
    advised quitting an application that was not running, while every other
    reading looked healthy. A refusal says a port is shut, never who shut it.
    """
    from reachy_claw.backend.reachy import ReachyBackend
    from reachy_claw.core.errors import RobotBusy, RobotUnreachable

    def _fails_inside_signalling():
        def get_producer_list():
            raise ConnectionRefusedError(61, "Connection refused")
        get_producer_list()

    backend = ReachyBackend("10.0.0.9", 8000)
    monkeypatch.setattr(backend, "_construct", _fails_inside_signalling)

    with pytest.raises(RobotUnreachable) as caught:
        await backend.connect()
    assert not isinstance(caught.value, RobotBusy)
    assert "signalling" in str(caught.value)
    # And the remedy has to be the one that actually brought it back.
    assert "media/release" in (caught.value.remedy or "")


@pytest.mark.asyncio
async def test_a_refusal_from_anywhere_else_is_still_not_a_busy_robot():
    """`refused` alone never meant contention, and no longer claims to."""
    from reachy_claw.backend.reachy import ReachyBackend
    from reachy_claw.core.errors import RobotBusy

    backend = ReachyBackend("10.0.0.9", 8000)

    def _plain_refusal():
        raise ConnectionRefusedError(61, "Connection refused")

    backend._construct = _plain_refusal  # type: ignore[method-assign]
    with pytest.raises(Exception) as caught:
        await backend.connect()
    assert not isinstance(caught.value, RobotBusy)
