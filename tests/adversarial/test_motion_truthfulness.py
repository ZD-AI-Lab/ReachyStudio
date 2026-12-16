"""The invariant behind three separate defects.

A motion reported as successful must have actually moved the robot. That has
been violated three times, on three unrelated paths:

  Sprint 1  the connection dropped mid-motion
  Sprint 2  the SDK raised its own TimeoutError, misread as our time-box
  testing   the motors were disabled and every command was accepted

Patching each path as it appears does not converge. Asserting the invariant
does, including for paths nobody has thought of yet.
"""

import asyncio

import pytest

from reachy_claw.backend.base import NEUTRAL, HeadPose
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import ErrorCode
from reachy_claw.motion.presets import AGENT_MOTIONS


def _pose(backend: FakeBackend) -> tuple:
    return (
        backend.head.pitch, backend.head.yaw, backend.head.roll,
        backend.antennas, backend.body_yaw,
    )


@pytest.mark.parametrize(
    "motion", [m for m in AGENT_MOTIONS if m not in ("neutral", "look_center")]
)
async def test_a_successful_motion_actually_moved_the_robot(motion):
    """The invariant, for every motion the agent can ask for."""
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    async with controller:
        await controller.reset_pose()
        before = _pose(backend)
        result = await controller.play_motion(motion)

        assert result.ok, f"{motion}: {result.error}"
        assert len(backend.calls) > 0, f"{motion} reported success with no commands"
        # The robot passed through at least one non-neutral pose.
        moved = any(
            c.head is not None and c.head != NEUTRAL for c in backend.calls
        ) or any(c.antennas not in (None, (0.0, 0.0)) for c in backend.calls)
        assert moved, f"{motion} reported success but issued no movement"


async def test_disabled_motors_never_report_a_successful_motion():
    """The exact defect found in testing: nod returned played, nothing moved."""
    backend = FakeBackend()
    backend.motors_on = False

    async def _stays_off() -> None:
        pass                                   # waking does not take

    backend.enable_motors = _stays_off
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    result = await controller.play_motion("nod")

    assert result.ok is False, "a robot that cannot move must not report success"
    assert result.error.code is ErrorCode.ROBOT_NOT_READY
    assert result.error.remedy
    await controller.arbiter.close()


async def test_a_sleeping_robot_is_woken_automatically():
    backend = FakeBackend()
    backend.motors_on = False
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    result = await controller.play_motion("nod")

    assert backend.enable_calls == 1, "the robot should have been woken"
    assert backend.motors_on is True
    assert result.ok
    await controller.arbiter.close()


async def test_waking_eases_back_to_neutral_rather_than_snapping():
    """Enabling torque with the head off-centre and then jumping would be
    violent; the wake move has to be a slow one."""
    backend = FakeBackend()
    backend.motors_on = False
    backend.head = HeadPose(pitch=33.0, yaw=-22.0)
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    await controller.ensure_can_move()

    wake = backend.calls[0]
    assert wake.head == NEUTRAL
    assert wake.duration >= 1.0, f"wake move was {wake.duration}s — too abrupt"
    await controller.arbiter.close()


async def test_the_wake_move_goes_through_the_arbiter():
    """Issuing it straight at the backend left the daemon still executing it
    when the next motion arrived, which then timed out. Every motion goes
    through the single owner — the wake move included."""
    backend = FakeBackend(speed=1.0)
    backend.motors_on = False
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    wake = asyncio.ensure_future(controller.ensure_can_move())
    await asyncio.sleep(0.2)
    assert controller.arbiter.current_motion == "wake"
    await wake
    await controller.arbiter.close()


async def test_a_motion_right_after_waking_does_not_collide():
    backend = FakeBackend(speed=1.0)
    backend.motors_on = False
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    result = await controller.play_motion("nod")

    assert result.ok, f"motion straight after waking failed: {result.error}"
    await controller.arbiter.close()


async def test_the_motor_check_is_not_repeated_on_every_call():
    """A round trip per motion would show up in first-motion latency."""
    backend = FakeBackend()
    checks = 0
    original = backend.motors_enabled

    async def _counted() -> bool:
        nonlocal checks
        checks += 1
        return await original()

    backend.motors_enabled = _counted
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    for _ in range(5):
        await controller.play_motion("nod")

    assert checks <= 2, f"motor state read {checks} times for 5 motions"
    await controller.arbiter.close()


async def test_status_says_plainly_whether_the_robot_can_move():
    """The agent should not have to interpret control_mode."""
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    healthy = await controller.status()
    assert healthy.data["can_move"] is True

    backend.motors_on = False
    asleep = await controller.status()
    assert asleep.data["can_move"] is False
    assert asleep.ok is True, "status still answers; it just reports the truth"
    await controller.arbiter.close()


async def test_motion_failure_after_the_robot_falls_asleep_mid_session():
    """Motors can be turned off while a session is open."""
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    assert (await controller.play_motion("nod")).ok

    backend.motors_on = False

    async def _stays_off() -> None:
        pass

    backend.enable_motors = _stays_off
    controller._motors_ok_until = 0.0          # expire the cached reading

    result = await controller.play_motion("nod")
    assert result.ok is False
    assert result.error.code is ErrorCode.ROBOT_NOT_READY
    await controller.arbiter.close()
