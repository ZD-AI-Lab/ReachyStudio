"""State machine and the watchdog that stops Reachy getting stranded."""

import asyncio

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.motion.arbiter import MotionArbiter
from reachy_claw.state.manager import State, StateManager


def _mk(**kw) -> tuple[FakeBackend, MotionArbiter, StateManager]:
    backend = FakeBackend(speed=0.01)
    arbiter = MotionArbiter(backend)
    return backend, arbiter, StateManager(arbiter, **kw)


async def test_each_state_drives_its_animation():
    _, arbiter, sm = _mk()
    for state, animation in (
        (State.LISTENING, "listening"),
        (State.THINKING, "thinking"),
        (State.SPEAKING, "speaking"),
    ):
        await sm.enter(state)
        await asyncio.sleep(0.02)
        assert sm.current is state
        assert arbiter.current_motion == animation

    await sm.enter(State.IDLE)
    await asyncio.sleep(0.02)
    assert arbiter.current_motion is None
    await sm.close()


async def test_watchdog_recovers_from_a_silent_agent():
    """If the agent never calls speak, THINKING must not last forever."""
    _, arbiter, sm = _mk(thinking_watchdog_s=0.2)
    await sm.enter(State.THINKING)
    await asyncio.sleep(0.05)
    assert sm.current is State.THINKING

    await asyncio.sleep(0.3)
    assert sm.current is State.IDLE
    assert arbiter.current_motion is None
    await sm.close()


async def test_touch_keeps_the_state_alive():
    _, _, sm = _mk(thinking_watchdog_s=0.25)
    await sm.enter(State.THINKING)
    for _ in range(4):
        await asyncio.sleep(0.1)
        await sm.touch()
    assert sm.current is State.THINKING
    await sm.close()


async def test_failure_resets_to_neutral_then_idle():
    backend, _, sm = _mk()
    await sm.enter(State.SPEAKING)
    await sm.fail("backend exploded")
    assert sm.current is State.IDLE
    assert backend.head.pitch == 0.0
    await sm.close()
