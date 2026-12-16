"""System state machine and its watchdog.

The Bridge only ever sees a stream of tool calls — MCP gives it no signal for
"the model started thinking" or "the model finished".  So state is *inferred*
from tool-call boundaries, and a watchdog guarantees the robot cannot get
stranded in an animation when the agent silently fails:

    reachy_listen returns  -> THINKING (thinking animation starts)
    any further tool call  -> stay in THINKING, watchdog rearmed
    reachy_speak starts    -> SPEAKING
    speech ends            -> IDLE
    no tool call for N s   -> IDLE  (watchdog)

Without the watchdog a failed agent request leaves Reachy nodding to itself
forever.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from enum import StrEnum

from ..motion.arbiter import MotionArbiter
from ..motion.presets import PRESETS

logger = logging.getLogger("reachy_claw.state")


class State(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


#: State -> looping system animation. ERROR/IDLE play nothing.
_ANIMATION: dict[State, str | None] = {
    State.IDLE: None,
    State.LISTENING: "listening",
    State.THINKING: "thinking",
    State.SPEAKING: "speaking",
    State.ERROR: None,
}

#: How long a state may persist with no further activity before falling back.
_WATCHDOG_DEFAULT: dict[State, float | None] = {
    State.IDLE: None,
    State.LISTENING: 30.0,
    State.THINKING: 10.0,
    State.SPEAKING: 30.0,
    State.ERROR: 2.0,
}


class StateManager:
    """Owns the current state and drives the matching ambient animation."""

    def __init__(
        self,
        arbiter: MotionArbiter,
        *,
        thinking_watchdog_s: float = 10.0,
        speaking_watchdog_s: float = 30.0,
        on_change: Callable[[State, State], Awaitable[None] | None] | None = None,
        backend=None,
        speech_wobble: bool = False,
    ) -> None:
        self._arbiter = arbiter
        self._backend = backend
        self._speech_wobble = speech_wobble
        self._state = State.IDLE
        self._on_change = on_change
        self._watchdogs = dict(_WATCHDOG_DEFAULT)
        self._watchdogs[State.THINKING] = thinking_watchdog_s
        self._watchdogs[State.SPEAKING] = speaking_watchdog_s
        self._timer: asyncio.Task | None = None

    @property
    def current(self) -> State:
        return self._state

    async def enter(self, state: State) -> None:
        """Transition, swap the ambient animation, and rearm the watchdog."""
        previous, self._state = self._state, state
        if previous is not state:
            logger.info("state %s -> %s", previous, state, extra={"state": str(state)})

        # While speaking, the daemon's audio-reactive wobble replaces our own
        # animation rather than layering on top of it: it follows the actual
        # waveform, and two overlapping movements is one too many.
        wobble = self._speech_wobble and self._backend is not None
        if wobble and (state is State.SPEAKING) != (previous is State.SPEAKING):
            try:
                await self._backend.set_wobbling(state is State.SPEAKING)
            except Exception as exc:
                logger.warning("could not switch the speech wobble: %s", exc)

        animation = _ANIMATION[state]
        if wobble and state is State.SPEAKING:
            animation = None
        if animation is None:
            await self._arbiter.stop_ambient()
        elif _ANIMATION[previous] != animation or previous is state:
            await self._arbiter.play_ambient(PRESETS[animation])

        self._rearm()
        if self._on_change is not None and previous is not state:
            result = self._on_change(previous, state)
            if asyncio.iscoroutine(result):
                await result

    async def touch(self) -> None:
        """Signal activity: keeps the current state alive without re-entering."""
        self._rearm()

    async def to_idle(self) -> None:
        await self.enter(State.IDLE)

    async def fail(self, reason: str) -> None:
        """Any serious error: ERROR -> reset to neutral -> IDLE."""
        logger.warning("entering ERROR state: %s", reason)
        await self.enter(State.ERROR)
        try:
            await self._arbiter.submit(PRESETS["neutral"])
        except Exception as exc:
            # The recovery path must never raise: it is what runs when things
            # are already broken.
            logger.warning("could not reset to neutral during recovery: %s", exc)
        await self.enter(State.IDLE)

    async def close(self) -> None:
        self._cancel_timer()
        if self._speech_wobble and self._backend is not None:
            try:
                await self._backend.set_wobbling(False)
            except Exception:
                logger.debug("disabling wobble at shutdown", exc_info=True)
        await self._arbiter.stop_ambient()

    # -- watchdog -------------------------------------------------------
    def _cancel_timer(self) -> None:
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()
        self._timer = None

    def _rearm(self) -> None:
        self._cancel_timer()
        timeout = self._watchdogs.get(self._state)
        if timeout is None:
            return
        self._timer = asyncio.ensure_future(self._expire(self._state, timeout))

    async def _expire(self, state: State, timeout: float) -> None:
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        if self._state is not state:
            return
        logger.warning(
            "watchdog: %s exceeded %.1fs with no activity; falling back to IDLE",
            state, timeout, extra={"state": str(state)},
        )
        await self.enter(State.IDLE)
