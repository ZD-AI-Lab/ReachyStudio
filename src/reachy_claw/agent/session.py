"""A conversation the console can watch.

The page is a viewer and a pair of buttons; the conversation lives here, in
the server process, next to the robot. That is what makes the page safe to
reload — a page holding the state of a live connection is a trap this project
has already described, and this is the arrangement that avoids it rather than
the one that falls into it.

A turn is started and returns immediately. The page polls for what happened,
which survives a refresh and a closed laptop lid where a long-lived
connection would need reconnecting and reconciling. There is nothing to
reconcile: the answer is whatever the server says now.

Turns are taken one at a time, by a button. Until voice detection is wired in,
a fixed window opened by someone speaking is not something the robot can know
about — so the honest thing is a button, rather than recording five seconds
every five seconds and catching half of the sentences.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from ..state.manager import State
from .base import Brain
from .loop import SILENT_WINDOWS_BEFORE_STOP, ConversationLoop

logger = logging.getLogger("reachy_claw.agent.session")


class TalkSession:
    def __init__(self, controller, runs=None, *,
                 keep_text: bool | Callable[[], bool] = False) -> None:
        self._controller = controller
        #: Where finished turns are written down. Its own file, never the
        #: settings database — see store.runs for why.
        self._runs = runs
        self._keep_text = keep_text
        self._loop: ConversationLoop | None = None
        #: The conversation that just ended, kept only so its numbers survive
        #: it. Reported: a whole morning where everything through a model felt
        #: slow, and by the time anybody asked, the only measurement of it —
        #: turns, silences, failures, and the time from "stopped talking" to
        #: "started answering" — had been thrown away by the stop button.
        #: Nothing else recorded it, so there was nothing left to look at.
        self._ended: ConversationLoop | None = None
        self._brain: Brain | None = None
        self._task: asyncio.Task | None = None
        self._started_at: float | None = None
        #: Set for real by start(); named here so skip_turn can trust it even
        #: if it is somehow reached before a conversation has begun.
        self.continuous = True
        self.brain_name = ""
        self.last_error = ""

    @property
    def running(self) -> bool:
        return self._loop is not None

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, brain: Brain, *, listen_seconds: float,
                    cover_wait: bool, tools=None, continuous: bool = True,
                    barge_in=None, chars_per_s: float = 4.4,
                    streaming: bool = False) -> None:
        # Only put the robot down if there is a conversation to end. Settling
        # unconditionally is a neutral-pose move plus a state change, and it
        # sat between "我在" and the microphone opening: measured on the robot,
        # about a second in which somebody who had just called its name and
        # started talking was not being listened to.
        if self.running or self.busy:
            await self.stop()
        else:
            await self._close_brain()
        self._brain = brain
        self.brain_name = getattr(brain, "name", "?")
        self.last_error = ""
        if self._runs is not None:
            self._runs.start_session()
        self._loop = ConversationLoop(
            self._controller, brain,
            listen_seconds=listen_seconds, cover_wait=cover_wait,
            tools=tools, on_turn=self._write_down,
            barge_in=barge_in, chars_per_s=chars_per_s, streaming=streaming,
        )
        # Controller startup and voice swaps prepare fixed lines in the
        # background; the wake service also prepares its reply. Repeating all
        # of them here blocks the first recording after "我在", and doing it
        # concurrently could occupy CosyVoice when the first answer arrives.
        # An uncached filler can still be spoken normally.
        #: Continuous is right in a quiet room and wrong in a loud one. At a
        #: stand the room itself clears the voice threshold — measured, 33% of
        #: frames on a busy afternoon — so a conversation that opens its own
        #: microphone answers the room all day. Pressing once a turn is not a
        #: worse experience there; it is the only one that works.
        self.continuous = continuous
        self._started_at = time.time()
        logger.info("conversation started with %s", self.brain_name)

    def _write_down(self, turn) -> None:
        if self._runs is None:
            return
        keep = self._keep_text() if callable(self._keep_text) else self._keep_text
        self._runs.record(turn, self.brain_name, keep_text=keep,
                          asr=self._provider("listening", "_asr"),
                          tts=self._provider("speech", "_tts"))

    def _provider(self, service: str, attribute: str) -> str:
        """Which recogniser or voice served this turn, by name.

        Written down per turn because the local providers are chosen in the
        console and compared against the cloud ones: without this, a log of
        timings cannot say which of them it is a log of.
        """
        found = getattr(getattr(self._controller, service, None), attribute, None)
        return str(getattr(found, "name", "") or "")

    async def take_turn(self) -> bool:
        """Begin one turn in the background. False if one is already running."""
        if self._loop is None or self.busy:
            return False
        self._task = asyncio.ensure_future(self._one_turn())
        return True

    async def converse(self) -> bool:
        """Take turns until nobody is there any more.

        The microphone reopens the moment the robot stops speaking, so a
        follow-up needs no button — which is the difference between a
        conversation and a sequence of separate questions. Silence ends it;
        see ConversationLoop.SILENT_WINDOWS_BEFORE_STOP.
        """
        if self._loop is None or self.busy:
            return False
        self._task = asyncio.ensure_future(self._keep_talking())
        return True

    async def skip_turn(self) -> bool:
        """Abandon this turn and reopen the microphone, staying in the
        conversation.

        Different from stop(): the robot is mid-answer, or listening to a room
        nobody is talking in, and the person wants to get on with it rather
        than start again. The loop is untouched — only the turn is dropped.
        """
        task, self._task = self._task, None
        if task is None or task.done():
            return False
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        await self.settle()
        logger.info("turn skipped; the conversation is still open")
        # Restart the listening loop — but only in the mode that has one, and
        # without asking the loop whether it is still running.
        #
        # Reported: press it mid-conversation and the robot never listens
        # again; the page shows 待机 with the conversation still open. run()
        # sets its stop flag in a finally, so cancelling the turn one line
        # above is itself what marks the loop as ended. Asking `loop.running`
        # therefore answers "no" every time, and skip quietly became
        # stop-but-keep-looking-open. run() clears the flag when it starts, so
        # restarting it is all that was ever needed.
        #
        # Continuous only: in press-to-talk the cancelled task was a single
        # turn, and starting a self-feeding loop here would switch the mode
        # off. At a stand that is the failure press-to-talk exists to prevent
        # — the room clears the voice threshold on its own, and a conversation
        # that reopens its own microphone answers the room all afternoon.
        if self._loop is not None and self.continuous:
            self._task = asyncio.ensure_future(self._keep_talking())
        return True

    async def _keep_talking(self) -> None:
        assert self._loop is not None
        try:
            await self._loop.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.last_error = str(exc).strip() or type(exc).__name__
            logger.warning("conversation failed: %s", type(exc).__name__)
        else:
            # The loop ends itself when nobody has spoken for long enough, or
            # when the robot said goodbye. The page has to see the robot put
            # down, not merely a flag change.
            logger.info("the conversation ended on its own")
            await self.stop()

    async def _one_turn(self) -> None:
        assert self._loop is not None
        try:
            keep_going = await self._loop.turn()
            # Talked over in the middle of the reply: they are still speaking,
            # so their sentence is taken now rather than waiting for a press
            # they would have to make mid-word.
            while keep_going and self._loop is not None and self._loop.carrying:
                keep_going = await self._loop.turn()
            if not keep_going:
                logger.info("the robot said goodbye; ending the conversation")
                await self.stop()
        except Exception as exc:
            self.last_error = str(exc).strip() or type(exc).__name__
            logger.warning("turn failed: %s", type(exc).__name__)
        finally:
            if self._loop is not None:
                await self._loop.drop_carry()

    async def stop(self) -> None:
        """End the conversation and put the robot down.

        Reported: the page said the conversation had ended and the robot kept
        moving. Ending a turn is not the same as settling the robot — the
        state machine was still in listening or thinking, and its ambient
        animation loops until something changes the state. Cancelling the turn
        stops the work; only entering idle stops the movement.
        """
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        loop, self._loop = self._loop, None
        if loop is not None:
            loop.stop()
            self._ended = loop
        await self.settle()
        await self._close_brain()

    async def _close_brain(self) -> None:
        brain, self._brain = self._brain, None
        if brain is not None:
            try:
                await brain.aclose()
            except Exception as exc:      # pragma: no cover - closing anyway
                logger.debug("closing the brain failed: %s", exc)

    async def settle(self) -> None:
        """Stop the ambient animation and return to neutral.

        Both halves are needed: idle ends the loop the state machine is
        playing, and neutral undoes wherever the last frame of it left the
        head. Neither raises — a robot that cannot be settled has bigger
        problems than a conversation that has ended.
        """
        try:
            await self._controller.state.enter(State.IDLE)
        except Exception as exc:
            logger.warning("could not return to idle: %s", exc)
        try:
            await self._controller.motion.reset_pose()
        except Exception as exc:
            logger.warning("could not settle the pose: %s", exc)

    def state(self) -> dict[str, Any]:
        """Everything the page needs, in one poll.

        Numbers and transcript come from the conversation that ended when
        there is no live one, so pressing stop no longer erases the only
        record of how the afternoon went. `running` still reports the live
        loop, so nothing reads the leftovers as an ongoing conversation.
        """
        loop = self._loop or self._ended
        return {
            "running": self.running,
            #: True when the figures below are from a conversation that has
            #: already ended, so the page can say so rather than imply a live
            #: one.
            "finished": self._loop is None and self._ended is not None,
            "continuous": self.continuous,
            "busy": self.busy,
            "brain": self.brain_name,
            # The robot's own state machine already tracks this, so the page
            # shows what the robot is doing rather than what a second copy of
            # the truth believes it is doing.
            "phase": str(self._controller.state.current),
            "seconds": (
                round(time.time() - self._started_at) if self._started_at else 0
            ),
            "last_error": self.last_error,
            "stats": loop.stats.to_dict() if loop else {},
            # So "it is about to hang up" is visible rather than a surprise.
            "silent_windows": loop.silent_windows if self._loop else 0,
            "silent_limit": SILENT_WINDOWS_BEFORE_STOP,
            # What is happening right now, from the moment the recogniser
            # answers. Without it the page is blank for the seconds between
            # somebody speaking and the robot replying, which is exactly the
            # window in which people want to know whether it heard them.
            "in_flight": self._loop.in_flight if self._loop else None,
            "history": [
                {
                    "heard": turn.heard, "said": turn.said,
                    "emotion": turn.emotion, "actions": turn.actions,
                    "timing": turn.timing.to_dict() if turn.timing else None,
                    "interrupted": turn.interrupted,
                }
                for turn in (loop.history if loop else [])
            ],
        }
