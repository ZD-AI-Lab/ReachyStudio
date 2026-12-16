"""Call its name, and it starts talking with you.

Waiting → hears 你好小智 → says 我在 and moves → a normal conversation → the
conversation ends on its own → waiting again.

The service owns only the waiting. Everything after the wake word is the
conversation that already exists — the same TalkSession the console's button
starts — so there is one conversation path to get right, not two that drift.

Three rules shape it:

* **Nothing listens for the name during a conversation.** The conversation has
  the microphone and its own way of ending. Saying 小智同学 mid-sentence is a
  question for barge-in, not for this.
* **Settings apply without a restart.** It re-reads them every second, and a
  changed phrase list or threshold rebuilds the detector. Turning it on in the
  console and then having to restart the console is exactly the "saved, but
  restart to see it" trap the settings store exists to avoid.
* **A bad phrase is an error on the page, never a dead console.** Keywords are
  validated before the native library sees them (it aborts the process on a
  unit it does not know), and the service keeps running and waits for the
  setting to be fixed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from .base import Detection
from .listener import WakeListener

logger = logging.getLogger("reachy_claw.wake.service")

#: How often settings and the conversation are looked at while idle.
POLL_S = 1.0


def default_detector(settings: Any):
    from .sherpa_engine import SherpaKeywordDetector

    return SherpaKeywordDetector(settings.keywords.splitlines(),
                                 threshold=settings.threshold)


class WakeService:
    def __init__(
        self,
        controller,
        talk,
        settings: Callable[[], Any],
        open_conversation: Callable[[], Awaitable[str | None]],
        *,
        detector_factory: Callable[[Any], Any] = default_detector,
        poll_s: float = POLL_S,
    ) -> None:
        self._controller = controller
        self._talk = talk
        self._settings = settings
        self._open_conversation = open_conversation
        self._detector_factory = detector_factory
        self._poll_s = poll_s

        self._detector = None
        self._detector_key: tuple | None = None
        self._prepared_reply: str | None = None      # None: nothing prepared yet
        self._listener: WakeListener | None = None
        self._closing = False
        self._task: asyncio.Task | None = None

        self.state = "off"                 # off | waiting | conversing | error
        self.error = ""
        #: Why the last wake did not become a conversation. Kept apart from
        #: `error`, which describes the current state and is cleared the moment
        #: it goes back to waiting — which it does immediately after a failed
        #: start. Cleared only by the next wake that works, so the page can say
        #: why the robot heard its name and then did nothing.
        self.wake_failure = ""
        self.last: Detection | None = None
        self.wakes = 0

    # -- lifecycle ------------------------------------------------------------
    def start(self) -> None:
        if self._task is None or self._task.done():
            self._closing = False
            self._task = asyncio.ensure_future(self.run())

    async def stop(self) -> None:
        self._closing = True
        if self._listener is not None:
            self._listener.stop()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, 5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            except Exception:
                logger.debug("wake service ended with an error", exc_info=True)

    # -- the loop ---------------------------------------------------------------
    async def run(self) -> None:
        while not self._closing:
            try:
                await self._step()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Never let a wake-word problem take the console with it.
                self.state, self.error = "error", str(exc).strip() or type(exc).__name__
                logger.warning("wake service: %s", type(exc).__name__)
                await asyncio.sleep(self._poll_s * 3)

    async def _step(self) -> None:
        settings = self._settings()
        if not settings.enabled:
            self.state, self.error = "off", ""
            self._detector, self._detector_key = None, None
            await asyncio.sleep(self._poll_s)
            return
        if self._talk.running:
            self.state = "conversing"
            await asyncio.sleep(self._poll_s)
            return
        if not self._controller.connection.is_connected():
            self.state, self.error = "error", "机器人没连上，连上后自动开始等待唤醒"
            await asyncio.sleep(self._poll_s)
            return

        detector = await self._detector_for(settings)
        if detector is None:
            self.state = "error"
            await asyncio.sleep(self._poll_s)
            return
        await self._prepare_reply(settings.reply)

        self.state, self.error = "waiting", ""
        heard = await self._listen_until_woken(detector, settings)
        if heard is not None and not self._closing:
            await self._wake(heard, settings)

    async def _detector_for(self, settings):
        key = (settings.keywords, settings.threshold)
        if key != self._detector_key:
            try:
                # Loading is quick but not free, and never on the event loop.
                self._detector = await asyncio.to_thread(self._detector_factory, settings)
                self._detector_key = key
                logger.info("wake words ready: %s", getattr(self._detector, "name", "?"))
            except Exception as exc:
                self._detector, self._detector_key = None, key
                self.error = str(exc).strip() or type(exc).__name__
                logger.warning("wake words not usable: %s", type(exc).__name__)
        return self._detector

    async def _prepare_reply(self, reply: str) -> None:
        """Synthesise, before anyone calls, everything said on the way in.

        The reply, and the lines the conversation keeps ready for when the
        model is slow or did not catch that. The conversation prepares those
        itself when it starts — which, started by a wake word, is after "我在"
        and before the microphone opens: measured, two extra seconds on the
        first wake in which the person was already talking and nothing was
        listening. Cached by the speech service, so this costs nothing twice.
        """
        from ..agent.loop import CONFUSED_LINES, THINKING_LINES, UNCLEAR_LINE

        reply = (reply or "").strip()
        if reply != self._prepared_reply:
            lines = list(THINKING_LINES + CONFUSED_LINES + (UNCLEAR_LINE,))
            if reply:
                lines.insert(0, reply)
            await self._controller.speech.prewarm(lines)
            self._prepared_reply = reply

    async def _listen_until_woken(self, detector, settings) -> Detection | None:
        heard: list[Detection] = []
        detector.reset()

        def on_detection(detection: Detection) -> None:
            heard.append(detection)
            listener.stop()

        listener = WakeListener(self._controller, detector, on_detection=on_detection)
        self._listener = listener

        async def watch() -> None:
            """Stop listening when the reason to listen goes away."""
            key = (settings.keywords, settings.threshold)
            while True:                     # cancelled when listening ends
                await asyncio.sleep(self._poll_s)
                now = self._settings()
                if (self._closing or not now.enabled or self._talk.running
                        or (now.keywords, now.threshold) != key):
                    listener.stop()
                    return

        watcher = asyncio.ensure_future(watch())
        try:
            await listener.run()
        finally:
            watcher.cancel()
            self._listener = None
        return heard[0] if heard else None

    async def _wake(self, detection: Detection, settings) -> None:
        self.last, self.wakes = detection, self.wakes + 1
        logger.info("wake detected")
        # Move first, the way a turn does: the person has just called it and
        # is waiting to see whether it heard.
        try:
            await self._controller.acknowledge()
        except Exception as exc:
            logger.debug("acknowledge failed: %s", exc)
        reply = (settings.reply or "").strip()
        if reply:
            try:
                await self._controller.speech.say_prepared(reply)
            except Exception as exc:
                logger.warning("could not say the wake reply: %s", exc)
        problem = await self._open_conversation()
        self.wake_failure = problem or ""
        if problem:
            logger.warning("woken, but the conversation could not start: %s", problem)

    # -- for the page -------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        phrases = []
        if self._detector is not None:
            phrases = [k.label for k in getattr(self._detector, "keywords", [])]
        return {
            "state": self.state,
            "error": self.error,
            "wake_failure": self.wake_failure,
            "phrases": phrases,
            "wakes": self.wakes,
            "last": (
                {"phrase": self.last.phrase,
                 "seconds_ago": round(time.monotonic() - self.last.at)}
                if self.last else None
            ),
        }
