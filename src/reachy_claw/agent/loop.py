"""The conversation loop: listen, decide, answer, repeat.

Turn-taking today, but not because it has to be. An earlier measurement said
the microphone was suppressed while the robot spoke and concluded the array
was half duplex; that was wrong, and wrong because of the probe. A steady
1kHz tone is exactly what a noise suppressor removes, so it vanished while a
voice would not have. Repeated with speech and a recogniser, a question asked
from across the room comes back word for word even at full playback volume,
and the robot's own sentence never reaches the transcript.

So interrupting is possible and is worth building. It is not built yet: the
loop takes one turn at a time, and barge-in is an addition to it rather than
a different shape.

What the loop owns is the robot: the microphone, the voice, and the single
route to the motors. What it does not own is the answer — that comes from a
`Brain`, which may be one model call or a whole agent, and which is not
allowed to touch the robot at all. Keeping that line sharp is what lets the
two be swapped and measured against each other.

Two things happen before the answer exists, because the answer takes seconds
and a person waiting on a motionless robot decides it has crashed:

*It moves within a millisecond.* `acknowledge()` reaches the first motor
command in about 1.1ms, long before anything has been understood.

*It says a short line it prepared at startup.* Speaking costs no synthesis
for a sentence whose text never changes, so the gap gets covered rather than
optimised away.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field

from ..core.errors import Result
from ..obs.trace import request_context
from ..state.manager import State
from .barge_in import heard_part
from .base import Brain, Reply, Timing, ToolCall, Turn

logger = logging.getLogger("reachy_claw.agent.loop")

#: Said while the brain is still thinking. Prepared at startup, like the
#: filler lines the vision path uses, so saying one costs nothing.
#:
#: A breath, not a sentence. "让我想想" and "我想想啊" were here too and were
#: cut: by the time they are said the robot has already moved — acknowledge()
#: runs before anything is understood — so announcing that it is thinking
#: says a second time what the body has said, and the answer then queues
#: behind a whole spoken clause. "嗯……" costs a fraction of that and reads as
#: a person about to speak rather than as a robot narrating itself.
#:
#: One line rather than a rotation, because this is the sound of drawing
#: breath and people make the same one every time.
THINKING_LINES: tuple[str, ...] = ("嗯……",)

#: Said when a turn produced nothing usable. Silence after someone speaks
#: reads as a broken robot; admitting it did not catch that does not.
CONFUSED_LINES: tuple[str, ...] = (
    "我没太听清，你再说一遍？",
    "抱歉，刚才没听明白。",
)

#: Tools that take long enough to be worth interrupting. A song runs a
#: minute; a look at the camera is over before anybody could talk over it.
INTERRUPTIBLE_TOOLS = frozenset({"reachy_sing", "reachy_dance"})

#: The bar while music plays. Measured on 2026-09-14 at volume 82: the song
#: alone never held above 0.0425 for more than 60 ms, and a person talking
#: over it at a metre still crossed it three times. The speech bar (0.02) let
#: the music alone reach 150 ms, which is too close to a voice's shape.
MUSIC_BAR_RMS = 0.04

#: Said when somebody clearly spoke and nothing came back from the recogniser.
UNCLEAR_LINE = "我没太听清，你再说一遍？"

#: Loud enough that a voice was there, not just the room. The empty turns
#: reported on the robot peaked at 0.19 and 0.36; a quiet room sits under 0.02.
SPOKE_PEAK_RMS = 0.08

#: A reply of a word or two, pre-roll and trailing silence included. Longer
#: than this and empty is not a mumbled 是: with noise outside the window on
#: 2026-09-15 the robot asked "没听清" after 9, 13 and 19 seconds of the room.
SPOKE_MAX_S = 3.0

#: How long the brain gets before the loop gives up on this turn.
BRAIN_TIMEOUT_S = 25.0

#: How often the state is told the turn is still alive while the brain thinks.
THINKING_TOUCH_S = 2.0

#: How long to wait for the brain before covering the silence. A cover line
#: costs a second of speaking that the answer then has to queue behind, so it
#: is worth paying only when there is really a gap: measured, the model takes
#: about two seconds, but a short answer or a cached one could beat this.
COVER_AFTER_S = 0.4

#: How many tools the brain may run before it has to answer. Each one is a
#: robot action plus another model call — measured at roughly a second and a
#: half of somebody standing there — so the budget is small on purpose. When
#: it runs out the brain is asked once more with what it has and no tools
#: offered, which is a worse answer than it wanted but an answer.
MAX_TOOLS_PER_TURN = 2


#: How many windows of silence end the conversation.
#:
#: This is the follow-up window every voice assistant has: after the robot
#: answers, the microphone reopens, and whoever is there may simply keep
#: talking. Two windows rather than one because a desk companion is used
#: while thinking — an eight-second pause to look something up should not
#: hang up on you — and because at a stand it costs nothing to wait a little
#: longer for somebody who walked up mid-sentence.
#:
#: The window itself is the VAD's `max_wait_s`, which already means "give up
#: waiting for somebody to start". There was no need to invent a second timer.
SILENT_WINDOWS_BEFORE_STOP = 2


def _asked_about(call, heard: str):
    """Tell the eye what the person asked, if the brain did not.

    `reachy_see` takes the question so the vision model answers it instead of
    reporting whatever is most interesting in frame. Measured on this machine,
    the local brain never fills it in: nine calls across five rounds, every one
    with no arguments at all — including 「你能看见我手里拿的是什么吗」, the
    case the parameter exists for.

    The loop already has the sentence. Waiting for a model to repeat something
    the loop is holding is the kind of dependency this design exists to avoid,
    so the loop fills it in and the parameter stays for the brains — and the
    external agents — that do use it.
    """
    from dataclasses import replace

    if call.name != "reachy_see" or not heard.strip():
        return call
    if str((call.arguments or {}).get("question") or "").strip():
        return call
    return replace(call, arguments={**(call.arguments or {}), "question": heard})


def _needs_camera(heard: str) -> bool:
    """Explicit requests for a view of the current physical scene.

    This decision cannot be left to the brain: a streamed answer may already
    be spoken by the time we discover that it promised to look without using
    the camera. Keep questions about weather, articles, and videos out of it.
    """
    text = heard.strip()
    if re.search(r"(?:手里拿|拿着).{0,6}(?:什么|吗|？|\?)|拿的是什么|面前有什么|桌上有什么|周围有什么", text):
        return True
    if not re.search(r"看(?:看|一眼|一下|见|到|清楚|得对)|瞧|摄像头|镜头|拍(?:照|张)", text):
        return False
    if re.search(r"天气|新闻|时间|日程|消息|文章|网页|电影|视频|状态", text) and not re.search(
        r"手里|拿着|面前|桌上|周围|画面|照片|镜头|摄像头", text
    ):
        return False
    return True


@dataclass(slots=True)
class LoopStats:
    turns: int = 0
    heard_nothing: int = 0
    brain_failures: int = 0
    #: Replies the person talked over.
    barge_ins: int = 0
    #: Turns where a voice was heard and no words were recognised.
    unclear: int = 0
    #: Time from the end of recording to the start of the answer, per turn.
    answer_ms: list[float] = field(default_factory=list)
    #: The same wait, taken apart. One number cannot say whether to change the
    #: recogniser, the model or the voice, and that is the question people
    #: actually have when they say it is slow.
    timings: list[Timing] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        answers = sorted(self.answer_ms)

        def middle(get) -> int | None:
            values = sorted(get(t) for t in self.timings)
            return round(values[len(values) // 2]) if values else None

        return {
            "turns": self.turns,
            "heard_nothing": self.heard_nothing,
            "brain_failures": self.brain_failures,
            "barge_ins": self.barge_ins,
            "unclear": self.unclear,
            "answer_ms_p50": round(answers[len(answers) // 2]) if answers else None,
            "answer_ms_max": round(max(answers)) if answers else None,
            # Medians rather than means: one turn where the network stalled
            # should not become the description of the afternoon.
            "asr_ms_p50": middle(lambda t: t.asr_ms),
            "brain_ms_p50": middle(lambda t: t.brain_ms),
            "cover_ms_p50": middle(lambda t: t.cover_ms),
            "tool_ms_p50": middle(lambda t: t.tool_ms),
            "tts_ms_p50": middle(lambda t: t.tts_ms),
            "slowest": self.slowest(),
        }

    def slowest(self) -> str:
        """What costs the most on a typical turn.

        From the median rather than the sum. One 65-second song makes `tool`
        the largest total while its median stays 0 — and a song is supposed to
        take a minute, so flagging it sends somebody to fix the one segment
        that is working.
        """
        if not self.timings:
            return ""

        def middle(get) -> float:
            values = sorted(get(t) for t in self.timings)
            return values[len(values) // 2]

        medians = {
            "asr": middle(lambda t: t.asr_ms),
            "brain": middle(lambda t: t.brain_ms),
            "cover": middle(lambda t: t.cover_ms),
            "tool": middle(lambda t: t.tool_ms),
            "tts": middle(lambda t: t.tts_ms),
        }
        name = max(medians, key=lambda k: medians[k])
        return name if medians[name] > 0 else ""


class ConversationLoop:
    def __init__(
        self,
        controller,
        brain: Brain,
        *,
        listen_seconds: float | None = None,
        max_turns: int = 0,
        cover_wait: bool = True,
        tools=None,
        on_turn=None,
        barge_in=None,
        chars_per_s: float = 4.4,
        streaming: bool = False,
    ) -> None:
        self._controller = controller
        self._brain = brain
        # The half of the tool surface that touches the robot. The brain was
        # given the descriptions and never this.
        from .base import ToolSurface

        self._tools = tools or ToolSurface()
        self._listen_seconds = listen_seconds
        self._max_turns = max_turns
        self._cover_wait = cover_wait
        #: Called once per finished turn. Storage lives outside the loop, so
        #: the loop keeps owning the robot and nothing else. Failures here are
        #: swallowed: a robot that stops talking because its diary is full
        #: would be a worse bug than the one the diary exists to solve.
        self._on_turn = on_turn
        #: BargeInSettings, or None to let every reply play to the end.
        self._barge_in = barge_in
        self._chars_per_s = chars_per_s
        #: Speak the answer while the brain is still writing it, when the
        #: brain can. See agent/streaming.py.
        self._streaming = streaming
        #: An interruption whose recording is still open, to be carried on by
        #: the next turn's listen. See agent/barge_in.py.
        self._carry = None
        #: The room's level from the last ordinary listen. A carried-on listen
        #: judges the end of the sentence against it, because the level
        #: measured during playback is pulled down by the echo canceller.
        self._room_rms: float | None = None
        self._stop = asyncio.Event()
        self.history: list[Turn] = []
        self.stats = LoopStats()
        #: Consecutive windows in which nobody spoke. Shown on the page, so
        #: "it is about to hang up" is visible rather than a surprise.
        self.silent_windows = 0
        #: Consecutive turns where a voice was heard and no words came back.
        self._unclear = 0
        #: The turn being taken right now, published the moment the recogniser
        #: answers rather than when the whole turn is done. Nothing waits on
        #: it: the page polls, so writing it costs the turn nothing.
        self.in_flight: dict | None = None

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def stop(self) -> None:
        """Ask the loop to end. Settling the robot is the caller's job —
        see TalkSession.settle, and the finally in run()."""
        self._stop.set()

    async def prepare(self) -> None:
        await self._controller.speech.prewarm(THINKING_LINES + CONFUSED_LINES + (UNCLEAR_LINE,))

    @property
    def carrying(self) -> bool:
        """An interruption is waiting to be listened to."""
        return self._carry is not None

    async def drop_carry(self) -> None:
        """Close a handed-over recording nobody is going to carry on."""
        carry, self._carry = self._carry, None
        if carry is not None:
            try:
                await self._controller.connection.backend.stop_recording()
            except Exception:
                logger.debug("closing a carried recording", exc_info=True)

    async def run(self) -> LoopStats:
        """Take turns until something says to stop.

        Turns follow one another without anybody pressing anything: the
        microphone reopens the moment the robot stops speaking, which is what
        makes it a conversation rather than a sequence of separate questions.
        Silence is what ends it — see SILENT_WINDOWS_BEFORE_STOP.
        """
        self._stop.clear()
        self.silent_windows = 0
        try:
            while not self._stop.is_set():
                if self._max_turns and self.stats.turns >= self._max_turns:
                    break
                before = self.stats.heard_nothing
                unclear_before = self.stats.unclear
                if not await self.turn():
                    break
                if self.stats.unclear > unclear_before:
                    # Asked to repeat: neither silence nor an answer. Resetting
                    # the count here let a loud room alternate "没听清" with a
                    # silent window forever, and the conversation never ended —
                    # found as a test that hung rather than failed.
                    pass
                elif self.stats.heard_nothing > before:
                    self.silent_windows += 1
                    if self.silent_windows >= SILENT_WINDOWS_BEFORE_STOP:
                        logger.info(
                            "nobody spoke for %d windows; ending the conversation",
                            self.silent_windows,
                        )
                        break
                else:
                    self.silent_windows = 0
        finally:
            # However the loop ended — asked to stop, out of turns, or nobody
            # there any more — it is no longer running, and whoever is showing
            # a page has to be able to tell that from "still listening".
            self._stop.set()
            await self.drop_carry()
            await self._controller.state.enter(State.IDLE)
        return self.stats

    async def turn(self) -> bool:
        """One exchange. Returns False when the loop should end."""
        import random

        with request_context():
            carry, self._carry = self._carry, None
            # Said every turn because the interesting case is the one where it
            # is missing. Reported twice on the robot: the person talked over
            # an answer, the barge-in confirmed by their words, the robot
            # stopped — and the turn that followed calibrated from scratch and
            # heard nothing at all for eight seconds, rms exactly zero. Two
            # different faults look like that from outside: a handover that
            # did not happen, and one that did while the microphone was still
            # held by the watcher. This line tells them apart.
            logger.info("turn starts %s", "carrying %.2fs from the interruption"
                        % (len(carry.seed) / 16000) if carry is not None
                        else "with a fresh recording")
            if carry is None:
                listened = await self._controller.listen(self._listen_seconds,
                                                         until_done=True)
                if listened.ok and listened.data.get("room_rms"):
                    self._room_rms = float(listened.data["room_rms"])
            else:
                # Somebody talked over the last reply and is still talking.
                # Pick up from what was already heard rather than starting
                # over, which loses their first words.
                listened = await self._controller.listen(
                    self._listen_seconds, seed=carry.seed, floor=self._room_rms,
                    until_done=True,
                )
            if not listened.ok:
                logger.warning("listening failed")
                self.stats.brain_failures += 1
                return False

            heard = (listened.data.get("transcript") or "").strip()
            started = time.perf_counter()
            if not heard:
                if self._spoke(listened.data) and self._unclear == 0:
                    # Reported on the robot: answering 是 or 对 often showed
                    # "nobody spoke" — the recogniser returns nothing for a
                    # lone short syllable more often than for a sentence. The
                    # robot then sat silent, and the turn counted towards
                    # ending the conversation in the middle of a game. A voice
                    # that was clearly there gets asked to repeat instead.
                    # Once: a second in a row is treated as the room, so a
                    # loud room cannot keep the robot saying it.
                    # Set until words are recognised again, not cleared by the
                    # next empty turn: asking once per stretch of not hearing.
                    self._unclear = 1
                    self.stats.unclear += 1
                    logger.info("somebody spoke (peak %.3f) and nothing was recognised; asking again",
                                float(listened.data.get("peak_rms") or 0))
                    await self._controller.speech.say_prepared(UNCLEAR_LINE)
                    return True
                self.stats.heard_nothing += 1
                logger.info("nobody said anything")
                return True
            self._unclear = 0

            self.stats.turns += 1
            logger.info("heard %d characters", len(heard))

            # The recogniser reports its own latency and the loop used to drop
            # it on the floor along with the rest of the result.
            timing = Timing(asr_ms=float(listened.data.get("asr_latency_ms") or 0.0))
            # Say what was heard now, rather than when the whole turn is over.
            # Nothing waits on this — the page polls — so it costs the turn
            # nothing and it is the difference between watching a robot think
            # and watching a robot that might have misheard you.
            self.in_flight = {
                "heard": heard, "since": time.time(),
                "asr_ms": round(timing.asr_ms),
            }
            try:
                # Move first, before anything is understood. The person is
                # already waiting; a motionless robot is what reads as broken.
                await self._controller.acknowledge()

                observations = []
                if _needs_camera(heard) and any(
                    spec.get("name") == "reachy_see" for spec in self._tools.specs
                ):
                    ran = time.perf_counter()
                    logger.info("explicit visual request: checking camera before answering")
                    observations.append(await self._run_tool(
                        ToolCall("reachy_see", {"question": heard}), heard,
                    ))
                    timing.tool_ms += (time.perf_counter() - ran) * 1000

                if observations and observations[0].startswith((
                    "reachy_see 失败了", "reachy_see 没能执行",
                    "reachy_see 没有返回可读的内容",
                )):
                    reply = Reply(text="抱歉，我现在没能看清画面，你可以再试一次。",
                                  emotion="confused")
                else:
                    reply = await self._decide(heard, timing, observations=observations)
                if self._carry is not None and reply.tool is not None:
                    self.stats.barge_ins += 1
                    self.stats.timings.append(timing)
                    self._remember(Turn(heard=heard, timing=timing, at=time.time(),
                                        interrupted=True))
                    logger.info("tool interrupted; listening again")
                    return True
                await self._perform(heard, reply, started, timing)
            finally:
                self.in_flight = None
            return not reply.farewell

    async def _decide(self, heard: str, timing: Timing | None = None,
                      observations: list[str] | None = None) -> Reply:
        """Ask the brain, run whatever it asks for, ask again.

        Most turns go round once: a desk companion's answers are one step, and
        every extra lap is a robot standing silent. The lap exists for the
        turns that cannot be answered from the transcript alone — "what am I
        holding" cannot, and before this the brain had no way to find out and
        would answer anyway.
        """
        import random

        timing = timing if timing is not None else Timing()
        observations = list(observations or [])
        for lap in range(len(observations), MAX_TOOLS_PER_TURN + 1):
            # Offer no tools on the last lap: asking for one that will not be
            # run leaves the turn with nothing said.
            spent = lap >= MAX_TOOLS_PER_TURN
            thinking = asyncio.ensure_future(self._ask(heard, observations))
            asked_at = time.perf_counter()
            covering = None
            try:
                # Only on the first lap. Later ones already had the robot
                # visibly doing something, which covers the gap better than a
                # line does.
                if self._cover_wait and lap == 0:
                    # Only cover a gap that exists. The line takes a second to
                    # say and the answer has to queue behind it, so saying it
                    # over a brain that has already finished makes the robot
                    # slower rather than more alive.
                    done, _ = await asyncio.wait({thinking}, timeout=COVER_AFTER_S)
                    if not done:
                        covering = asyncio.ensure_future(
                            self._controller.speech.say_prepared(
                                random.choice(THINKING_LINES)
                            )
                        )
                reply = await self._wait_for_brain(thinking)
                answered_at = time.perf_counter()
            except Exception as exc:
                timing.brain_ms += (time.perf_counter() - asked_at) * 1000
                self.stats.brain_failures += 1
                logger.warning("the brain failed: %s", exc)
                return Reply(text=random.choice(CONFUSED_LINES), emotion="confused")
            else:
                timing.brain_ms += (answered_at - asked_at) * 1000
            finally:
                if not thinking.done():
                    thinking.cancel()
                if covering is not None:
                    # One voice at a time: the answer cannot start until the
                    # cover line has finished coming out of the speaker.
                    #
                    # Charged to the cover line rather than to the model, and
                    # only the part that ran past the model's own answer: a
                    # model that is a little slow triggers a line whose
                    # playback then makes the model look slower still, and
                    # somebody reading a merged number would go and change a
                    # model to escape the robot's own voice.
                    waited = time.perf_counter()
                    try:
                        await covering
                    except Exception as exc:      # pragma: no cover - cosmetic
                        logger.debug("cover line failed: %s", exc)
                    timing.cover_ms += (time.perf_counter() - waited) * 1000

            if reply.tool is None or not self._tools or spent:
                if reply.tool is not None and spent:
                    logger.info(
                        "brain requested another tool after its tool budget; answering "
                        "with what it has",
                    )
                return reply
            ran = time.perf_counter()
            observations.append(await self._run_tool(reply.tool, heard))
            timing.tool_ms += (time.perf_counter() - ran) * 1000
            if self._carry is not None:
                # Talked over mid-song. The person is speaking now; asking the
                # brain to comment on the interrupted song first would talk
                # over them in turn.
                return Reply(tool=reply.tool)
        return reply

    async def _wait_for_brain(self, thinking):
        """Wait for the answer, telling the state the turn is still alive.

        The thinking watchdog is 10 s and a model may take 25. Left alone the
        state falls back to IDLE while the robot is still waiting, which stops
        the thinking animation mid-think — the same way a long answer used to
        lose the speech wobble.
        """
        waited = 0.0
        while waited < BRAIN_TIMEOUT_S:
            step = min(THINKING_TOUCH_S, BRAIN_TIMEOUT_S - waited)
            done, _ = await asyncio.wait({thinking}, timeout=step)
            if done:
                return thinking.result()
            waited += step
            try:
                await self._controller.state.touch()
            except Exception:
                logger.debug("could not keep the thinking state alive", exc_info=True)
        raise asyncio.TimeoutError

    def _ask(self, heard: str, observations: list[str]):
        stream = getattr(self._brain, "respond_stream", None) if self._streaming else None
        if stream is not None:
            return stream(heard, self.history, observations)
        # Passed only when there is something to pass. A brain written
        # against the two-argument protocol keeps working: it was never
        # given any tool descriptions, so it never asks for a tool, so
        # this list is never anything but empty for it.
        if observations:
            return self._brain.respond(heard, self.history, observations)
        return self._brain.respond(heard, self.history)

    def _words(self):
        """The recogniser that confirms an interruption, when it can stream."""
        listening = getattr(self._controller, "listening", None)
        return getattr(listening, "streaming_asr", None)

    @staticmethod
    def _spoke(data: dict) -> bool:
        return bool(data.get("voice_detected")) and \
            float(data.get("peak_rms") or 0.0) >= SPOKE_PEAK_RMS and \
            data.get("ended_by") != "no words" and \
            float(data.get("recorded_s") or 0.0) <= SPOKE_MAX_S

    def _remember(self, turn: Turn) -> None:
        """Keep the turn, and offer it to whoever is writing it down."""
        self.history.append(turn)
        if self._on_turn is None:
            return
        try:
            self._on_turn(turn)
        except Exception as exc:
            logger.warning("could not record the turn: %s", exc)

    async def _run_tool(self, call, heard: str = "") -> str:
        """Run one tool and describe the result to the brain in words.

        Failures come back as text rather than as an exception: a tool that
        did not work is something the brain should say out loud, not something
        that costs the person their turn.
        """
        call = _asked_about(call, heard)
        logger.info("brain requested a tool")
        try:
            if self._barge_in is not None and call.name in INTERRUPTIBLE_TOOLS:
                return await self._run_interruptibly(call)
            return await self._tools.run(call.name, call.arguments)
        except Exception as exc:
            logger.warning("tool failed: %s", type(exc).__name__)
            return f"{call.name} 没能执行：{str(exc).strip() or type(exc).__name__}"

    async def _run_interruptibly(self, call) -> str:
        """Run a long tool while listening, and stop it if the person talks.

        Singing is stopped the way the stop button stops it — the music player
        ends between two pushes, and the song's own cleanup stops the dance —
        rather than by cancelling the coroutine under it.
        """
        from dataclasses import replace as _replace

        from .barge_in import SpeechWatch

        asr = self._words()
        if asr is None:
            logger.warning("barge-in unavailable: no streaming recogniser")
            return await self._tools.run(call.name, call.arguments)

        settings = _replace(self._barge_in,
                            bar_rms=max(self._barge_in.bar_rms, MUSIC_BAR_RMS))
        backend = self._controller.connection.backend
        running = asyncio.ensure_future(self._tools.run(call.name, call.arguments))
        watching = asyncio.ensure_future(
            SpeechWatch(backend, settings, asr=asr).run())
        try:
            async with self._controller.microphone.foreground():
                done, _ = await asyncio.wait({running, watching},
                                             return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            for task in (running, watching):
                task.cancel()
            raise

        if watching in done and watching.exception() is None:
            self._carry = watching.result()
            stopped = await self._controller.music.stop()
            try:
                await asyncio.wait_for(running, 3.0 if stopped else 0.5)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                if not running.done():
                    running.cancel()          # a dance: its own finally settles it
                    try:
                        await running
                    except (asyncio.CancelledError, Exception):
                        pass
            return f"{call.name} 被对方打断了"

        watching.cancel()
        try:
            await watching
        except (asyncio.CancelledError, Exception) as exc:
            if not isinstance(exc, asyncio.CancelledError):
                logger.warning("could not listen during tool execution: %s", type(exc).__name__)
        return await running

    async def _perform(
        self, heard: str, reply: Reply, started: float,
        timing: Timing | None = None, *, before: str = "",
    ) -> None:
        """Say it and do it. Gestures do not delay the sentence.

        `before` is what was already said this turn, ahead of a tool — kept
        so the turn is remembered as everything the robot said in it.
        """
        timing = timing if timing is not None else Timing()
        if reply.stream is not None:
            await self._perform_streamed(heard, reply, started, timing, before=before)
            return
        for action in reply.actions:
            asyncio.ensure_future(self._controller.play_motion(action))

        said = reply.text.strip()
        if not said:
            # A turn that neither speaks nor acts is a turn where nothing
            # happened, which is worth recording rather than hiding.
            if not reply.actions:
                logger.warning("the brain returned nothing to say or do")
            self._remember(Turn(
                heard=heard, said=before, actions=reply.actions,
                timing=timing, at=time.time(),
            ))
            self.stats.timings.append(timing)
            return

        say_began = time.perf_counter()
        spoken, interruption = await self._speak(
            lambda: self._controller.speak(said, reply.emotion))
        if interruption is not None:
            self.stats.barge_ins += 1
            self._carry = interruption
            heard_of_it = before + heard_part(
                said, max(0.0, interruption.after_s - 0.1), self._chars_per_s,
            )
            self.stats.timings.append(timing)
            self._remember(Turn(
                heard=heard, said=heard_of_it, emotion=reply.emotion,
                actions=reply.actions, timing=timing, at=time.time(),
                interrupted=True,
            ))
            logger.info("interrupted after %.1fs; played %d characters",
                        interruption.after_s, len(heard_of_it))
            return
        if spoken.ok and not before:
            # What the person feels: from the moment they stopped talking to
            # the moment the answer starts coming out. Not the whole call,
            # which also contains the length of the sentence.
            first_audio = float(spoken.data.get("first_audio_ms") or 0.0)
            timing.tts_ms = first_audio
            self.stats.answer_ms.append(
                (say_began - started) * 1000 + first_audio
            )
        self.stats.timings.append(timing)
        self._remember(Turn(
            heard=heard, said=before + said, emotion=reply.emotion, actions=reply.actions,
            timing=timing, at=time.time(),
        ))
        logger.info(
            "said %d characters  [识别 %.0f 模型 %.0f 垫场 %.0f 工具 %.0f 合成 %.0f ms]",
            len(said), timing.asr_ms, timing.brain_ms, timing.cover_ms,
            timing.tool_ms, timing.tts_ms,
        )

    async def _perform_streamed(self, heard: str, reply: Reply, started: float,
                                timing: Timing, *, before: str = "") -> None:
        """Say an answer that is still being written, a sentence at a time.

        Timed so the parts still add up to the wait: the model is charged
        until its first sentence is whole, the voice from there to the first
        sound. Charging the model only until its first line — the emotion and
        gestures, which arrive almost at once — would make the model look
        fast and the voice slow by the length of a sentence being written.
        """
        import random

        from ..audio.speech import Utterance
        from .streaming import sentences_of, tidy

        for action in reply.actions:
            asyncio.ensure_future(self._controller.play_motion(action))
        progress = Utterance(self._chars_per_s)
        sentences = sentences_of(reply.stream)
        say_began = time.perf_counter()
        try:
            spoken, interruption = await self._speak(
                lambda: self._controller.speak_sentences(sentences, reply.emotion, progress))
        finally:
            await sentences.aclose()

        if progress.first_text_at is not None:
            timing.brain_ms += (progress.first_text_at - say_began) * 1000
            if progress.first_audio_at is not None and not before:
                timing.tts_ms = (progress.first_audio_at - progress.first_text_at) * 1000
                self.stats.answer_ms.append((progress.first_audio_at - started) * 1000)
        else:
            timing.brain_ms += (time.perf_counter() - say_began) * 1000
        said = tidy(progress.text)

        if interruption is not None:
            self.stats.barge_ins += 1
            self._carry = interruption
            heard_of_it = before + tidy(progress.heard(say_began + interruption.after_s - 0.1))
            self.stats.timings.append(timing)
            self._remember(Turn(
                heard=heard, said=heard_of_it or "……", emotion=reply.emotion,
                actions=reply.actions, timing=timing, at=time.time(), interrupted=True,
            ))
            logger.info("interrupted after %.1fs; played %d characters",
                        interruption.after_s, len(heard_of_it))
            return

        if reply.tool is not None and self._tools and not progress.error:
            # "好嘞，这就开唱。" and then the song: the line has been said,
            # now the tool, then the brain again with what it did — the same
            # lap a tool asked for before any words would have taken.
            ran = time.perf_counter()
            observation = await self._run_tool(reply.tool, heard)
            timing.tool_ms += (time.perf_counter() - ran) * 1000
            said = before + said
            if self._carry is not None:
                self.stats.barge_ins += 1
                self.stats.timings.append(timing)
                self._remember(Turn(heard=heard, said=said, emotion=reply.emotion,
                                    actions=reply.actions, timing=timing,
                                    at=time.time(), interrupted=True))
                logger.info("tool interrupted; listening again")
                return
            following = await self._decide(heard, timing, observations=[observation])
            if self._carry is not None and following.tool is not None:
                self.stats.barge_ins += 1                # talked over the second tool
                self.stats.timings.append(timing)
                self._remember(Turn(heard=heard, said=said, timing=timing,
                                    at=time.time(), interrupted=True))
                return
            await self._perform(heard, following, started, timing, before=said)
            return
        said = before + said
        if not said and progress.error:
            # The model failed before it wrote a single sentence. Past the
            # point a fallback brain could have taken over, but not past the
            # point of saying something.
            self.stats.brain_failures += 1
            logger.warning("the brain failed mid-answer")
            said = random.choice(CONFUSED_LINES)
            await self._controller.speech.say_prepared(said)
        elif not said and not reply.actions:
            logger.warning("the brain returned nothing to say or do")
        self.stats.timings.append(timing)
        self._remember(Turn(
            heard=heard, said=said, emotion=reply.emotion, actions=reply.actions,
            timing=timing, at=time.time(),
        ))
        logger.info(
            "said (streamed, %d sentence(s)): %d characters  [识别 %.0f 模型 %.0f 垫场 %.0f 工具 %.0f 合成 %.0f ms]",
            len(progress.sentences), len(said), timing.asr_ms, timing.brain_ms,
            timing.cover_ms, timing.tool_ms, timing.tts_ms,
        )

    async def _speak(self, start):
        """Say it, and stop if somebody starts talking. (result, interruption).

        `start` makes the coroutine that speaks, so a whole sentence and one
        still being written go through the same watching.
        """
        if self._barge_in is None:
            return await start(), None

        asr = self._words()
        if asr is None:
            logger.warning("barge-in unavailable: no streaming recogniser")
            return await start(), None

        from .barge_in import SpeechWatch

        backend = self._controller.connection.backend
        speaking = asyncio.ensure_future(start())
        watching = asyncio.ensure_future(
            SpeechWatch(backend, self._barge_in, asr=asr).run())
        try:
            async with self._controller.microphone.foreground():
                done, _ = await asyncio.wait(
                    {speaking, watching}, return_when=asyncio.FIRST_COMPLETED,
                )
        except BaseException:
            for task in (speaking, watching):
                task.cancel()
            raise

        if watching in done and watching.exception() is None:
            interruption = watching.result()
            speaking.cancel()
            try:
                await speaking
            except (asyncio.CancelledError, Exception):
                pass
            return None, interruption

        watching.cancel()
        try:
            await watching
        except (asyncio.CancelledError, Exception) as exc:
            if not isinstance(exc, asyncio.CancelledError):
                # A watcher that failed costs the interruption, never the reply.
                logger.warning("could not listen for interruptions: %s", exc)
        if speaking.done():
            return speaking.result(), None
        return await speaking, None

    async def aclose(self) -> None:
        await self._brain.aclose()
