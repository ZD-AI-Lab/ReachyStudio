"""The conversation loop, and the line between it and whatever is thinking."""

import asyncio

import pytest

from reachy_claw.agent.base import Reply, Turn
from reachy_claw.agent.fake import FakeBrain
from reachy_claw.agent.loop import ConversationLoop
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController


class _Heard:
    """An ASR that says what the test wants said, in order."""

    name = "scripted"
    sample_rate = 16000

    def __init__(self, *lines: str):
        self._lines = list(lines)
        self.calls = 0

    async def transcribe(self, audio, sample_rate):
        from reachy_claw.audio.asr.base import Transcript

        self.calls += 1
        text = self._lines.pop(0) if self._lines else ""
        return Transcript(text=text, language="zh", latency_ms=1.0)

    async def aclose(self):
        return None


def _controller(*lines: str) -> ReachyController:
    config = Config()
    config.audio.default_listen_s = 1.0      # the smallest the tool allows
    return ReachyController(config, FakeBackend(speed=0.0), asr=_Heard(*lines))


@pytest.fixture
def quiet_means_quiet(monkeypatch):
    """For the tests about silence. The fake microphone always carries a loud
    voice, so an empty transcript from it would otherwise read as somebody
    who spoke and was not understood — which the loop now asks to repeat."""
    from reachy_claw.agent import loop as loop_module
    monkeypatch.setattr(loop_module, "SPOKE_PEAK_RMS", 10.0)


@pytest.mark.asyncio
async def test_a_turn_hears_thinks_and_answers():
    controller = _controller("你好啊")
    async with controller:
        brain = FakeBrain()
        loop = ConversationLoop(controller, brain, max_turns=1, cover_wait=False)
        await loop.prepare()
        stats = await loop.run()

        assert brain.asked == ["你好啊"]
        assert stats.turns == 1
        assert loop.history[0].heard == "你好啊"
        assert loop.history[0].said


@pytest.mark.asyncio
async def test_the_brain_never_touches_the_robot():
    """The loop owns the microphone, the voice and the single route to the
    motors. Keeping that line sharp is what lets a model call and an agent be
    swapped for each other."""
    controller = _controller("动一下")
    async with controller:
        brain = FakeBrain(Reply(text="好", actions=["nod"]))
        loop = ConversationLoop(controller, brain, max_turns=1, cover_wait=False)
        await loop.prepare()
        await loop.run()

    assert not hasattr(brain, "controller")
    assert set(vars(brain)) <= {"_reply", "asked"}


@pytest.mark.asyncio
async def test_it_moves_before_it_has_understood_anything():
    """A person is already waiting by the time the recording ends; a
    motionless robot is what reads as broken."""
    controller = _controller("你在吗")
    async with controller:
        moved_at: list[int] = []

        class _Slow:
            name = "slow"

            async def respond(self, heard, history):
                moved_at.append(len(controller.connection.backend.calls))
                await asyncio.sleep(0.05)
                return Reply(text="在的")

            async def aclose(self):
                return None

        controller.connection.backend.reset_calls()
        loop = ConversationLoop(controller, _Slow(), max_turns=1, cover_wait=False)
        await loop.prepare()
        await loop.run()

        assert moved_at and moved_at[0] > 0, "it had already moved"


@pytest.mark.asyncio
async def test_one_window_of_silence_does_not_end_the_conversation(quiet_means_quiet):
    """A pause is not a goodbye.

    A desk companion is talked to while thinking, and hanging up on an
    eight-second silence would end the conversation every time somebody
    looked something up mid-sentence.
    """
    controller = _controller("", "你好")
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), max_turns=1, cover_wait=False)
        await loop.prepare()
        stats = await loop.run()

        assert stats.heard_nothing == 1
        assert stats.turns == 1, "the loop hung up before hearing anybody"


@pytest.mark.asyncio
async def test_two_windows_of_silence_end_it(quiet_means_quiet):
    """And a conversation nobody is having has to end on its own.

    Otherwise the microphone stays open for the rest of the day after the
    person at the stand walks away.
    """
    from reachy_claw.agent.loop import SILENT_WINDOWS_BEFORE_STOP

    assert SILENT_WINDOWS_BEFORE_STOP == 2
    controller = _controller("", "", "你好")
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), cover_wait=False)
        await loop.prepare()
        stats = await loop.run()

        assert stats.heard_nothing == 2
        assert stats.turns == 0, "it should have stopped before the third window"
        assert not loop.running


@pytest.mark.asyncio
async def test_being_spoken_to_resets_the_countdown(quiet_means_quiet):
    """One silence, an answer, another silence — that is not two in a row."""
    controller = _controller("", "你好", "")
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), max_turns=1, cover_wait=False)
        await loop.prepare()
        await loop.run()
        assert loop.silent_windows == 0, "the count survived somebody speaking"


@pytest.mark.asyncio
async def test_a_broken_brain_still_gets_an_answer_out():
    """Silence after someone speaks reads as a broken robot. Admitting it did
    not catch that does not."""
    controller = _controller("说点什么")
    async with controller:
        class _Broken:
            name = "broken"

            async def respond(self, heard, history):
                raise RuntimeError("模型挂了")

            async def aclose(self):
                return None

        loop = ConversationLoop(controller, _Broken(), max_turns=1, cover_wait=False)
        await loop.prepare()
        stats = await loop.run()

        assert stats.brain_failures == 1
        assert loop.history[0].said, "it said something rather than nothing"


@pytest.mark.asyncio
async def test_a_brain_that_hangs_does_not_hang_the_robot():
    controller = _controller("在吗")
    async with controller:
        from reachy_claw.agent import loop as loop_module

        class _Hangs:
            name = "hangs"

            async def respond(self, heard, history):
                await asyncio.sleep(60)

            async def aclose(self):
                return None

        original = loop_module.BRAIN_TIMEOUT_S
        loop_module.BRAIN_TIMEOUT_S = 0.1
        try:
            loop = ConversationLoop(controller, _Hangs(), max_turns=1, cover_wait=False)
            await loop.prepare()
            stats = await asyncio.wait_for(loop.run(), 10)
        finally:
            loop_module.BRAIN_TIMEOUT_S = original

        assert stats.brain_failures == 1


@pytest.mark.asyncio
async def test_a_farewell_ends_the_loop():
    controller = _controller("再见", "还在吗")
    async with controller:
        brain = FakeBrain()
        loop = ConversationLoop(controller, brain, max_turns=5, cover_wait=False)
        await loop.prepare()
        await loop.run()

        assert brain.asked == ["再见"], "it stopped rather than asking again"


@pytest.mark.asyncio
async def test_history_reaches_the_brain():
    controller = _controller("第一句", "第二句")
    async with controller:
        seen: list[list[Turn]] = []

        class _Remembers:
            name = "remembers"

            async def respond(self, heard, history):
                seen.append(list(history))
                return Reply(text="嗯")

            async def aclose(self):
                return None

        loop = ConversationLoop(controller, _Remembers(), max_turns=2, cover_wait=False)
        await loop.prepare()
        await loop.run()

        assert seen[0] == []
        assert [t.heard for t in seen[1]] == ["第一句"]


@pytest.mark.asyncio
async def test_gestures_do_not_delay_the_sentence():
    """A gesture accompanies an answer; it does not gate it."""
    controller = _controller("点个头")
    async with controller:
        loop = ConversationLoop(
            controller, FakeBrain(Reply(text="好的", actions=["nod", "happy"])),
            max_turns=1, cover_wait=False,
        )
        await loop.prepare()
        await loop.run()

        assert loop.history[0].actions == ["nod", "happy"]
        assert loop.history[0].said == "好的"


# -- what the model says, and what survives it --------------------------

def test_prose_instead_of_the_object_is_still_spoken():
    """A model that ignores the format is not worth a silent robot."""
    from reachy_claw.agent.direct import parse

    reply = parse("我看了一下，桌上有个键盘。")
    assert reply.text == "我看了一下，桌上有个键盘。"
    assert reply.emotion == "neutral"


def test_a_fenced_object_is_unwrapped():
    from reachy_claw.agent.direct import parse

    reply = parse('```json\n{"text": "在的", "emotion": "happy"}\n```')
    assert reply.text == "在的"
    assert reply.emotion == "happy"


def test_a_truncated_object_gives_up_its_sentence():
    """Reading its own braces aloud is worse than a sentence that stops."""
    from reachy_claw.agent.direct import parse

    assert parse('{"text": "话说到一半就断了').text == "话说到一半就断了"
    assert parse("{完全没法解析").text == "", "and gibberish is not spoken"


def test_invented_gestures_cost_the_gesture_not_the_sentence():
    from reachy_claw.agent.direct import parse

    reply = parse('{"text": "好", "actions": ["nod", "backflip", "moonwalk"]}')
    assert reply.text == "好"
    assert reply.actions == ["nod"]


def test_a_pile_of_gestures_is_trimmed():
    """A sentence with four gestures on it is a seizure."""
    from reachy_claw.agent.actions import clean

    assert len(clean(["nod", "happy", "look_left", "look_right", "excited"])) == 3


def test_the_prompt_offers_only_motions_that_exist():
    from reachy_claw.agent.actions import allowed
    from reachy_claw.agent.direct import system_prompt
    from reachy_claw.motion.presets import PRESETS

    filled = system_prompt()
    for name in allowed():
        assert name in PRESETS
        assert name in filled


def test_the_emotions_the_prompt_offers_are_ones_the_voice_knows():
    """One vocabulary. A mood the prompt offers and the voice cannot colour
    would be a mismatch the person hears without being able to name it."""
    from reachy_claw.audio.emotion import COLOURS
    from reachy_claw.agent.direct import system_prompt

    offered = system_prompt().split("emotion 从这些里选：")[1].split("\n")[0].split()
    assert set(offered) <= set(COLOURS), set(offered) - set(COLOURS)


def test_prose_followed_by_the_object_does_not_get_read_aloud():
    """Found against the live model: it sometimes writes the sentence in prose
    and then appends the object. Treating that as prose made the robot read
    its own JSON out loud."""
    from reachy_claw.agent.direct import parse

    reply = parse(
        '我会转头、晃天线。\n'
        '{"text": "我会转头、晃天线。", "emotion": "curious", '
        '"actions": ["antenna_wiggle"], "farewell": false}'
    )
    assert reply.text == "我会转头、晃天线。"
    assert reply.emotion == "curious"
    assert reply.actions == ["antenna_wiggle"]
    assert "{" not in reply.text


def test_an_object_buried_in_prose_is_still_found():
    from reachy_claw.agent.direct import parse

    reply = parse('好的，这是我的回答 {"text": "在的", "emotion": "happy"} 完毕')
    assert reply.text == "在的"


def test_braces_inside_a_sentence_do_not_break_it():
    """A sentence can contain braces, and so can a JSON string. Brace matching
    that ignores what is inside quotes gets this right; a regex gets it right
    until the day it does not."""
    from reachy_claw.agent.direct import parse

    reply = parse('{"text": "他说「{笑}」然后走了", "emotion": "happy"}')
    assert reply.text == "他说「{笑}」然后走了"


def test_leftover_braces_never_reach_the_speaker():
    from reachy_claw.agent.direct import parse

    for content in ('说完了 {"emotion": "happy"}', '```json\n{"a":1}\n```说完了'):
        assert "{" not in parse(content).text
        assert "}" not in parse(content).text


@pytest.mark.asyncio
async def test_a_fast_answer_is_not_delayed_by_a_cover_line():
    """The cover line takes a second to say and the answer queues behind it.
    Saying it over a brain that has already finished makes the robot slower,
    not more alive."""
    controller = _controller("在吗")
    async with controller:
        loop = ConversationLoop(
            controller, FakeBrain(Reply(text="在的")), max_turns=1, cover_wait=True,
        )
        await loop.prepare()

        said: list[str] = []
        original = controller.speech.say_prepared

        async def watched(text):
            said.append(text)
            return await original(text)

        controller.speech.say_prepared = watched
        await loop.run()

        from reachy_claw.agent.loop import THINKING_LINES
        assert not [x for x in said if x in THINKING_LINES], "nothing to cover"


@pytest.mark.asyncio
async def test_a_slow_answer_does_get_covered():
    controller = _controller("在吗")
    async with controller:
        from reachy_claw.agent import loop as loop_module

        class _Slow:
            name = "slow"

            async def respond(self, heard, history):
                await asyncio.sleep(0.3)
                return Reply(text="在的")

            async def aclose(self):
                return None

        loop = ConversationLoop(controller, _Slow(), max_turns=1, cover_wait=True)
        await loop.prepare()

        said: list[str] = []
        original = controller.speech.say_prepared

        async def watched(text):
            said.append(text)
            return await original(text)

        controller.speech.say_prepared = watched

        original_after = loop_module.COVER_AFTER_S
        loop_module.COVER_AFTER_S = 0.05
        try:
            await loop.run()
        finally:
            loop_module.COVER_AFTER_S = original_after

        assert [x for x in said if x in loop_module.THINKING_LINES]


def test_the_persona_is_editable_and_the_contract_is_not():
    """Edited away by accident, the format contract would take the emotions
    and the gestures with it — quietly, with nothing reporting a change."""
    from reachy_claw.agent.direct import DEFAULT_PERSONA, system_prompt

    mine = system_prompt("你是一个很毒舌的机器人。")
    assert "毒舌" in mine
    assert DEFAULT_PERSONA not in mine, "my persona replaced the default one"
    for required in ("JSON", "actions", "emotion", "farewell"):
        assert required in mine, f"{required} survived the edit"


def test_an_empty_persona_falls_back_to_the_default_one():
    from reachy_claw.agent.direct import DEFAULT_PERSONA, system_prompt

    assert DEFAULT_PERSONA in system_prompt("")
    assert DEFAULT_PERSONA in system_prompt("   ")


@pytest.mark.asyncio
async def test_the_ark_only_value_never_reaches_a_second_vendor():
    """Ark's own "enabled/auto" must not go out to anything else.

    This used to assert the field was absent entirely, which was right while
    "none" meant let the endpoint decide. It no longer does: measured, DeepSeek
    decides to think, and can spend a whole answer's token budget doing it and
    return nothing. So "none" now sends the two switches that turn reasoning
    off — and what still must never go out is Ark's own vocabulary.
    """
    import json as _json

    import httpx

    from reachy_claw.agent.direct import DirectBrain

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(_json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"text": "好"}'}}]
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await DirectBrain("k", thinking="none", client=client).respond("在吗", [])
    assert seen.get("thinking") == {"type": "disabled"}
    assert seen.get("reasoning_effort") == "none"
    assert seen["thinking"]["type"] not in ("enabled", "auto", "none")

    # 「关」 in the console is this word, and it has to switch reasoning off
    # everywhere, not only where Ark's switch is understood. Measured against
    # Ollama on 2026-09-20: `thinking: {"type": "disabled"}` on its own left
    # qwen3.8:27b reasoning — 75 characters nobody reads, charged to
    # agent.max_tokens — and `reasoning_effort: "none"` switched it off.
    seen.clear()
    await DirectBrain("k", thinking="disabled", client=client).respond("在吗", [])
    assert seen["thinking"] == {"type": "disabled"}
    assert seen.get("reasoning_effort") == "none"

    seen.clear()
    await DirectBrain("k", thinking="enabled", client=client).respond("在吗", [])
    assert seen["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in seen, "asked for thinking and got it turned off"


@pytest.mark.asyncio
async def test_a_backup_model_answers_when_the_first_cannot_be_reached():
    """A model that answered badly has still answered. Only a model that could
    not be reached leaves the robot silent, and that is worth a second."""
    from reachy_claw.agent.fallback import FallbackBrain

    class _Down:
        name = "down"

        async def respond(self, heard, history):
            raise ConnectionError("接入点连不上")

        async def aclose(self):
            return None

    brain = FallbackBrain(_Down(), FakeBrain(Reply(text="备选顶上了")))
    reply = await brain.respond("在吗", [])

    assert reply.text == "备选顶上了"
    assert brain.fell_back == 1
    assert brain.name == "down→fake"


@pytest.mark.asyncio
async def test_a_disappointing_answer_is_not_retried_elsewhere():
    """Spending the person's patience to get a second opinion nobody asked
    for is worse than the first answer."""
    from reachy_claw.agent.fallback import FallbackBrain

    backup = FakeBrain(Reply(text="没轮到我"))
    brain = FallbackBrain(FakeBrain(Reply(text="嗯")), backup)

    assert (await brain.respond("在吗", [])).text == "嗯"
    assert brain.fell_back == 0
    assert backup.asked == []


def test_the_two_endpoints_are_told_apart_by_name():
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import build_brain

    config = Config()
    config.agent.brain = "direct"
    config.agent.api_key = "k"
    config.agent.fallback = "openai"
    config.agent.openai_model = "some-model"
    config.agent.openai_api_key = "k2"

    assert build_brain(config).name == "direct:doubao-seed-2-1-pro-260628→openai:some-model"


def test_a_backup_that_is_not_configured_does_not_break_the_primary():
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import build_brain

    config = Config()
    config.agent.brain = "direct"
    config.agent.api_key = "k"
    config.agent.fallback = "openai"          # but no model id
    assert build_brain(config).name.startswith("direct:")


@pytest.mark.asyncio
async def test_ending_a_conversation_puts_the_robot_down():
    """Reported: the page said the conversation had ended and the robot kept
    moving. Ending a turn is not the same as settling the robot — the state
    machine was still in listening or thinking, and its ambient animation
    loops until something changes the state."""
    from reachy_claw.agent.session import TalkSession
    from reachy_claw.state.manager import State

    controller = _controller("你好")
    async with controller:
        session = TalkSession(controller)
        await session.start(FakeBrain(), listen_seconds=1.0, cover_wait=False)

        # However a turn left it, ending has to bring it back.
        await controller.state.enter(State.THINKING)
        assert controller.state.current is State.THINKING

        await session.stop()

        assert controller.state.current is State.IDLE
        assert controller.arbiter.current_motion is None


@pytest.mark.asyncio
async def test_conversation_opens_without_waiting_for_filler_prewarm(monkeypatch):
    """A slow local voice must not hold the first microphone turn closed."""
    from reachy_claw.agent.loop import ConversationLoop
    from reachy_claw.agent.session import TalkSession

    async def slow_prepare(self):
        raise AssertionError("session start should not prewarm the voice")

    monkeypatch.setattr(ConversationLoop, "prepare", slow_prepare)
    controller = _controller("你好")
    async with controller:
        session = TalkSession(controller)
        await asyncio.wait_for(
            session.start(FakeBrain(), listen_seconds=1.0, cover_wait=False), 1
        )
        assert session.running
        await session.stop()


@pytest.mark.asyncio
async def test_settling_survives_a_robot_that_will_not_settle():
    """A robot that cannot be put down has bigger problems than a
    conversation that has ended."""
    from reachy_claw.agent.session import TalkSession

    controller = _controller("你好")
    async with controller:
        session = TalkSession(controller)
        await session.start(FakeBrain(), listen_seconds=1.0, cover_wait=False)

        async def refuse(*_a, **_kw):
            raise RuntimeError("电机罢工")

        controller.motion.reset_pose = refuse
        await session.stop()          # must not raise
        assert session.running is False


@pytest.mark.asyncio
async def test_the_brain_can_look_before_it_answers():
    """The turn that could not be answered from the transcript.

    "What am I holding" is not in what the person said. Before the tool
    surface the brain had no way to find out and answered anyway.
    """
    from reachy_claw.agent.base import Reply, ToolCall, ToolSurface

    ran: list[tuple[str, dict]] = []

    async def run(name, arguments):
        ran.append((name, arguments))
        return "一只蓝色的马克杯"

    class _Curious:
        name = "curious"

        def __init__(self):
            self.calls = 0

        async def respond(self, heard, history, observations=()):
            self.calls += 1
            if not observations:
                return Reply(tool=ToolCall("reachy_see"))
            return Reply(text=f"看到了{observations[0]}")

    brain = _Curious()
    controller = _controller("我手里拿的是什么")
    loop = ConversationLoop(
        controller, brain, cover_wait=False, max_turns=1,
        tools=ToolSurface(specs=[{"name": "reachy_see", "description": "看",
                                  "parameters": {}}], run=run),
    )
    async with controller:
        await loop.run()

    assert ran == [("reachy_see", {"question": "我手里拿的是什么"})], (
        "the eye was not told what the person asked")
    assert brain.calls == 1, "the brain should answer with the camera result"
    assert loop.history[-1].said == "看到了一只蓝色的马克杯"


@pytest.mark.asyncio
async def test_a_visual_question_uses_the_camera_even_when_the_brain_would_guess():
    """A local brain said 'I looked' without calling the eye, then guessed."""
    from reachy_claw.agent.base import ToolSurface

    seen = []

    async def run(name, arguments):
        seen.append((name, arguments))
        return "一本书"

    class _Guessing:
        name = "guessing"

        async def respond(self, heard, history, observations=()):
            return Reply(text="看到了一本书" if observations else "我看看啊")

    controller = _controller("你看我手里拿的是什么？")
    loop = ConversationLoop(
        controller, _Guessing(), cover_wait=False, max_turns=1,
        tools=ToolSurface(specs=[{"name": "reachy_see", "description": "看"}], run=run),
    )
    async with controller:
        await loop.run()

    assert seen == [("reachy_see", {"question": "你看我手里拿的是什么？"})]
    assert loop.history[-1].said == "看到了一本书"


@pytest.mark.asyncio
async def test_a_failed_camera_does_not_get_a_guessed_visual_answer():
    from reachy_claw.agent.base import ToolSurface

    async def run(name, arguments):
        return "reachy_see 失败了：摄像头暂时不可用"

    class _Guessing:
        name = "guessing"

        async def respond(self, heard, history, observations=()):
            return Reply(text="我看见一杯咖啡")

    controller = _controller("看我手里拿的是什么")
    loop = ConversationLoop(
        controller, _Guessing(), cover_wait=False, max_turns=1,
        tools=ToolSurface(specs=[{"name": "reachy_see", "description": "看"}], run=run),
    )
    async with controller:
        await loop.run()

    assert "没能看清" in loop.history[-1].said


def test_camera_request_does_not_include_online_information_queries():
    from reachy_claw.agent.loop import _needs_camera

    for text in ("你看看我拿的是什么", "看到了吗？", "你要不要再看一眼？"):
        assert _needs_camera(text)
    for text in ("帮我看看今天的天气", "看看新闻", "看一下你的状态",
                 "我手里拿的是一本书", "你好"):
        assert not _needs_camera(text)


@pytest.mark.asyncio
async def test_a_brain_that_only_asks_for_tools_still_has_to_answer():
    """A budget, because each lap is a robot standing silent.

    Without one, a brain that keeps asking for the same tool holds the person
    there indefinitely and never says a word.
    """
    from reachy_claw.agent.base import Reply, ToolCall, ToolSurface
    from reachy_claw.agent.loop import MAX_TOOLS_PER_TURN

    ran = 0

    async def run(name, arguments):
        nonlocal ran
        ran += 1
        return "看到一面墙"

    class _Greedy:
        name = "greedy"

        async def respond(self, heard, history, observations=()):
            # Never satisfied, and on the last lap it is offered no tools, so
            # what it returns then is what the person hears.
            if len(observations) >= MAX_TOOLS_PER_TURN:
                return Reply(text="我看过了，是一面墙")
            return Reply(tool=ToolCall("reachy_see"))

    controller = _controller("你看看")
    loop = ConversationLoop(
        controller, _Greedy(), cover_wait=False, max_turns=1,
        tools=ToolSurface(specs=[{"name": "reachy_see", "description": "看",
                                  "parameters": {}}], run=run),
    )
    async with controller:
        await loop.run()

    assert ran == MAX_TOOLS_PER_TURN
    assert loop.history[-1].said == "我看过了，是一面墙"


@pytest.mark.asyncio
async def test_a_failing_tool_costs_the_tool_and_not_the_turn():
    from reachy_claw.agent.base import Reply, ToolCall, ToolSurface

    async def run(name, arguments):
        raise RuntimeError("动作执行失败")

    class _Asks:
        name = "asks"

        async def respond(self, heard, history, observations=()):
            if not observations:
                return Reply(tool=ToolCall("reachy_dance"))
            assert "动作执行失败" in observations[0]
            return Reply(text="我现在不能跳舞")

    # Camera failures deliberately bypass the brain to prevent invented
    # visual answers. Exercise the ordinary tool-failure path with motion.
    controller = _controller("跳个舞")
    loop = ConversationLoop(
        controller, _Asks(), cover_wait=False, max_turns=1,
        tools=ToolSurface(specs=[{"name": "reachy_dance", "description": "跳舞",
                                  "parameters": {}}], run=run),
    )
    async with controller:
        await loop.run()
    assert loop.history[-1].said == "我现在不能跳舞"


def test_the_brain_is_never_handed_a_way_to_run_a_tool():
    """The invariant the whole split exists for.

    The loop owns the robot; the brain owns the answer. A brain given the
    executor instead of the descriptions would still work, and the seam that
    lets one model call and a whole external agent be swapped for each other
    would be gone without anything failing to say so.
    """
    import inspect

    from reachy_claw.agent.direct import DirectBrain
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.tools.registry import brain_surface

    surface = brain_surface(ReachyController(Config(), FakeBackend()))
    assert surface.specs and surface.run is not None

    brain = DirectBrain("k", tools=surface.specs)
    held = [v for v in vars(brain).values()]
    assert not any(callable(v) and inspect.iscoroutinefunction(v) for v in held), (
        "the brain is holding something it could call"
    )
    # And what it does hold is describable in full as text.
    import json
    json.dumps(brain._tools, ensure_ascii=False)


@pytest.mark.asyncio
async def test_the_brain_gets_a_description_rather_than_a_picture_it_cannot_read():
    """The turn where the robot invented a reason it could not see.

    reachy_see answers MCP with an image block, which is right for an agent
    that can look at one. The conversation's own brain is a text model: the
    image reached it as "reachy_see 没有返回可读的内容", and it produced a
    fluent excuse about the lighting — in a room measured at 115/255
    brightness with too_dark false. On this path the picture has to go to the
    vision model first, and the brain gets the sentence it wrote.
    """
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.tools.registry import brain_surface

    class _Vision:
        name = "test-eyes"

        async def describe(self, _jpeg, _prompt):
            from reachy_claw.model.base import Description

            return Description(text="桌上有一只蓝色的马克杯", model="test-eyes",
                               latency_ms=12.0)

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        surface = brain_surface(controller, vision=lambda: _Vision())
        said = await surface.run("reachy_see", {})
        assert "蓝色的马克杯" in said, (
            f"the brain must receive words it can read, got {said!r}"
        )
        assert "没有返回可读的内容" not in said
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_without_a_vision_model_the_brain_is_told_so_plainly():
    """Rather than being handed something unreadable to explain away."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.tools.registry import brain_surface

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        surface = brain_surface(controller)          # no vision model wired
        said = await surface.run("reachy_see", {})
        assert "没有返回可读的内容" in said, (
            "the brain has to be told the tool gave it nothing, not left to guess"
        )
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_looking_for_the_brain_does_not_answer_out_loud_as_well():
    """Reported: the robot answered twice, and only the second was logged.

    look_and_describe was written for the console's 看一眼 button, where
    describing and saying are one action. Handing it to the brain handed over
    the robot's mouth along with its eyes: the raw description was spoken,
    then the brain spoke the sentence it built from it, and the transcript
    showed only the second.
    """
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.model.base import Description
    from reachy_claw.tools.registry import brain_surface

    class _Vision:
        name = "test-eyes"

        async def describe(self, _jpeg, _prompt):
            return Description(text="桌上有一只蓝色的马克杯", model="test-eyes",
                               latency_ms=8.0)

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        backend = controller.connection.backend
        backend.pushed_audio.clear()

        surface = brain_surface(controller, vision=lambda: _Vision())
        said = await surface.run("reachy_see", {})

        assert "蓝色的马克杯" in said, "the brain still needs the words"
        assert backend.pushed_samples == 0, (
            "the robot spoke the description as well as handing it over"
        )
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_the_demo_button_still_speaks():
    """The other caller owns its reply, and must keep saying it out loud."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.model.base import Description

    class _Vision:
        name = "test-eyes"

        async def describe(self, _jpeg, _prompt):
            return Description(text="一只蓝色的马克杯", model="test-eyes",
                               latency_ms=8.0)

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        backend = controller.connection.backend
        backend.pushed_audio.clear()
        result = await controller.look_and_describe(_Vision(), "")
        assert result.ok and result.data["spoken"] is True
        assert backend.pushed_samples > 0, "the demo button went silent"
    finally:
        await controller.stop()


def test_material_reaches_the_model_whole_with_instructions_of_its_own():
    """A knowledge base of a couple of thousand characters is a prompt, not
    an index.

    The model sees all of it, which beats the top few passages retrieval
    would return, and retrieval's own failure — a wrong passage used with
    confidence — cannot arise. The instructions above it matter as much as
    the text: without them the robot reads it aloud like a brochure, or drags
    it into questions it has nothing to do with.
    """
    from reachy_claw.agent.direct import system_prompt

    material = "本次展示的是 ReachyStudio，由某某团队开发。"
    with_it = system_prompt("你是小智", knowledge=material)
    without = system_prompt("你是小智")

    assert material in with_it, "the material has to be there in full"
    assert "【资料】" not in without, "an empty section invites an apology"

    # The three things the wording has to say, each earned from a way it
    # goes wrong: reciting, forcing, and narrating its own sources.
    assert "自己的话" in with_it
    assert "没有的，就照常回答" in with_it
    assert "根据资料" in with_it        # named so it is not said


def test_the_material_is_configurable_and_separate_from_the_persona():
    """Who it is and what it knows are different things, and mixing them
    makes both harder to edit."""
    from reachy_claw.core.config import Config
    from reachy_claw.web.schema import known_keys

    assert Config().agent.knowledge == ""
    assert "agent.knowledge" in known_keys()
    assert "agent.persona" in known_keys()


def test_the_material_field_is_not_a_single_line_box():
    """It is pages of text. It was going into the same input as an IP address."""
    from reachy_claw.web.schema import CARDS

    fields = {f.key: f for card in CARDS for f in card.fields}
    assert fields["agent.knowledge"].kind == "multiline"
    assert fields["agent.persona"].kind == "multiline"


def test_a_local_model_needs_no_key_and_the_cloud_ones_still_do():
    """The offline brain was the one thing that could not run offline.

    DirectBrain refused to construct without an API key — right for a cloud
    endpoint, where an empty key fails on the first turn in front of somebody
    instead of at startup. Ollama has no key to check.
    """
    import pytest

    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_brain

    config = Config()
    config.agent.ollama_model = "qwen3:8b"
    local = _one_brain(config, "ollama")
    assert local.name.startswith("ollama:")

    with pytest.raises(Exception, match="API Key"):
        _one_brain(Config(), "direct")


def test_three_endpoints_do_not_share_one_set_of_fields():
    """DeepSeek and Ollama both speak the OpenAI shape. With one set of
    fields between them, naming three models would mean overwriting one."""
    from reachy_claw.web.schema import known_keys

    keys = known_keys()
    for key in ("agent.model", "agent.base_url",
                "agent.openai_model", "agent.openai_base_url",
                "agent.ollama_model", "agent.ollama_base_url"):
        assert key in keys, key


@pytest.mark.asyncio
async def test_an_empty_key_sends_no_authorization_header():
    """An empty bearer token is rejected by some servers rather than ignored.

    Checked by looking at the request that goes out, not at the source that
    builds it: what matters is the header on the wire.
    """
    from reachy_claw.agent.direct import DirectBrain

    seen = {}

    class _Response:
        status_code = 200

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": '{"text": "在"}'}}]}

        text = ""

    class _Client:
        @staticmethod
        async def post(url, **kwargs):
            seen.update(kwargs.get("headers") or {})
            seen["url"] = url
            return _Response()

        @staticmethod
        async def aclose():
            return None

    local = DirectBrain("", model="qwen3:8b", needs_key=False,
                        base_url="http://localhost:11434/v1", client=_Client())
    await local.respond("你好", [])
    assert "Authorization" not in seen, f"sent {seen}"
    assert seen["url"] == "http://localhost:11434/v1/chat/completions"

    cloud = DirectBrain("a-key", model="m", client=_Client())
    seen.clear()
    await cloud.respond("你好", [])
    assert seen.get("Authorization") == "Bearer a-key"


@pytest.mark.asyncio
async def test_reasoning_is_switched_off_and_the_refusal_is_survived():
    """"Send nothing and let the endpoint decide" meant it decided to think.

    Measured against DeepSeek v4-flash: 57 completion tokens of reasoning and
    zero of answer, with finish_reason "stop" — the model considered itself
    finished having only thought. Not a reliable failure either: the same
    prompt answers fine when it happens to think less, which at a stand is
    worse than never working.

    But the switches were left out for a reason — an endpoint that has never
    heard of them rejects the whole request — so they are sent once and
    dropped for good on the first refusal.
    """
    from reachy_claw.agent.direct import DirectBrain

    sent: list[dict] = []

    def _client(fail_on_thinking: bool):
        class _Response:
            status_code = 200
            text = ""

            @staticmethod
            def json():
                return {"choices": [{"message": {"content": '{"text": "在"}'}}]}

        class _Bad:
            status_code = 400
            text = '{"error": {"message": "unknown parameter: thinking"}}'

            @staticmethod
            def json():
                return {"error": {"message": "unknown parameter: thinking"}}

        class _C:
            @staticmethod
            async def post(url, **kwargs):
                body = kwargs.get("json") or {}
                # A copy: the retry pops keys off the very dict that was
                # sent, so storing the reference would rewrite history.
                sent.append(dict(body))
                if fail_on_thinking and "thinking" in body:
                    return _Bad()
                return _Response()

            @staticmethod
            async def aclose():
                return None
        return _C()

    # An endpoint that takes them: they go out and keep going out.
    accepts = DirectBrain("k", model="m", thinking="none", client=_client(False))
    await accepts.respond("你好", [])
    await accepts.respond("你好", [])
    assert all(b.get("thinking") == {"type": "disabled"} for b in sent), sent
    assert all(b.get("reasoning_effort") == "none" for b in sent)

    # One that refuses them: tried once, dropped, and the answer still arrives.
    sent.clear()
    refuses = DirectBrain("k", model="m", thinking="none", client=_client(True))
    reply = await refuses.respond("你好", [])
    assert reply.text == "在", "the refusal was not recovered from"
    assert "thinking" in sent[0] and "thinking" not in sent[-1]

    sent.clear()
    await refuses.respond("你好", [])
    assert "thinking" not in sent[0], "it kept paying for the retry every turn"


class _Hangs:
    """An ASR that never answers, so a turn can be caught mid-flight."""

    name = "hangs"
    sample_rate = 16000

    def __init__(self):
        self.started = asyncio.Event()
        self.calls = 0

    async def transcribe(self, audio, sample_rate):
        self.calls += 1
        self.started.set()
        await asyncio.Event().wait()      # forever

    async def aclose(self):
        return None


@pytest.mark.asyncio
async def test_skipping_a_turn_leaves_the_conversation_open():
    """Reported: press 「停止本轮」 mid-conversation and it never listens
    again — the page shows 待机 with the conversation still nominally open.

    run() sets its stop flag in a finally, so cancelling the turn also marks
    the loop as ended; skip_turn then declined to restart it. The whole point
    of skip is that the conversation survives the turn.
    """
    from reachy_claw.agent.session import TalkSession

    config = Config()
    config.audio.default_listen_s = 1.0
    asr = _Hangs()
    controller = ReachyController(config, FakeBackend(speed=0.0), asr=asr)
    async with controller:
        session = TalkSession(controller)
        await session.start(FakeBrain(), listen_seconds=1.0, cover_wait=False)
        await session.converse()
        await asyncio.wait_for(asr.started.wait(), 5)

        assert await session.skip_turn() is True

        assert session.running, "the conversation was ended by skipping a turn"
        asr.started.clear()
        # It has to be listening again, not merely flagged as running.
        await asyncio.wait_for(asr.started.wait(), 5)
        assert session.busy

        await session.stop()


@pytest.mark.asyncio
async def test_skipping_a_turn_does_not_switch_press_to_talk_into_continuous():
    """Press-to-talk exists for a room that clears the voice threshold on its
    own. Skipping a turn there must drop the turn and stop — a loop that
    reopens its own microphone would answer the room all afternoon."""
    from reachy_claw.agent.session import TalkSession

    config = Config()
    config.audio.default_listen_s = 1.0
    asr = _Hangs()
    controller = ReachyController(config, FakeBackend(speed=0.0), asr=asr)
    async with controller:
        session = TalkSession(controller)
        await session.start(FakeBrain(), listen_seconds=1.0,
                            cover_wait=False, continuous=False)
        await session.take_turn()
        await asyncio.wait_for(asr.started.wait(), 5)

        assert await session.skip_turn() is True

        assert session.running          # still open, waiting for a press
        assert not session.busy         # but nothing is listening
        assert asr.calls == 1

        await session.stop()


@pytest.mark.asyncio
async def test_ending_a_conversation_keeps_its_numbers():
    """Reported: a whole morning where everything through a model felt slow,
    and by the time anybody asked, the only measurement of it had been thrown
    away by the stop button. Ending the conversation puts the robot down; it
    should not also erase what happened."""
    from reachy_claw.agent.session import TalkSession

    controller = _controller("你好啊")
    async with controller:
        session = TalkSession(controller)
        await session.start(FakeBrain(), listen_seconds=1.0, cover_wait=False)
        await session.take_turn()
        while session.busy:
            await asyncio.sleep(0.01)

        live = session.state()
        assert live["stats"]["turns"] == 1
        assert not live["finished"]

        await session.stop()

        after = session.state()
        assert after["running"] is False
        assert after["finished"] is True
        assert after["stats"]["turns"] == 1, "the stop button erased the numbers"
        assert after["history"][0]["heard"] == "你好啊"
        # Not a live conversation about to hang up — that counter belongs to
        # the loop that is running, and none is.
        assert after["silent_windows"] == 0


@pytest.mark.asyncio
async def test_a_turn_says_where_its_time_went():
    """Reported: a morning where everything through a model was slow and
    nothing could say which part. The three costs were all already measured
    and then added into one number that could not be taken apart."""
    controller = _controller("你好啊")
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), max_turns=1,
                                cover_wait=False)
        await loop.prepare()
        await loop.run()

        timing = loop.history[0].timing
        assert timing is not None
        # The recogniser reports its own latency and the loop used to drop it.
        assert timing.asr_ms > 0, "the ASR figure was thrown away again"
        assert timing.brain_ms > 0
        assert timing.total_ms >= timing.asr_ms + timing.brain_ms
        assert timing.slowest() in {"asr", "brain", "tts"}


@pytest.mark.asyncio
async def test_the_filler_line_is_charged_to_itself_not_to_the_model():
    """"嗯……" is spoken while the brain thinks, and the answer waits for it to
    finish coming out of the speaker. Charged to the model, a model that is a
    little slow triggers a line whose playback makes it look slower still —
    and somebody reading the merged number goes and changes a model to escape
    the robot's own voice.

    Timed so the two overlap the way they really do: the brain takes 0.5s, the
    cover line starts at COVER_AFTER_S (0.4s) and runs 0.4s, so it finishes
    0.3s after the answer already existed. Only that 0.3s delayed anybody.
    """
    import asyncio as _asyncio

    from reachy_claw.agent.base import Reply

    class Dawdles:
        name = "dawdles"

        async def respond(self, heard, history, observations=None):
            await _asyncio.sleep(0.5)
            return Reply(text="好的")

        async def aclose(self):
            return None

    controller = _controller("你好啊")
    async with controller:
        async def slow_line(*_a, **_kw):
            await _asyncio.sleep(0.4)

        controller.speech.say_prepared = slow_line

        loop = ConversationLoop(controller, Dawdles(), max_turns=1,
                                cover_wait=True)
        await loop.prepare()
        await loop.run()

        timing = loop.history[0].timing
        # The model's own latency, and nothing else's.
        assert 0.45 <= timing.brain_ms / 1000 <= 0.75, (
            f"模型 {timing.brain_ms:.0f}ms — the cover line leaked into it"
        )
        # What the line actually cost: the part that ran past the answer.
        assert 0.15 <= timing.cover_ms / 1000 <= 0.45, (
            f"垫场 {timing.cover_ms:.0f}ms — not the overhang it really was"
        )


@pytest.mark.asyncio
async def test_what_was_heard_is_published_before_the_answer_exists():
    """The gap this fills is the one where somebody is standing there
    wondering whether the robot heard them at all."""
    import asyncio as _asyncio

    from reachy_claw.agent.base import Reply

    seen: list[dict | None] = []

    class Slow:
        name = "slow"

        async def respond(self, heard, history, observations=None):
            seen.append(loop.in_flight)        # mid-turn, before any answer
            await _asyncio.sleep(0.05)
            return Reply(text="好的")

        async def aclose(self):
            return None

    controller = _controller("帮我唱首歌")
    async with controller:
        loop = ConversationLoop(controller, Slow(), max_turns=1, cover_wait=False)
        await loop.prepare()
        assert loop.in_flight is None
        await loop.run()

        assert seen and seen[0] is not None, "the page had nothing to show"
        assert seen[0]["heard"] == "帮我唱首歌"
        assert seen[0]["asr_ms"] >= 0 and seen[0]["since"] > 0
        # And it is cleared afterwards, or the page would show a turn that is
        # over as one still in progress.
        assert loop.in_flight is None


@pytest.mark.asyncio
async def test_a_recorder_that_throws_does_not_cost_the_turn():
    controller = _controller("你好啊")
    async with controller:
        def explode(_turn):
            raise RuntimeError("磁盘满了")

        loop = ConversationLoop(controller, FakeBrain(), max_turns=1,
                                cover_wait=False, on_turn=explode)
        await loop.prepare()
        stats = await loop.run()

        assert stats.turns == 1
        assert loop.history[0].said, "the robot still answered"


@pytest.mark.asyncio
async def test_the_conversation_stats_name_the_slowest_segment():
    controller = _controller("你好啊", "再说一句")
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), max_turns=2,
                                cover_wait=False)
        await loop.prepare()
        stats = await loop.run()

        reported = stats.to_dict()
        assert reported["asr_ms_p50"] is not None
        assert reported["slowest"] in {"asr", "brain", "tts"}


def test_the_action_tools_tell_the_model_to_call_them():
    """Measured, and the size of it was the surprise.

    reachy_sing used to say "this takes a minute or two of the robot's
    attention — use it when someone asks for a song, not to fill a pause".
    Asked to sing fifteen times, it produced a tool call zero times: the model
    said "好啊我给你唱一首" and stopped, believing it had answered. Reworded as
    an instruction, the same model on the same prompt called it 18 times out
    of 20. reachy_dance went from 1 in 6 to 12 in 12.

    A caution on a tool nobody was over-using reads to a model as a veto, and
    the failure it produces — a robot that promises a song and then sits there
    — is the one a person in front of it notices most. This guards the wording
    rather than the rate, which is what a test can actually hold onto.
    """
    from reachy_claw.store.db import SettingsStore
    from reachy_claw.tools.registry import brain_surface

    specs = {
        spec["name"]: spec["description"]
        for spec in brain_surface(object(), store=SettingsStore(":memory:")).specs
    }
    for name in ("reachy_sing", "reachy_dance", "reachy_see"):
        assert "Call this" in specs[name], (
            f"{name} no longer tells the model to call it"
        )
    # And the specific failure each one produces is named, because "call this"
    # alone left reachy_sing announcing the song itself.
    assert "no song plays" in specs["reachy_sing"]
    assert "nothing moves" in specs["reachy_dance"]


def test_the_tool_contract_says_when_to_call_not_only_when_not_to():
    """Deleting "只在真的需要时才用；能直接答的就直接答" moved the measured rate
    from 0/15 to 1/15. Replacing it with what to do moved it to 11/15. Told
    only what to avoid, the model has nothing to act on."""
    from reachy_claw.agent.direct import TOOL_CONTRACT

    assert "就调工具" in TOOL_CONTRACT, "the positive instruction is gone"
    assert "能直接答的就直接答" not in TOOL_CONTRACT
    # The other half, which is what keeps it from becoming over-use: measured
    # across thirty ordinary chat turns, no tool was called at all.
    assert "闲聊" in TOOL_CONTRACT


def test_a_song_does_not_make_itself_the_slowest_segment():
    """The same trap in the loop's own stats: named from the median, because
    one 65-second song makes `tool` the largest total while its median stays
    zero, and a song is supposed to take a minute."""
    from reachy_claw.agent.base import Timing
    from reachy_claw.agent.loop import LoopStats

    stats = LoopStats()
    stats.timings = [
        Timing(asr_ms=2121, brain_ms=2101, tool_ms=65643, tts_ms=363),
        Timing(asr_ms=1671, brain_ms=987, tts_ms=578),
        Timing(asr_ms=1527, brain_ms=985, tts_ms=334),
    ]
    assert stats.slowest() == "asr"


@pytest.mark.asyncio
async def test_a_conversation_turn_takes_a_sentence_longer_than_the_window():
    """Reported on the robot: a long answer came back as its first few words.
    The turn's five-second window had become the longest a sentence could run
    — cut at exactly 5.00 s, and the rest was said into a robot that had
    already stopped listening."""
    from reachy_claw.core.config import Config

    config = Config()
    backend = FakeBackend()
    backend.speech_from, backend.speech_until = 0.3, 7.5     # a 7-second sentence
    asr = _Heard("一段很长的话")
    controller = ReachyController(config, backend, asr=asr)
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), listen_seconds=5.0,
                                cover_wait=False, max_turns=1)
        captured = {}
        original = controller.listen

        async def spy(*a, **kw):
            result = await original(*a, **kw)
            captured.update(result.data)
            return result

        controller.listen = spy
        await loop.turn()

    assert captured["recorded_s"] > 6.5, f"cut at {captured['recorded_s']}s"
    assert not captured["truncated"]


@pytest.mark.asyncio
async def test_a_one_off_listen_still_honours_the_window_it_was_given():
    """The MCP listen tool asks for "about five seconds" and gets that."""
    from reachy_claw.core.config import Config

    backend = FakeBackend()
    backend.speech_from, backend.speech_until = 0.3, 7.5
    controller = ReachyController(Config(), backend, asr=_Heard("一段很长的话"))
    async with controller:
        result = await controller.listen(3.0)
    assert result.data["recorded_s"] <= 3.2


@pytest.mark.asyncio
async def test_a_voice_that_was_not_recognised_is_asked_to_repeat_not_ignored():
    """Reported on the robot: answering 是 in the middle of a game showed
    "nobody spoke". The robot said nothing, and the turn counted towards
    ending the conversation."""
    from reachy_claw.agent.loop import UNCLEAR_LINE

    controller = _controller("", "", "")                # the recogniser returns nothing
    said = []
    async with controller:
        original = controller.speech.say_prepared

        async def capture(text):
            said.append(text)
            return await original(text)

        controller.speech.say_prepared = capture
        loop = ConversationLoop(controller, FakeBrain(), listen_seconds=5.0, cover_wait=False)
        await loop.prepare()

        assert await loop.turn()
        assert said == [UNCLEAR_LINE]
        assert loop.stats.heard_nothing == 0 and loop.stats.unclear == 1

        # Twice in a row is the room, not a person: it does not keep asking.
        assert await loop.turn()
        assert said == [UNCLEAR_LINE]
        assert loop.stats.heard_nothing == 1
        assert await loop.turn()
        assert said == [UNCLEAR_LINE], "asked again before anything was understood"


@pytest.mark.asyncio
async def test_a_loud_room_that_is_never_understood_still_ends_the_conversation():
    """Found as a hang: asking to repeat reset the silence count, so a room
    whose noise read as a voice alternated 没听清 with a silent window and the
    conversation never ended."""
    controller = _controller(*([""] * 8))
    async with controller:
        loop = ConversationLoop(controller, FakeBrain(), listen_seconds=5.0, cover_wait=False)
        await loop.prepare()
        stats = await asyncio.wait_for(loop.run(), 60)
    assert stats.unclear == 1 and stats.heard_nothing == 2


@pytest.mark.asyncio
async def test_a_quiet_room_is_still_nobody_speaking():
    from reachy_claw.agent.loop import UNCLEAR_LINE

    config = Config()
    backend = FakeBackend()
    backend.speech_from, backend.speech_until = 99.0, 100.0
    config.audio.vad_max_wait_s = 1.0
    controller = ReachyController(config, backend, asr=_Heard(""))
    said = []
    async with controller:
        original = controller.speech.say_prepared

        async def capture(text):
            said.append(text)
            return await original(text)

        controller.speech.say_prepared = capture
        loop = ConversationLoop(controller, FakeBrain(), listen_seconds=5.0, cover_wait=False)
        await loop.prepare()
        assert await loop.turn()
    assert UNCLEAR_LINE not in said and loop.stats.heard_nothing == 1


@pytest.mark.asyncio
async def test_temperature_is_the_endpoint_s_until_somebody_sets_one():
    """Nobody had ever set one, so every model answered at its own default —
    around 0.7 for the local ones. Measured on qwen3.8:27b with the shipped
    prompt, 2026-09-20: at that default the same sentences called their tool
    90/120 times and at 0.2 they called it 107/120, and the farewell judgement
    went from 81/90 to 90/90. Deciding whether to call a tool is close to a
    yes/no, and a borderline one flips between runs when the sampling is warm.

    Not sent at all unless asked for: the cloud endpoint scored 40/40 either
    way, and a value we send for no reason is a value somebody has to explain.
    """
    import json as _json

    import httpx

    from reachy_claw.agent.direct import DirectBrain

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(_json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"text": "好"}'}}]
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    await DirectBrain("k", client=client).respond("在吗", [])
    assert "temperature" not in seen, "sent one when nobody asked for one"

    seen.clear()
    await DirectBrain("k", temperature=0.2, client=client).respond("在吗", [])
    assert seen["temperature"] == 0.2

    # Zero is a value, not an absence — the bug this guards against is a
    # `if self._temperature:` that quietly drops the most deterministic setting
    # of all.
    seen.clear()
    await DirectBrain("k", temperature=0.0, client=client).respond("在吗", [])
    assert seen["temperature"] == 0.0


@pytest.mark.asyncio
async def test_the_eye_is_asked_the_question_the_person_actually_asked():
    """Reported: the console's 看一眼 button is accurate and the same question
    inside a conversation is not. Same model, same camera — the difference was
    that the eye never heard the question. It was always given the standing
    instruction "say the most interesting thing you see", which is right for a
    button nobody asked anything and wrong for somebody holding an apple up in
    a room that also contains a broken laptop."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.store.db import SettingsStore
    from reachy_claw.tools.registry import brain_surface

    seen: list[str] = []

    class _Vision:
        name = "test-eyes"

        async def describe(self, _jpeg, prompt):
            from reachy_claw.model.base import Description

            seen.append(prompt)
            return Description(text="一个苹果", model="test-eyes", latency_ms=1.0)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as folder:
        store = SettingsStore(Path(folder) / "t.db")
        controller = ReachyController(Config(), FakeBackend(speed=0.0))
        await controller.start()
        try:
            surface = brain_surface(controller, vision=lambda: _Vision(),
                                    store=store)
            await surface.run("reachy_see", {"question": "我手里拿的是什么"})
            assert "我手里拿的是什么" in seen[-1], (
                f"the eye was not told what to look for: {seen[-1]!r}")
            assert "最有意思" not in seen[-1], (
                "a question was asked and the open-ended instruction was still sent")

            # A model that renamed the argument has still said what it wants.
            await surface.run("reachy_see", {"about": "桌上有几个杯子"})
            assert "桌上有几个杯子" in seen[-1]

            # And with no question at all — the console's button, or an open
            # "what do you see" — nothing changes.
            await surface.run("reachy_see", {})
            assert seen[-1] == Config().model.describe_prompt
        finally:
            await controller.stop()
            store.close()


@pytest.mark.asyncio
async def test_the_loop_fills_in_the_question_the_brain_left_out():
    """Measured on this machine: the local brain calls reachy_see with no
    arguments at all — nine calls across five rounds, 「你能看见我手里拿的是
    什么吗」 included, which is the case the parameter exists for. The loop is
    holding that sentence already, so it fills it in rather than depending on
    a model to repeat it. A brain that does say what it wants to know keeps
    what it said."""
    from reachy_claw.agent.base import Reply, ToolCall, ToolSurface
    from reachy_claw.agent.loop import _asked_about

    ran: list[dict] = []

    async def run(_name, arguments):
        ran.append(arguments)
        return "一个苹果"

    class _Brain:
        name = "b"

        def __init__(self, call):
            self.call, self.calls = call, 0

        async def respond(self, heard, history, observations=()):
            self.calls += 1
            return (Reply(tool=self.call) if not observations
                    else Reply(text="看到了"))

    async def turn(call):
        brain = _Brain(call)
        controller = _controller("你能看见我手里拿的是什么吗")
        loop = ConversationLoop(
            controller, brain, cover_wait=False, max_turns=1,
            tools=ToolSurface(specs=[{"name": "reachy_see", "description": "看",
                                      "parameters": {}}], run=run),
        )
        async with controller:
            await loop.run()

    await turn(ToolCall("reachy_see"))
    assert ran[-1] == {"question": "你能看见我手里拿的是什么吗"}

    assert _asked_about(ToolCall("reachy_see", {"question": "我手里拿的是什么"}),
                        "你能看见我手里拿的是什么吗").arguments == {"question": "我手里拿的是什么"}, (
        "the brain said what it wanted to know and the loop overwrote it")

    # Every other tool is left exactly as the brain asked for it.
    assert _asked_about(ToolCall("reachy_sing", {"mood": "happy"}),
                        "你能看见我手里拿的是什么吗").arguments == {"mood": "happy"}
