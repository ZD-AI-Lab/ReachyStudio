"""Answers spoken while they are still being written."""

import asyncio
import json
import time

import httpx
import pytest

from reachy_claw.agent.base import Reply
from reachy_claw.agent.direct import STREAM_FORMAT_CONTRACT, DirectBrain, DirectBrainError
from reachy_claw.agent.streaming import HeadReader, Sentences, sentences_of
from reachy_claw.audio.sink import AudioSink
from reachy_claw.audio.speech import SpeechService, Utterance
from reachy_claw.audio.tts.fake import FakeTTS
from reachy_claw.backend.fake import FakeBackend


@pytest.mark.parametrize("actions,farewell", [([], False), (["nod"], False), ([], True)])
def test_compact_metadata_keeps_decisions_out_of_spoken_text(actions, farewell):
    from reachy_claw.agent.streaming import header_line

    header = header_line("happy", actions, farewell, compact=True)
    head = HeadReader()
    spoken = []
    # Network boundaries may split any key, quote or brace.
    for character in header + "\n你好。":
        spoken.append(head.feed(character) or "")
    spoken.append(head.finish() or "")
    assert "".join(spoken).strip() == "你好。"
    assert head.head.emotion == "happy"
    assert head.head.actions == actions
    assert head.head.farewell == farewell


async def test_local_history_replays_compact_metadata_without_losing_actions():
    from reachy_claw.agent.base import Turn
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_brain

    config = Config()
    config.agent.ollama_model = "local-test"
    local = _one_brain(config, "ollama")
    cloud = DirectBrain("test-key")
    history = [Turn(heard="你好", said="你好呀", emotion="happy"),
               Turn(heard="点头", said="好", emotion="neutral", actions=["nod"])]
    try:
        messages = local._messages("继续", history, streaming=True)
        first = json.loads(messages[2]["content"].split("\n")[0])
        second = json.loads(messages[4]["content"].split("\n")[0])
        assert first == {"emotion": "happy"}
        assert second == {"emotion": "neutral", "actions": ["nod"]}
        cloud_first = cloud._messages("继续", history, streaming=True)[2]["content"]
        assert json.loads(cloud_first.split("\n")[0])["farewell"] is False
        assert "有动作才写 actions" not in cloud._messages("继续", history, streaming=True)[0]["content"]
        assert "有动作才写 actions" not in local._messages("继续", history, streaming=False)[0]["content"]
    finally:
        await local.aclose()
        await cloud.aclose()


def _read(*pieces):
    head = HeadReader()
    out = [head.feed(piece) for piece in pieces]
    return head, out, head.finish()


# -- the first line -----------------------------------------------------------------------
def test_the_first_line_is_read_in_pieces_and_the_rest_is_speech():
    head, out, tail = _read('{"emo', 'tion": "happy", "actions": ["nod", "fly"], "farewell": false}\n今天',
                            "天气不错。")
    assert out == [None, "今天", "天气不错。"]
    assert head.head.emotion == "happy" and head.head.actions == ["nod"]
    assert not head.head.farewell and not head.prose


def test_prose_from_the_first_character_is_spoken_in_a_plain_voice():
    head, out, _ = _read("好的，", "我来", "看看。然后")
    # Not decided on "好的，": a model that then calls a tool must not have
    # its sentence spoken and its tool dropped.
    assert out[:2] == [None, None]
    assert out[2] == "好的，我来看看。然后"
    assert head.prose and head.head.emotion == "neutral"


def test_the_old_one_object_reply_still_gets_its_sentence_said():
    head, out, _ = _read('{"text": "你好呀。", "emotion": "greet", "actions": [], "farewell": true}')
    assert out == ["你好呀。\n"]
    assert head.head.emotion == "greet" and head.head.farewell


def test_an_object_written_after_the_sentence_is_never_read_aloud():
    _, out, _ = _read('{"emotion": "happy", "actions": []}\n', "说完了。\n",
                      '{"emotion": "ha', 'ppy", "note": "a } in a string"}', "还有。")
    assert "".join(o for o in out if o) == "说完了。\n还有。"


def test_a_fenced_header_is_unwrapped():
    head, out, _ = _read('```json\n{"emotion": "sad", "actions": []}\n', "唉。```")
    assert head.head.emotion == "sad"
    assert "".join(o for o in out if o) == "唉。"


def test_a_header_that_never_closes_is_salvaged_at_the_end():
    head, out, tail = _read('{"text": "半句话', )
    assert out == [None]
    assert tail == "半句话"


def test_a_short_prose_answer_is_decided_when_the_stream_ends():
    head, out, tail = _read("嗯")
    assert out == [None] and tail == "嗯" and head.prose


# -- sentences ----------------------------------------------------------------------------
def _split(text, **kw):
    splitter = Sentences(**kw)
    out = []
    for ch in text:
        out.extend(splitter.feed(ch))
    return out + splitter.flush()


def test_text_is_cut_at_sentence_ends_with_their_punctuation():
    assert _split("北京今天晴，最高二十六度。适合出门吧？！“对吧？”好") == [
        "北京今天晴，最高二十六度。", "适合出门吧？！", "“对吧？”", "好"]


def test_a_decimal_point_is_not_a_sentence_end():
    assert _split("大概3.5度. 冷") == ["大概3.5度.", "冷"]


def test_a_long_sentence_without_a_stop_is_cut_at_a_clause():
    text = "我" * 45 + "，然后" + "。"
    assert _split(text, long_after=40) == ["我" * 45 + "，", "然后。"]


def test_punctuation_on_its_own_is_not_sent_to_the_voice():
    assert _split("好。\n\n。。") == ["好。"]


async def test_the_text_underneath_is_closed_when_the_sentences_are():
    closed = False

    async def pieces():
        nonlocal closed
        try:
            yield "第一句。第二"
            await asyncio.sleep(10)
            yield "句。"
        finally:
            closed = True

    sentences = sentences_of(pieces())
    assert await sentences.__anext__() == "第一句。"
    await sentences.aclose()
    assert closed, "an interrupted answer kept the model writing"


# -- the brain ----------------------------------------------------------------------------
def _sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': d}]}, ensure_ascii=False)}\n\n"
             for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


class Endpoint:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        status, body = self.responses.pop(0)
        if isinstance(body, bytes):
            return httpx.Response(status, content=body,
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(status, json=body)

    def brain(self, **kw):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        specs = [{"name": "reachy_see", "description": "look", "parameters": {}}]
        return DirectBrain("k", thinking="disabled", tools=specs, client=client, **kw)


async def _text(reply):
    return "".join([piece async for piece in reply.stream])


async def test_a_streamed_answer_comes_back_as_a_first_line_and_its_sentence():
    from reachy_claw.agent.base import Turn

    endpoint = Endpoint((200, _sse({"role": "assistant", "content": ""},
                                   {"content": '{"emotion": "happy", "actions": ["nod"]}\n'},
                                   {"content": "你好，"}, {"content": "我是小智。"})))
    brain = endpoint.brain()
    history = [Turn(heard="在吗", said="在呢。", emotion="greet", actions=["nod"])]
    reply = await brain.respond_stream("你是谁", history)

    assert reply.emotion == "happy" and reply.actions == ["nod"] and reply.tool is None
    assert await _text(reply) == "你好，我是小智。"
    sent = endpoint.requests[0]
    assert sent["stream"] is True
    assert STREAM_FORMAT_CONTRACT.splitlines()[5] in sent["messages"][0]["content"]
    # History is replayed in the shape being asked for, not as the old object.
    assert sent["messages"][2]["content"].endswith("\n在呢。")
    assert json.loads(sent["messages"][2]["content"].splitlines()[0])["emotion"] == "greet"


async def test_a_tool_call_arriving_in_pieces_comes_back_whole():
    endpoint = Endpoint((200, _sse(
        {"tool_calls": [{"index": 0, "id": "call_9", "type": "function",
                         "function": {"name": "reachy_see", "arguments": ""}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '{"what'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '": "手"}'}}]},
    )))
    brain = endpoint.brain()
    reply = await brain.respond_stream("我手里拿的什么", [])
    assert reply.tool.name == "reachy_see" and reply.tool.arguments == {"what": "手"}
    assert reply.stream is None
    assert brain._turn_calls[0]["id"] == "call_9"


@pytest.mark.parametrize("compact", [False, True])
async def test_a_tool_call_after_the_first_line_is_still_a_tool_call(compact):
    """What DeepSeek does: the first line, then the call."""
    endpoint = Endpoint((200, _sse(
        {"content": '{"emotion":"curious"}' if compact else
                    '{"emotion": "curious", "actions": ["look_down"]}'},
        {"content": "\n"},
        {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                         "function": {"name": "reachy_see", "arguments": "{}"}}]},
    )))
    reply = await endpoint.brain(compact_metadata=compact).respond_stream("你看看我手里拿的是什么", [])
    assert reply.tool is not None and reply.tool.name == "reachy_see"


async def test_a_first_line_with_only_a_gesture_is_an_answer():
    endpoint = Endpoint((200, _sse({"content": '{"emotion": "happy", "actions": ["nod"]}\n'})))
    reply = await endpoint.brain().respond_stream("你在吗", [])
    assert reply.actions == ["nod"] and reply.stream is None and reply.text == ""


async def test_an_endpoint_that_ignores_stream_still_answers():
    endpoint = Endpoint((200, {"choices": [{"message": {"content": json.dumps(
        {"text": "好的。", "emotion": "happy", "actions": []}, ensure_ascii=False)}}]}))
    reply = await endpoint.brain().respond_stream("你好", [])
    assert reply.emotion == "happy"
    assert (await _text(reply)).strip() == "好的。"


async def test_an_endpoint_that_refuses_tools_is_asked_the_whole_way():
    endpoint = Endpoint(
        (400, {"error": {"code": "bad", "message": "model does not support tools"}}),
        (200, {"choices": [{"message": {"content": json.dumps(
            {"text": "好。", "emotion": "neutral", "actions": []}, ensure_ascii=False)}}]}),
    )
    brain = endpoint.brain()
    reply = await brain.respond_stream("你好", [])
    assert reply.text == "好。" and reply.stream is None
    assert "stream" not in endpoint.requests[1] and "tools" not in endpoint.requests[1]


async def test_an_empty_stream_is_a_failure_that_can_fall_back():
    endpoint = Endpoint((200, _sse({"content": ""})))
    with pytest.raises(DirectBrainError):
        await endpoint.brain().respond_stream("你好", [])


async def test_a_failing_primary_falls_back_before_the_first_line():
    from reachy_claw.agent.fallback import FallbackBrain

    class Broken:
        name = "broken"

        async def respond_stream(self, heard, history, observations=()):
            raise RuntimeError("down")

    class Whole:
        name = "whole"

        async def respond(self, heard, history, observations=()):
            return Reply(text="我在。")

    brain = FallbackBrain(Broken(), Whole())
    assert (await brain.respond_stream("在吗", [])).text == "我在。"
    assert brain.fell_back == 1


# -- the voice ----------------------------------------------------------------------------
class _Recording(FakeTTS):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.started_at: list[float] = []

    async def stream(self, text, instruction="", pitch=0):
        self.started_at.append(time.perf_counter())
        async for chunk in super().stream(text, instruction, pitch):
            yield chunk


async def _spoken(sentences, tts, **kw):
    backend = FakeBackend()
    await backend.connect()
    speech = SpeechService(AudioSink(backend, warmup_s=0.0), tts, None)
    await speech.prepare()

    async def arriving():
        for sentence in sentences:
            yield sentence

    progress = Utterance()
    finished_at = {}
    original = progress.finished

    def finished(index):
        finished_at[index] = time.perf_counter()
        original(index)

    progress.finished = finished
    result = await speech.say_sentences(arriving(), progress=progress, **kw)
    return result, progress, finished_at, backend


async def test_the_next_sentence_is_synthesised_while_this_one_plays():
    tts = _Recording(seconds_per_char=0.05, first_chunk_delay_s=0.1)
    result, progress, finished_at, _ = await _spoken(["第一句话在这里。", "第二句。", "第三句。"], tts)

    assert tts.calls == ["第一句话在这里。", "第二句。", "第三句。"]
    assert progress.text == "第一句话在这里。第二句。第三句。"
    assert tts.started_at[1] < finished_at[0], "waited for the first to finish before starting the next"
    # Only one ahead: the third waits until the first has played.
    assert tts.started_at[2] >= finished_at[0]
    assert result.stats.audio_seconds == pytest.approx(16 * 0.05, rel=0.1)


async def test_a_sentence_that_cannot_be_synthesised_is_skipped():
    class Picky(FakeTTS):
        async def stream(self, text, instruction="", pitch=0):
            if "坏" in text:
                raise RuntimeError("synthesis failed")
            async for chunk in super().stream(text, instruction, pitch):
                yield chunk

    result, progress, _, _ = await _spoken(["好的。", "坏的。", "也好。"],
                                           Picky(seconds_per_char=0.02, first_chunk_delay_s=0.0))
    assert result.stats.audio_seconds == pytest.approx(6 * 0.02, rel=0.2)
    assert progress.seconds[1] == 0.0 and progress.seconds[2] > 0


def test_what_was_heard_is_whole_sentences_then_part_of_the_current_one():
    progress = Utterance()
    base = 1000.0
    progress._origin, progress._audio_s = base, 3.0
    for sentence, seconds in (("好呀。", 0.6), ("我给你讲讲我的一天。", 2.0), ("完。", 0.4)):
        i = progress.written(sentence)
        progress.seconds[i], progress.complete[i] = seconds, True

    assert progress.heard(base + 0.3) == "好……"
    assert progress.heard(base + 0.7).startswith("好呀。我")
    assert progress.heard(base + 1.6) == "好呀。我给你讲讲……"
    assert progress.heard(base + 5.0) == "好呀。我给你讲讲我的一天。完。"


async def test_a_pause_before_the_audio_is_played_out_rather_than_cut_short():
    """The robot does not wait out a gap in its timeline. Timed from the start
    of the call, a slow first chunk made playback return while the robot still
    had the whole sentence to say, and the microphone reopened over it."""
    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.1, warmup_s=0.0)
    await sink.prepare()

    async def late():
        await asyncio.sleep(0.5)
        yield b"\x00\x00" * 8000                   # 0.5 s

    began = time.perf_counter()
    await sink.play(late(), source_rate=16000)
    assert time.perf_counter() - began >= 0.95


# -- the loop -----------------------------------------------------------------------------
class _Streamer:
    name = "streamer"

    def __init__(self, sentences, *, delay=0.05, fail=False, hang=False):
        self.sentences, self.delay, self.fail, self.hang = sentences, delay, fail, hang
        self.closed = False
        self.whole = 0

    async def respond(self, heard, history, observations=()):
        self.whole += 1
        return Reply(text="".join(self.sentences), emotion="happy")

    async def respond_stream(self, heard, history, observations=()):
        async def pieces():
            try:
                for sentence in self.sentences:
                    await asyncio.sleep(self.delay)
                    yield sentence
                if self.fail:
                    raise RuntimeError("the answer broke off")
                if self.hang:
                    await asyncio.sleep(60)           # still writing
            finally:
                self.closed = True

        return Reply(emotion="happy", stream=pieces())

    async def aclose(self):
        return None


def _loop(brain, *, barge_in=None, streaming=True):
    from reachy_claw.agent.loop import ConversationLoop
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    from .test_barge_in import _Scripted

    config = Config()
    backend = FakeBackend()
    controller = ReachyController(config, backend, asr=_Scripted("讲讲你的一天"))
    loop = ConversationLoop(controller, brain, listen_seconds=8.0, cover_wait=False,
                            barge_in=barge_in, max_turns=1, streaming=streaming)
    return controller, backend, loop


async def test_a_streamed_answer_is_said_sentence_by_sentence_and_remembered_whole():
    brain = _Streamer(["好呀。", "我早上看看窗外，", "然后等人来聊天。"])
    controller, backend, loop = _loop(brain)
    async with controller:
        await loop.prepare()
        assert await loop.turn()

    turn = loop.history[0]
    assert turn.said == "好呀。我早上看看窗外，然后等人来聊天。" and not turn.interrupted
    assert brain.whole == 0 and brain.closed
    assert turn.timing.brain_ms > 0 and turn.timing.tts_ms > 0
    assert loop.stats.answer_ms, "the wait the person felt was not recorded"


async def test_with_streaming_off_the_whole_answer_is_asked_for():
    brain = _Streamer(["好呀。"])
    controller, backend, loop = _loop(brain, streaming=False)
    async with controller:
        await loop.prepare()
        assert await loop.turn()
    assert brain.whole == 1 and loop.history[0].said == "好呀。"


async def test_talking_over_a_streamed_answer_remembers_what_was_heard_and_stops_the_model():
    from reachy_claw.agent.barge_in import BargeInSettings
    from .test_asr_stream import WordsASR

    long_tail = "然后" + "我一直在等人来找我聊天" * 6 + "。"
    brain = _Streamer(["好呀。", "我给你讲讲我的一天。", long_tail], delay=0.01, hang=True)
    controller, backend, loop = _loop(brain, barge_in=BargeInSettings())
    loop._words = lambda: WordsASR("等一下")
    async with controller:
        await loop.prepare()
        assert await loop.turn()
        turn = loop.history[0]
        assert turn.interrupted and loop.stats.barge_ins == 1
        assert turn.said.startswith("好呀。"), turn.said
        assert long_tail not in turn.said
        assert brain.closed, "the model kept writing an answer nobody was listening to"
        await loop.drop_carry()


async def test_an_answer_that_breaks_off_before_a_sentence_says_it_did_not_work():
    brain = _Streamer([], fail=True)
    controller, backend, loop = _loop(brain)
    async with controller:
        await loop.prepare()
        assert await loop.turn()
    assert loop.stats.brain_failures == 1
    assert loop.history[0].said in ("我没太听清，你再说一遍？", "抱歉，刚才没听明白。")


async def test_a_line_before_a_tool_is_said_and_the_tool_still_runs():
    """DeepSeek, asked to sing: "好嘞，这就开唱。", then the call, 8 times in 8."""
    from reachy_claw.agent.base import ToolCall, ToolSurface

    class Announcer(_Streamer):
        def __init__(self):
            super().__init__(["好嘞，这就开唱。"], delay=0.01)
            self.asked = []

        async def respond_stream(self, heard, history, observations=()):
            self.asked.append(list(observations))
            if observations:
                return Reply(text="唱完啦。", emotion="happy")
            reply = await super().respond_stream(heard, history, observations)
            inner = reply.stream

            async def then_call():
                async for piece in inner:
                    yield piece
                reply.tool = ToolCall(name="reachy_sing")

            reply.stream = then_call()
            return reply

    ran = []

    async def run(name, arguments):
        ran.append(name)
        return "唱了一首"

    brain = Announcer()
    controller, backend, loop = _loop(brain)
    loop._tools = ToolSurface(specs=[{"name": "reachy_sing", "description": "sing"}], run=run)
    async with controller:
        await loop.prepare()
        assert await loop.turn()
    assert ran == ["reachy_sing"]
    assert brain.asked == [[], ["唱了一首"]]
    assert loop.history[-1].said == "好嘞，这就开唱。唱完啦。"
    assert len(loop.history) == 1


async def test_the_brain_reports_a_call_that_follows_its_words():
    endpoint = Endpoint((200, _sse(
        {"content": '{"emotion": "happy", "actions": []}\n好嘞，'},
        {"content": "这就开唱。"},
        {"tool_calls": [{"index": 0, "id": "call_s", "type": "function",
                         "function": {"name": "reachy_sing", "arguments": "{}"}}]},
    )), (200, _sse({"content": '{"emotion": "happy", "actions": []}\n唱完啦。'})))
    brain = endpoint.brain()
    reply = await brain.respond_stream("给我唱首歌", [])
    assert reply.tool is None, "reported before the words were finished"
    assert await _text(reply) == "好嘞，这就开唱。"
    assert reply.tool is not None and reply.tool.name == "reachy_sing"

    await _text(await brain.respond_stream("给我唱首歌", [], ["唱了一首"]))
    sent = endpoint.requests[1]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == "call_s"
    assert "好嘞，这就开唱。" in sent[-2]["content"], "the answer after the song would repeat the line"
    assert sent[-1] == {"role": "tool", "tool_call_id": "call_s", "content": "唱了一首"}
