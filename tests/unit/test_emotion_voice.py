"""Emotion reaching the voice as well as the body."""

import json

import httpx
import pytest

from reachy_claw.audio.emotion import COLOURS, colour, emotions
from reachy_claw.audio.tts.doubao import DoubaoTTS


def test_the_voice_and_the_body_share_one_vocabulary():
    """The agent asks for one word; both channels have to know it. A second,
    parallel set of moods is how the head says one thing and the voice
    another."""
    from reachy_claw.motion.presets import AGENT_MOTIONS, PRESETS, Category

    expressions = {
        name for name in AGENT_MOTIONS
        if PRESETS[name].category is Category.EXPRESSION
    }
    assert expressions <= set(COLOURS), "every expression can colour the voice"


def test_an_unknown_feeling_speaks_plainly_rather_than_failing():
    """An emotion nobody implemented should make the robot speak flatly, not
    refuse to speak."""
    assert colour("抓狂").instruction == ""
    assert colour(None).instruction == ""
    assert colour("").pitch == 0


def test_neutral_leads_the_list_because_it_is_the_default():
    assert emotions()[0][0] == "neutral"


def test_the_pitch_shifts_stay_small():
    """Past a few semitones the voice stops sounding like the same person,
    which undoes the thing the singing plan is built on."""
    assert all(abs(c.pitch) <= 5 for c in COLOURS.values())


@pytest.mark.asyncio
async def test_the_instruction_and_pitch_reach_the_vendor():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content)["req_params"])
        return httpx.Response(200, text=json.dumps({"data": ""}))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    tts = DoubaoTTS("k", client=client)
    with pytest.raises(Exception):          # no audio in the stub reply
        async for _ in tts.stream("你好", "[#用低落的语气说]", -4):
            pass

    assert seen["context_texts"] == ["[#用低落的语气说]"]
    assert seen["post_process"] == {"pitch": -4}


@pytest.mark.asyncio
async def test_a_plain_utterance_sends_neither():
    """Adding empty direction to every request would be sending the vendor
    fields that mean nothing, and a plain sentence should stay plain."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content)["req_params"])
        return httpx.Response(200, text=json.dumps({"data": ""}))

    tts = DoubaoTTS("k", client=httpx.AsyncClient(
        transport=httpx.MockTransport(handler)))
    with pytest.raises(Exception):
        async for _ in tts.stream("你好"):
            pass

    assert "context_texts" not in seen
    assert "post_process" not in seen


@pytest.mark.asyncio
async def test_speaking_with_a_feeling_moves_too():
    """The body and the voice start together; the movement is not awaited,
    because the arbiter owns its timing and speech must not queue behind it."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    backend = FakeBackend(speed=0.0)
    controller = ReachyController(Config(), backend)
    async with controller:
        backend.reset_calls()
        result = await controller.speak("我有点难过", emotion="sad")

        assert result.ok is True
        assert result.data["emotion"] == "sad"
        assert backend.kinds().count("goto") > 0, "the head moved as well"


@pytest.mark.asyncio
async def test_an_unknown_feeling_still_speaks():
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        result = await controller.speak("随便说点什么", emotion="抓狂")
        assert result.ok is True
