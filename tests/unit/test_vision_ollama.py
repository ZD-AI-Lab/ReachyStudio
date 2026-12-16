"""The vision model served from this machine.

What is specific to it, and not to the cloud provider: there is no key to
check, the reasoning the model does arrives inside the answer, and the server
says "model not found" for a name that was never pulled.
"""

from __future__ import annotations

import json

import httpx
import pytest

from reachy_claw.core.config import Config
from reachy_claw.mcp.server import build_vision
from reachy_claw.model.ollama import OllamaVision, OllamaVisionError

JPEG = b"\xff\xd8\xff\xe0 not really a jpeg"


def _reply(content: str, **message):
    return {"model": "qwen3.8:27b", "choices": [{"message": {
        "role": "assistant", "content": content, **message}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 7}}


def _vision(handler, **kw):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OllamaVision(model="qwen3.8:27b", client=client, **kw)


async def test_it_describes_without_any_key():
    seen = {}

    def handler(request):
        seen["body"] = request.read()
        return httpx.Response(200, json=_reply("桌上那只橘猫在打盹。"))

    got = await _vision(handler).describe(JPEG, "看到了什么")

    assert got.text == "桌上那只橘猫在打盹。"
    assert got.model == "qwen3.8:27b"
    assert got.input_tokens == 20 and got.output_tokens == 7
    assert b"data:image/jpeg;base64," in seen["body"]


async def test_thinking_is_stripped_rather_than_read_aloud():
    """qwen3 reasons by default; left in, the robot recites the deliberation."""
    content = "<think>用户想知道画面里有什么。我看到一只猫。</think>\n一只橘猫在打盹。"

    got = await _vision(lambda _r: httpx.Response(200, json=_reply(content))
                        ).describe(JPEG, "看到了什么")

    assert got.text == "一只橘猫在打盹。"
    assert "think" not in got.text and "用户想知道" not in got.text
    assert got.thought is True, "that it thought is worth reporting"


async def test_thinking_off_is_what_makes_it_fast():
    """Measured on the GB10: 9.1s left alone against 1.4-2.9s with none."""
    seen = {}

    def handler(request):
        seen["payload"] = json.loads(request.read())
        return httpx.Response(200, json=_reply("一只猫。"))

    await _vision(handler, thinking="disabled").describe(JPEG, "看到了什么")

    assert seen["payload"]["reasoning_effort"] == "none"


async def test_leaving_it_to_the_model_sends_nothing():
    seen = {}

    def handler(request):
        seen["payload"] = json.loads(request.read())
        return httpx.Response(200, json=_reply("一只猫。"))

    await _vision(handler, thinking="auto").describe(JPEG, "看到了什么")

    assert "reasoning_effort" not in seen["payload"]


async def test_a_reasoning_field_counts_as_thinking_too():
    got = await _vision(
        lambda _r: httpx.Response(200, json=_reply("一只猫。", reasoning="嗯…"))
    ).describe(JPEG, "看到了什么")

    assert got.text == "一只猫。" and got.thought is True


async def test_an_answer_that_is_all_thinking_fails_loudly():
    """Empty text would reach the speaker as silence and look like a crash."""
    with pytest.raises(OllamaVisionError, match="空回答"):
        await _vision(
            lambda _r: httpx.Response(200, json=_reply("<think>想了很久</think>"))
        ).describe(JPEG, "看到了什么")


async def test_a_model_that_was_never_pulled_says_so():
    def handler(_request):
        return httpx.Response(404, json={"error": {"message": 'model "qwen9" not found'}})

    with pytest.raises(OllamaVisionError, match="ollama pull"):
        await _vision(handler).describe(JPEG, "看到了什么")


async def test_a_server_that_is_not_running_names_the_endpoint():
    def handler(_request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(OllamaVisionError, match="localhost:11434"):
        await _vision(handler).describe(JPEG, "看到了什么")


def test_an_empty_model_id_is_refused_before_the_first_press():
    with pytest.raises(OllamaVisionError, match="model.ollama_model"):
        OllamaVision(model="")


def test_the_console_setting_picks_this_provider():
    config = Config()
    config.model.provider = "ollama"
    config.model.ollama_model = "qwen3.8:27b"

    provider = build_vision(config)

    assert provider.name == "ollama:qwen3.8:27b"


def test_the_cloud_provider_is_untouched():
    config = Config()
    config.model.provider = "doubao"
    config.model.api_key = "ark-x"

    assert build_vision(config).name.startswith("doubao:")
