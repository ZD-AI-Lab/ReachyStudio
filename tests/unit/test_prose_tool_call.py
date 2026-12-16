"""A tool call the model writes into its answer instead of calling.

Measured on the DGX Spark, 2026-09-18: handed the tools as functions,
qwen3.8:27b answered 「帮我唱首歌吧」 with "[调用工具 reachy_sing]:" and nothing
else. Square brackets are not braces, so the filter that has kept JSON out of
the speaker since the format was invented let this through: the robot read the
machinery aloud and never sang.
"""

from __future__ import annotations

import json

import httpx

from reachy_claw.agent.direct import DirectBrain
from reachy_claw.agent.streaming import (
    prose_call_pending,
    tool_in_prose,
    without_prose_call,
)

SPECS = [
    {"name": "reachy_see", "description": "look", "parameters": {}},
    {"name": "reachy_sing", "description": "sing", "parameters": {}},
]
NAMES = {spec["name"] for spec in SPECS}


def _sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': d}]}, ensure_ascii=False)}\n\n"
             for d in deltas]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def _brain(*pieces):
    """A brain whose endpoint streams `pieces` as content deltas."""
    body = _sse(*({"content": piece} for piece in pieces))

    def handler(_request):
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return DirectBrain("k", thinking="disabled", tools=SPECS, client=client)


async def _said(reply) -> str:
    if reply.stream is None:
        return ""
    return "".join([piece async for piece in reply.stream])


# -- the pieces, on their own -------------------------------------------
def test_an_announced_tool_is_recognised_by_name():
    assert tool_in_prose("[调用工具 reachy_sing]:", NAMES) == "reachy_sing"
    assert tool_in_prose("【工具：reachy_see】", NAMES) == "reachy_see"
    assert tool_in_prose("[tool: reachy_see]", NAMES) == "reachy_see"


def test_a_tool_nobody_has_is_not_invented():
    assert tool_in_prose("[调用工具 reachy_fly]", NAMES) is None


def test_ordinary_brackets_are_left_alone():
    """The persona is Chinese prose; 【】 is punctuation, not machinery."""
    text = "【重要】今天外面很热。"
    assert tool_in_prose(text, NAMES) is None
    assert without_prose_call(text) == text


def test_half_an_announcement_is_waited_for():
    assert prose_call_pending("好嘞。[调用工具 reachy")
    assert not prose_call_pending("好嘞。[调用工具 reachy_sing]")
    assert not prose_call_pending("今天很热。")


# -- through the brain ---------------------------------------------------
async def test_an_answer_that_is_only_an_announcement_runs_the_tool():
    brain = _brain('{"emotion": "happy", "actions": []}\n', "[调用工具 reachy_sing]:")

    reply = await brain.respond_stream("帮我唱首歌吧", [])

    assert reply.tool is not None and reply.tool.name == "reachy_sing"
    assert await _said(reply) == "", "the machinery is never spoken"


async def test_the_words_are_kept_and_the_tool_still_runs():
    brain = _brain('{"emotion": "happy", "actions": []}\n',
                   "好嘞，这就唱。", "\n[调用工具 reachy_sing]")

    reply = await brain.respond_stream("唱首歌", [])
    said = await _said(reply)

    assert "好嘞，这就唱。" in said
    assert "调用工具" not in said and "[" not in said
    assert reply.tool is not None and reply.tool.name == "reachy_sing"


async def test_an_announcement_split_across_deltas_is_not_spoken():
    """Streamed a character at a time, the brackets must not leak out."""
    brain = _brain('{"emotion": "happy", "actions": []}\n',
                   "好嘞。", "[调用", "工具 reachy", "_sing]")

    reply = await brain.respond_stream("唱首歌", [])
    said = await _said(reply)

    assert said.strip() == "好嘞。"
    assert reply.tool is not None and reply.tool.name == "reachy_sing"


async def test_an_unknown_announcement_is_dropped_rather_than_read_out():
    brain = _brain('{"emotion": "neutral", "actions": []}\n',
                   "好的。", "[调用工具 reachy_fly]")

    reply = await brain.respond_stream("飞一个", [])
    said = await _said(reply)

    assert reply.tool is None
    assert "reachy_fly" not in said and said.strip() == "好的。"


async def test_a_real_tool_call_still_wins():
    """Nothing here may disturb the path every cloud model takes."""
    body = (
        f"data: {json.dumps({'choices': [{'delta': {'content': '{\"emotion\": \"happy\", \"actions\": []}'}}]})}\n\n"
        f"data: {json.dumps({'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'type': 'function', 'function': {'name': 'reachy_see', 'arguments': '{}'}}]}}]})}\n\n"
        "data: [DONE]\n\n"
    ).encode()

    def handler(_request):
        return httpx.Response(200, content=body,
                              headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    brain = DirectBrain("k", thinking="disabled", tools=SPECS, client=client)

    reply = await brain.respond_stream("看看", [])

    assert reply.tool is not None and reply.tool.name == "reachy_see"


async def test_a_goodbye_with_no_words_is_a_decision_not_an_empty_reply():
    """Told 再见, qwen3:32b writes the first line and stops.

    Raising here threw the farewell away, and the loop paid a round trip to
    the fallback brain to be told the same thing.
    """
    brain = _brain('{"emotion": "neutral", "actions": [], "farewell": true}')

    reply = await brain.respond_stream("不聊了，再见", [])

    assert reply.farewell is True
    assert reply.tool is None
    assert await _said(reply) == ""
