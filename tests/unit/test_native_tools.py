"""Tools handed to the model as API functions, and what happens when an
endpoint does not take them."""

import json

import httpx
import pytest

from reachy_claw.agent.direct import TOOL_CONTRACT, DirectBrain

SPECS = [
    {"name": "reachy_see", "description": "Look through the camera.", "parameters": {}},
    {"name": "reachy_sing", "description": "Sing a song.",
     "parameters": {"mood": {"type": "string", "enum": ["", "happy"]}}},
]


def _answer(text="好的", emotion="happy"):
    return {"choices": [{"message": {"content": json.dumps(
        {"text": text, "emotion": emotion, "actions": [], "farewell": False},
        ensure_ascii=False)}}]}


def _call(name, arguments, call_id="call_1"):
    return {"choices": [{"message": {"content": "", "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": name, "arguments": arguments}}]}}]}


class Endpoint:
    """Records every request and answers from a script."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        status, body = self.responses.pop(0)
        return httpx.Response(status, json=body)

    def brain(self, **kw):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))
        return DirectBrain("k", thinking="disabled", tools=SPECS, client=client, **kw)


async def test_tools_go_to_the_api_and_a_call_comes_back_as_a_tool_request():
    endpoint = Endpoint((200, _call("reachy_sing", '{"mood": "happy"}')))
    reply = await endpoint.brain().respond("唱首歌", [])

    sent = endpoint.requests[0]
    assert [t["function"]["name"] for t in sent["tools"]] == ["reachy_see", "reachy_sing"]
    assert sent["tools"][1]["function"]["parameters"]["properties"]["mood"]["enum"] == ["", "happy"]
    assert sent["tool_choice"] == "auto"
    # Described once, in the tools field — not a second time in the prompt.
    assert "工具名" not in sent["messages"][0]["content"]
    assert reply.tool.name == "reachy_sing" and reply.tool.arguments == {"mood": "happy"}


async def test_the_result_goes_back_as_the_answer_to_the_call_that_asked():
    endpoint = Endpoint((200, _call("reachy_see", "{}", call_id="abc")), (200, _answer("红色的杯子")))
    brain = endpoint.brain()

    await brain.respond("看看我拿的什么", [])
    reply = await brain.respond("看看我拿的什么", [], ["一个红色的保温杯"])

    messages = endpoint.requests[1]["messages"]
    assert messages[-2]["role"] == "assistant"
    assert messages[-2]["tool_calls"][0]["id"] == "abc"
    assert messages[-1] == {"role": "tool", "tool_call_id": "abc", "content": "一个红色的保温杯"}
    assert not any("[工具结果]" in str(m.get("content")) for m in messages)
    assert reply.text == "红色的杯子"


async def test_a_new_turn_does_not_carry_the_last_turns_calls():
    endpoint = Endpoint((200, _call("reachy_see", "{}")), (200, _answer()), (200, _answer()))
    brain = endpoint.brain()
    await brain.respond("看看", [])
    await brain.respond("看看", [], ["一个杯子"])
    await brain.respond("你好", [])
    assert not any(m["role"] == "tool" for m in endpoint.requests[2]["messages"])


async def test_a_prefetched_camera_result_starts_a_fresh_turn():
    from reachy_claw.agent.base import Turn

    endpoint = Endpoint((200, _call("reachy_see", "{}")), (200, _answer("一本书")))
    brain = endpoint.brain()
    await brain.respond("看看", [])
    await brain.respond("我拿的是什么", [Turn(heard="看看", said="好的")], ["一本书"])

    messages = endpoint.requests[1]["messages"]
    assert messages[-1] == {"role": "user", "content": "[工具结果] 一本书"}
    assert not any(message.get("tool_calls") for message in messages)


async def test_an_endpoint_that_refuses_tools_is_answered_the_old_way_from_then_on():
    """A local model without tool support. The turn is still answered, and the
    refusal is not paid again on every turn."""
    endpoint = Endpoint(
        (400, {"error": {"code": "400", "message": "model does not support tools"}}),
        (200, _answer("在的")),
        (200, _answer("在的")),
    )
    brain = endpoint.brain()

    reply = await brain.respond("在吗", [])
    assert reply.text == "在的"
    retried = endpoint.requests[1]
    assert "tools" not in retried
    assert TOOL_CONTRACT.strip().splitlines()[0] in retried["messages"][0]["content"]

    await brain.respond("在吗", [])
    assert "tools" not in endpoint.requests[2], "asked with tools again after a refusal"


@pytest.mark.parametrize("status, body", [
    (401, {"error": {"code": "401", "message": "invalid api key"}}),
    (503, {"error": {"code": "503", "message": "service unavailable"}}),
])
async def test_an_unrelated_failure_on_the_first_turn_does_not_switch_tools_off(status, body):
    """A wrong key or a bad minute says nothing about tool support, and
    treating it as a refusal would switch native tools off for good."""
    from reachy_claw.agent.direct import DirectBrainError

    # Twice: a first failure is also retried once without the thinking
    # switches, which is an older fallback with the same shape as this one.
    endpoint = Endpoint((status, body), (status, body), (200, _call("reachy_see", "{}")))
    brain = endpoint.brain()
    with pytest.raises(DirectBrainError):
        await brain.respond("看看", [])
    assert all("tools" in r for r in endpoint.requests), "tools dropped on an unrelated error"

    reply = await brain.respond("看看", [])
    assert "tools" in endpoint.requests[-1]
    assert reply.tool.name == "reachy_see"


async def test_results_that_do_not_match_any_call_are_framed_as_plain_results():
    """The backup brain answering a turn whose tool the primary asked for: it
    never made that call, so there is no id to answer."""
    endpoint = Endpoint((200, _answer("好的")))
    await endpoint.brain().respond("看看", [], ["一个杯子"])
    messages = endpoint.requests[0]["messages"]
    assert messages[-1] == {"role": "user", "content": "[工具结果] 一个杯子"}


async def test_unreadable_arguments_call_the_tool_with_none():
    endpoint = Endpoint((200, _call("reachy_sing", "{mood: happy")))
    reply = await endpoint.brain().respond("唱歌", [])
    assert reply.tool.name == "reachy_sing" and reply.tool.arguments == {}


async def test_without_tools_nothing_about_tools_is_sent():
    endpoint = Endpoint((200, _answer()))
    client = httpx.AsyncClient(transport=httpx.MockTransport(endpoint))
    await DirectBrain("k", thinking="disabled", client=client).respond("你好", [])
    assert "tools" not in endpoint.requests[0] and "tool_choice" not in endpoint.requests[0]
