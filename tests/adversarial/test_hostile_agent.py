"""What a real LLM does to a tool surface.

Models call tools with the wrong types, in the wrong order, several at once,
and repeatedly when confused. None of that may crash the Bridge, leave the
robot in a bad pose, or return something the model will misread as success.
"""

import asyncio
import json

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.mcp.server import create_server

from .conftest import connected_client


@pytest.fixture
def server():
    return create_server(Config(), fake=True)


def _payload(result):
    text = [b for b in result.content if type(b).__name__ == "TextContent"]
    return json.loads(text[0].text)


# -- malformed arguments ------------------------------------------------
@pytest.mark.parametrize(
    "args",
    [
        {"direction": "LEFT"},          # wrong case
        {"direction": "gauche"},        # wrong language
        {"direction": ""},              # empty
        {"direction": 42},              # wrong type
        {"direction": None},            # null
        {"direction": ["left"]},        # wrapped
        {},                             # missing required
        {"direction": "left", "speed": 3},   # extra argument
    ],
)
async def test_bad_look_arguments_never_crash_the_server(server, args):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_look", args)
        # Either the schema rejects it or the tool returns a failure envelope;
        # both are fine. Crashing the session is not.
        assert result is not None
        # The session must still work afterwards.
        follow_up = _payload(await client.call_tool("reachy_status", {}))
        assert follow_up["ok"] is True


@pytest.mark.parametrize(
    "text",
    ["", "   ", "\n\t", "\x00", "🤖" * 100, "a" * 501, "<script>alert(1)</script>"],
)
async def test_hostile_speak_text_is_handled(server, text):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_speak", {"text": text})
        payload = _payload(result)
        if not payload["ok"]:
            assert payload["error"]["remedy"], "every failure must say what to do next"
        follow_up = _payload(await client.call_tool("reachy_status", {}))
        assert follow_up["ok"] is True


@pytest.mark.parametrize("seconds", [0, -5, 0.001, 1e9, float("inf")])
async def test_absurd_listen_windows_are_rejected(server, seconds):
    async with connected_client(server) as client:
        try:
            result = await client.call_tool("reachy_listen", {"seconds": seconds})
        except Exception:
            return          # schema rejection is an acceptable outcome
        if getattr(result, "is_error", False):
            # Rejected by the schema before reaching the tool. Note this
            # returns a bare text error rather than the common envelope.
            return
        payload = _payload(result)
        assert payload["ok"] is False
        assert payload["error"]["remedy"]


# -- calling patterns ---------------------------------------------------
async def test_the_same_tool_called_ten_times_at_once(server):
    """A confused model fires the same call repeatedly. None may error."""
    async with connected_client(server) as client:
        results = await asyncio.gather(
            *[client.call_tool("reachy_nod", {}) for _ in range(10)]
        )
    payloads = [_payload(r) for r in results]
    assert all(p["ok"] for p in payloads), [p for p in payloads if not p["ok"]]


async def test_every_motion_tool_fired_simultaneously(server):
    """Contention across different motions must not deadlock or error."""
    async with connected_client(server) as client:
        results = await asyncio.wait_for(
            asyncio.gather(
                client.call_tool("reachy_nod", {}),
                client.call_tool("reachy_shake_head", {}),
                client.call_tool("reachy_look", {"direction": "left"}),
                client.call_tool("reachy_look", {"direction": "right"}),
                client.call_tool("reachy_reset_pose", {}),
            ),
            timeout=30,
        )
    assert all(_payload(r)["ok"] for r in results)


async def test_speaking_and_listening_at_once(server):
    """The robot cannot usefully do both; it must degrade cleanly."""
    async with connected_client(server) as client:
        speak, listen = await asyncio.gather(
            client.call_tool("reachy_speak", {"text": "你好"}),
            client.call_tool("reachy_listen", {"seconds": 1.0}),
        )
    for result in (speak, listen):
        payload = _payload(result)
        if not payload["ok"]:
            assert payload["error"]["remedy"]


async def test_camera_and_motion_together(server):
    async with connected_client(server) as client:
        see, nod = await asyncio.gather(
            client.call_tool("reachy_see", {}),
            client.call_tool("reachy_nod", {}),
        )
    assert _payload(see)["ok"] and _payload(nod)["ok"]


# -- envelope contract --------------------------------------------------
async def test_every_tool_returns_the_common_envelope(server):
    calls = [
        ("reachy_status", {}),
        ("reachy_nod", {}),
        ("reachy_shake_head", {}),
        ("reachy_look", {"direction": "center"}),
        ("reachy_reset_pose", {}),
        ("reachy_see", {}),
        ("reachy_speak", {"text": "测试"}),
        ("reachy_listen", {"seconds": 1.0}),
    ]
    async with connected_client(server) as client:
        for name, args in calls:
            payload = _payload(await client.call_tool(name, args))
            assert set(payload) >= {"ok", "request_id", "state"}, name
            assert payload["request_id"].startswith("REQ-"), name
            if not payload["ok"]:
                assert "code" in payload["error"], name
                assert payload["error"].get("remedy"), f"{name} failure has no remedy"


async def test_request_ids_are_unique_per_call(server):
    async with connected_client(server) as client:
        ids = [
            _payload(await client.call_tool("reachy_status", {}))["request_id"]
            for _ in range(5)
        ]
    assert len(set(ids)) == 5, "request_id must identify one call, not a session"


# -- lifecycle ----------------------------------------------------------
async def test_repeated_start_stop_cycles_do_not_leak_tasks():
    before = len(asyncio.all_tasks())
    for _ in range(3):
        controller = ReachyController(Config(), FakeBackend())
        async with controller:
            await controller.play_motion("nod")
            await controller.capture_image()
    await asyncio.sleep(0.1)
    after = len(asyncio.all_tasks())
    assert after <= before + 1, f"task leak: {before} -> {after}"


async def test_stopping_mid_motion_is_clean():
    controller = ReachyController(Config(), FakeBackend(speed=1.0))
    await controller.start()
    task = asyncio.ensure_future(controller.play_motion("nod"))
    await asyncio.sleep(0.05)
    await controller.stop()
    task.cancel()
    assert controller.camera.running is False
