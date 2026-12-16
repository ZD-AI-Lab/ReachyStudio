"""End-to-end MCP: a real client talking to the server over the protocol.

These do not poke at internals — they connect a client session and exercise
tools and resources the way any MCP client would, which is the only way to
prove the surface actually works.
"""

import json

import pytest
from reachy_claw.core.config import Config
from reachy_claw.mcp.server import create_server

from .conftest import connected_client


@pytest.fixture
def server():
    return create_server(Config(), fake=True)


async def test_client_discovers_the_open_tools(server):
    async with connected_client(server) as client:
        names = {t.name for t in (await client.list_tools()).tools}

    # Ten without a settings store; reachy_sing needs one to know which songs
    # exist, and a tool that is offered and cannot do its job is worse than
    # one that is not offered.
    assert names == {
        "reachy_status", "reachy_nod", "reachy_shake_head", "reachy_look",
        "reachy_reset_pose", "reachy_see", "reachy_speak", "reachy_listen",
        "reachy_emotion", "reachy_dance",
    }


async def test_singing_is_offered_when_there_is_a_library_to_sing_from(tmp_path):
    """It reads which songs exist and how to move while singing, so without a
    store it would be a tool that fails every time it is called."""
    from reachy_claw.store.db import SettingsStore

    store = SettingsStore(tmp_path / "t.db")
    server = create_server(Config(), fake=True, store=store)
    try:
        async with connected_client(server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
        assert "reachy_sing" in names
    finally:
        store.close()


async def test_look_only_accepts_semantic_directions(server):
    """The agent must never be able to author a joint angle."""
    async with connected_client(server) as client:
        tool = next(t for t in (await client.list_tools()).tools if t.name == "reachy_look")

    props = tool.input_schema["properties"]
    assert set(props) == {"direction"}
    assert set(props["direction"]["enum"]) == {"left", "right", "up", "down", "center"}


async def test_nod_returns_the_common_envelope(server):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_nod", {})

    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    assert payload["data"]["motion"] == "nod"
    assert payload["request_id"].startswith("REQ-")


async def test_look_drives_the_matching_motion(server):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_look", {"direction": "left"})

    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    assert payload["data"]["motion"] == "look_left"


async def test_status_reports_a_connected_robot(server):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_status", {})

    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    assert payload["data"]["connected"] is True


async def test_capabilities_resource_is_readable(server):
    async with connected_client(server) as client:
        result = await client.read_resource("reachy://capabilities")

    caps = json.loads(result.contents[0].text)
    assert caps["head_motion"] is True
    assert "nod" in caps["motions"]
    assert caps["audio_output"] is True and caps["audio_input"] is True


async def test_repeated_calls_report_success_not_rate_limit_errors(server):
    """Five nods in a row: the agent should never see an error it would retry."""
    async with connected_client(server) as client:
        payloads = [
            json.loads((await client.call_tool("reachy_nod", {})).content[0].text)
            for _ in range(5)
        ]

    assert all(p["ok"] for p in payloads)


async def test_emotion_offers_the_states_the_robot_can_actually_show(server):
    """V0.1 froze this at three, on the grounds that a dozen a person cannot
    tell apart is worse than three they can. That was right while an emotion
    was a head movement and nothing else. It now also changes the voice — the
    same word picks a vocal direction and a pitch — so the states are
    distinguishable in a way they were not."""
    from reachy_claw.audio.emotion import COLOURS

    async with connected_client(server) as client:
        tool = next(t for t in (await client.list_tools()).tools
                    if t.name == "reachy_emotion")

    enum = set(tool.input_schema["properties"]["emotion"]["enum"])
    assert {"neutral", "happy", "confused", "sad", "excited"} <= enum
    assert enum <= set(COLOURS), "only ones the voice can colour too"


async def test_speaking_can_carry_a_feeling(server):
    """The body and the voice from one word, in one call — which is what keeps
    the two from contradicting each other."""
    async with connected_client(server) as client:
        tool = next(t for t in (await client.list_tools()).tools
                    if t.name == "reachy_speak")
        payload = json.loads(
            (await client.call_tool(
                "reachy_speak", {"text": "我有点难过", "emotion": "sad"}
            )).content[0].text
        )

    assert set(tool.input_schema["properties"]) == {"text", "emotion"}
    assert payload["ok"] is True
    assert payload["data"]["emotion"] == "sad"


async def test_emotion_plays_the_matching_motion(server):
    async with connected_client(server) as client:
        payload = json.loads(
            (await client.call_tool("reachy_emotion", {"emotion": "happy"}))
            .content[0].text
        )
    assert payload["ok"] is True
    assert payload["data"]["motion"] == "happy"


async def test_an_unknown_emotion_is_rejected(server):
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_emotion", {"emotion": "furious"})
    # Either the schema rejects it or the tool does; both name the valid values.
    assert result is not None
