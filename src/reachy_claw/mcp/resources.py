"""MCP resources.

``reachy://capabilities`` lets a client discover what this robot can do without
hardcoding it, and ``reachy://status`` gives a cheap read of live state that
does not consume a tool call.
"""

from __future__ import annotations

import json
from typing import Any

from ..core.config import VERIFIED_DAEMON_VERSION, VERIFIED_SDK_VERSION
from ..core.controller import ReachyController
from ..motion.presets import AGENT_MOTIONS, PRESETS, Category


def build_capabilities() -> dict[str, Any]:
    expressions = [
        name for name, p in PRESETS.items()
        if p.category is Category.EXPRESSION and name in AGENT_MOTIONS
    ]
    return {
        "sprint": 5,
        "head_motion": True,
        "antennas": True,
        "body_yaw": True,
        "vision": True,
        "audio_output": True,
        "audio_input": True,
        "motions": list(AGENT_MOTIONS),
        "expressions": expressions,
        "look_directions": ["left", "right", "up", "down", "center"],
        "states": ["idle", "listening", "thinking", "speaking", "error"],
        "verified_baseline": {
            "sdk": VERIFIED_SDK_VERSION,
            "daemon": VERIFIED_DAEMON_VERSION,
        },
    }


def register(server: Any, controller: ReachyController) -> None:
    @server.resource(
        "reachy://capabilities",
        name="Reachy capabilities",
        description="What this robot can currently do, and which tools are live.",
        mime_type="application/json",
    )
    async def capabilities() -> str:
        return json.dumps(build_capabilities(), indent=2)

    @server.resource(
        "reachy://status",
        name="Reachy status",
        description="Live connection and system state, without spending a tool call.",
        mime_type="application/json",
    )
    async def status() -> str:
        return json.dumps((await controller.status()).to_dict(), indent=2)
