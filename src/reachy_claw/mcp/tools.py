"""MCP as one door onto the registry, rather than the room itself.

Every verb lives in ``tools.registry`` and knows nothing about MCP. This
module's whole job is to hand them to an MCPServer with the shape it expects,
which is why it is short: the moment it grew opinions about what the robot can
do, the console and the conversation loop would have had to duplicate them.
"""

from __future__ import annotations

import logging
from typing import Any

from ..core.controller import ReachyController
from ..tools.registry import Tool, build_registry

logger = logging.getLogger("reachy_claw.mcp.tools")


def register(server: Any, controller: ReachyController, *, store: Any = None) -> list[Tool]:
    """Attach every registry tool to an MCPServer. Returns what was attached."""
    tools = build_registry(controller, store=store)
    for tool in tools:
        _attach(server, tool)
    logger.info("registered %d tools", len(tools))
    return tools


def _attach(server: Any, tool: Tool) -> None:
    """One tool, with the signature MCP wants.

    The decorator reads the wrapper's annotations to build the schema, so each
    arity gets its own wrapper rather than a single ``**kwargs`` one — which
    would present every tool as taking nothing.
    """
    kwargs: dict[str, Any] = {"name": tool.name, "description": tool.description}
    if tool.returns_blocks:
        # Mixed content blocks, not a structured value: validating an Image
        # against a generated output schema would fail.
        kwargs["structured_output"] = False
    decorate = server.tool(**kwargs)
    decorate(_wrapper(tool))


def _wrapper(tool: Tool):
    """One tool as a function whose signature MCP can read.

    The annotations are assigned as objects afterwards rather than written in
    the signature. This module uses postponed evaluation, so an annotation
    written inline arrives as the *string* "enum_of('direction')", which the
    server then tries and fails to resolve. Setting the real Literal on
    __annotations__ sidesteps the question.
    """
    from typing import Literal

    handler = tool.handler
    params = tool.parameters

    def annotate(fn, **types):
        fn.__annotations__ = {**types, "return": Any}
        return fn

    def kind(name: str, fallback):
        values = params.get(name, {}).get("enum")
        return Literal[tuple(values)] if values else fallback   # type: ignore[misc]

    if not params:
        async def no_args():
            return await handler()
        return annotate(no_args)

    if set(params) == {"direction"}:
        async def one_direction(direction):
            return await handler(direction=direction)
        return annotate(one_direction, direction=kind("direction", str))

    if set(params) == {"emotion"}:
        async def one_emotion(emotion):
            return await handler(emotion=emotion)
        return annotate(one_emotion, emotion=kind("emotion", str))

    if set(params) == {"mood"}:
        async def one_mood(mood=""):
            return await handler(mood=mood)
        return annotate(one_mood, mood=kind("mood", str))

    if set(params) == {"seconds"}:
        async def one_number(seconds: float = 5.0):
            return await handler(seconds=seconds)
        return annotate(one_number, seconds=float)

    if set(params) == {"text", "emotion"}:
        async def text_and_emotion(text, emotion="neutral"):
            return await handler(text=text, emotion=emotion)
        return annotate(text_and_emotion, text=str,
                        emotion=kind("emotion", str))

    raise ValueError(f"no wrapper for {tool.name} with parameters {sorted(params)}")
