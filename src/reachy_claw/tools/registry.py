"""The robot's verbs, defined once and served through more than one door.

These used to live inside the MCP layer, which made MCP the only way to reach
them. That was fine while an external agent was the only caller. It stopped
being fine the moment a conversation loop inside this process needed the same
verbs — and worse, because only one process may hold the robot, running the
MCP server and the console together was impossible. The tools were the thing
in the way.

So they live here, knowing nothing about MCP, the console, or a loop. Each is
a name, a description written for a model to read, a schema, and a coroutine
that returns the same envelope every other path returns.

Two constraints shape what is exposed, both inherited and both still right:

*The agent works in intent, not geometry.* `reachy_look` takes "left", never a
yaw angle. Anything that would let a model author joint values stays out.

*Nothing here knows which client is on the other end.* That is what keeps the
choice of agent a late decision rather than an architectural one.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any

from ..core.controller import ReachyController
from ..core.errors import ErrorCode, Result
from ..obs.trace import new_request_id

logger = logging.getLogger("reachy_claw.tools")

#: Legal values for reachy_look. Deliberately semantic, not numeric.
LOOK_MOTIONS: dict[str, str] = {
    "left": "look_left",
    "right": "look_right",
    "up": "look_up",
    "down": "look_down",
    "center": "look_center",
}


def emotions() -> tuple[str, ...]:
    """The feelings the robot can show, in both channels.

    V0.1 froze this at three, on the grounds that a dozen a person cannot tell
    apart is worse than three they can. That was the right call while an
    emotion was a head movement and nothing else. It now also changes the
    voice — the same word picks a vocal direction and a pitch — so the states
    are distinguishable in a way they were not, and the list is the
    expressions the robot actually performs.
    """
    from ..audio.emotion import COLOURS
    from ..motion.presets import AGENT_MOTIONS, PRESETS, Category

    performable = [
        name for name in AGENT_MOTIONS
        if PRESETS[name].category is Category.EXPRESSION
    ]
    # Only the ones both channels know: an emotion the voice cannot colour
    # would be a mismatch a person hears without being able to name it.
    return tuple(["neutral"] + [n for n in performable if n in COLOURS])


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    handler: Callable[..., Awaitable[Any]]
    #: JSON-schema-ish parameter descriptions, for whichever front end needs
    #: them. Empty means the tool takes no arguments.
    parameters: dict[str, Any] = field(default_factory=dict)
    #: True when the reply is content blocks rather than a JSON envelope.
    returns_blocks: bool = False
    #: Offered to the conversation loop's own brain, not only to an external
    #: agent over MCP.
    #:
    #: Most of these are not. The loop already performs gestures and speech
    #: itself, in the same breath as the sentence they belong to and at no
    #: extra round trip — offering `reachy_nod` alongside the `actions` field
    #: would be two ways to do one thing, and a model asked to choose between
    #: them will sometimes choose both. What earns a place here is a verb the
    #: reply format cannot express at all: looking at the room, checking
    #: whether the robot is well, dancing, singing.
    for_brain: bool = False

    async def __call__(self, **kwargs: Any) -> Any:
        return await self.handler(**kwargs)


def _invalid(controller: ReachyController, message: str, remedy: str) -> dict[str, Any]:
    return Result.failure(
        new_request_id(), str(controller.state.current),
        ErrorCode.INVALID_ARGUMENT, message, remedy=remedy,
    ).to_dict()


def build_registry(controller: ReachyController, *, store: Any = None) -> list[Tool]:
    """Every verb, bound to one controller.

    `store` is optional and only needed by the tools that read settings —
    which songs exist, how the robot should move while singing. Without it
    those tools are left out rather than half-working, because a tool that
    exists and cannot do its job is worse than one that is not offered.
    """

    async def status() -> dict[str, Any]:
        return (await controller.status()).to_dict()

    async def nod() -> dict[str, Any]:
        return (await controller.play_motion("nod")).to_dict()

    async def shake_head() -> dict[str, Any]:
        return (await controller.play_motion("shake_head")).to_dict()

    async def look(direction: str) -> dict[str, Any]:
        motion = LOOK_MOTIONS.get(direction)
        if motion is None:
            return _invalid(controller, f"unknown direction {direction!r}",
                            f"Use one of: {', '.join(LOOK_MOTIONS)}")
        return (await controller.play_motion(motion)).to_dict()

    async def see() -> list[Any]:
        from mcp.server.mcpserver.utilities.types import Image

        envelope, jpeg = await controller.capture_image()
        blocks: list[Any] = [json.dumps(envelope.to_dict(), ensure_ascii=False)]
        if jpeg is not None:
            blocks.append(Image(data=jpeg, format="jpeg"))
        return blocks

    async def speak(text: str, emotion: str = "neutral") -> dict[str, Any]:
        if emotion and emotion not in emotions():
            return _invalid(controller, f"unknown emotion {emotion!r}",
                            f"Use one of: {', '.join(emotions())}")
        return (await controller.speak(text, emotion)).to_dict()

    async def listen(seconds: float = 5.0) -> dict[str, Any]:
        return (await controller.listen(seconds)).to_dict()

    async def emotion(emotion: str) -> dict[str, Any]:
        if emotion not in emotions():
            return _invalid(controller, f"unknown emotion {emotion!r}",
                            f"Use one of: {', '.join(emotions())}")
        return (await controller.play_motion(emotion)).to_dict()

    async def reset_pose() -> dict[str, Any]:
        return (await controller.reset_pose()).to_dict()

    async def dance(seconds: float = 8.0) -> dict[str, Any]:
        return (await controller.dance(seconds)).to_dict()

    tools = [
        Tool("reachy_status", (
            "Check whether the Reachy Mini robot is online and usable. Returns "
            "the connection state, the robot's current system state, the link "
            "quality, and any last error. Call this first if a movement tool "
            "fails, and read link.round_trip_ms: a slow link loses audio and "
            "movement without reporting a failure."
        ), status, for_brain=True),
        Tool("reachy_nod", (
            "Make the robot nod its head. Use for agreement, acknowledgement, "
            "or a simple yes. Do not use decoratively — at most two deliberate "
            "movements per reply."
        ), nod),
        Tool("reachy_shake_head", (
            "Make the robot shake its head. Use for a clear no or disagreement."
        ), shake_head),
        Tool("reachy_look", (
            "Point the robot's head in a direction: left, right, up, down or "
            "center. Use when the user refers to something in that direction, "
            "or to look back at them with 'center'."
        ), look, {"direction": {"type": "string", "enum": list(LOOK_MOTIONS)}}),
        Tool("reachy_see", (
            "Look through the robot's camera and return what it can see right "
            "now as an image. Call this whenever the user asks what you can "
            "see, what they are holding, or what is around — never guess at "
            "the visual scene without calling this first, and never say you "
            "are looking without calling it. The reply includes "
            "age_ms, how old the frame is (under a second or two is the live "
            "scene), and too_dark. If too_dark is true the room is too dark to "
            "see — say so plainly rather than guessing at the contents."
        ), see, returns_blocks=True, for_brain=True),
        Tool("reachy_speak", (
            "Say something out loud through the robot's own speaker. Prefer "
            "this over a text reply when a person is in the room with the "
            "robot. Keep it short and conversational — one or two sentences. "
            "Never read out code, URLs, long lists or documents; summarise "
            "them instead. Limit 500 characters.\n"
            "The optional emotion colours the voice and moves the head at the "
            "same time, which is what keeps the two from contradicting each "
            "other. Use it when the feeling is part of the reply, not on every "
            "sentence."
        ), speak, {
            "text": {"type": "string"},
            "emotion": {"type": "string", "enum": list(emotions())},
        }),
        Tool("reachy_listen", (
            "Record from the robot's microphone for a few seconds and return "
            "what was said. Use when the user asks the robot to listen, or "
            "when you need a spoken reply. The robot shows a listening "
            "animation while recording. If transcript is empty, nobody spoke — "
            "say so rather than inventing what you might have heard."
        ), listen, {"seconds": {"type": "number"}}),
        Tool("reachy_emotion", (
            "Show a feeling with the robot's head and antennas. Use it when "
            "the feeling is part of the reply — pleased at good news, puzzled "
            "by something unclear — not as decoration on every turn. To speak "
            "and feel at once, pass the emotion to reachy_speak instead."
        ), emotion, {"emotion": {"type": "string", "enum": list(emotions())}}),
        Tool("reachy_reset_pose", (
            "Return the robot to its neutral resting pose. Use to tidy up after "
            "a sequence of movements, or to recover if the robot looks stuck."
        ), reset_pose),
        Tool("reachy_dance", (
            "Make the robot dance for a few seconds, with no music. Call this "
            "whenever someone asks it to dance or to show off a move — saying "
            "you will dance without calling this means nothing moves. For a "
            "song, use reachy_sing, which dances too."
        ), dance, {"seconds": {"type": "number"}}, for_brain=True),
    ]

    if store is not None:
        tools.append(_sing_tool(controller, store))
    return tools


def _sing_tool(controller: ReachyController, store: Any) -> Tool:
    """Singing needs the library and the settings, so it needs the store."""
    from ..store.music import SONG, MusicLibrary

    async def sing(mood: str = "") -> dict[str, Any]:
        import random

        from ..store.settings import resolve

        library = MusicLibrary(store)
        config = resolve(store).config
        wanted = mood.strip().lower()
        # Only what the current voice may sing: its own songs, and the ones
        # tagged with no voice. A song recorded in another voice would come
        # out of the same robot that just spoke, sounding like someone else.
        pool = library.choose(emotion=wanted, kind=SONG,
                              voice=config.voice.profile)
        if not pool:
            others = library.choose(emotion=wanted, kind=SONG)
            if others:
                return _invalid(
                    controller,
                    f"the songs in the library were sung by another voice, not "
                    f"{config.voice.profile!r}; say that you cannot sing that yet",
                    "Upload songs for this voice on the console's 歌曲 page, or "
                    "switch the voice profile back.",
                )
            return _invalid(
                controller,
                "there are no songs in the library"
                + (f" for {mood!r}" if mood else ""),
                "Upload one on the console's 歌曲 page, tagged with a mood.",
            )
        track = random.choice(pool)
        return (await controller.sing(
            Path(config.music.directory) / f"{track.id}.wav",
            seconds=track.seconds, title=track.title,
            style=config.motion.sing_style, speed=config.motion.sing_speed,
            intensity=config.motion.sing_intensity,
            choice=config.motion.sing_dance,
        )).to_dict()

    from ..store.music import emotions as moods

    # Written as an instruction rather than a caution, because the difference
    # is measurable and it is enormous. Asked to sing fifteen times, the old
    # wording — "this takes a minute or two of the robot's attention ... not to
    # fill a pause" — produced a tool call zero times: the model said "好啊我给
    # 你唱一首" and stopped, believing it had answered. reachy_see, in the same
    # prompt with the same model, says "never guess ... without calling this
    # first" and was called 6 times out of 6. reachy_dance sat in between with
    # neutral wording, at 1 in 6. The rate tracked the wording exactly.
    #
    # The cost warning was written to stop the tool being over-used. Nothing
    # was over-using it; what it actually did was veto it, and the failure it
    # produced — a robot that promises a song and then sits there — is the one
    # a person in front of it notices most.
    return Tool("reachy_sing", (
        "Sing a song out loud. The robot announces the song itself and then "
        "sings it, moving in time. Songs are uploaded ahead of time; an "
        "optional mood picks among them. Call this whenever someone asks for a "
        "song — saying you will sing without calling this means no song plays, "
        "which the person experiences as a broken promise. Do not announce the "
        "song yourself first; this tool does that."
    ), sing, {"mood": {"type": "string", "enum": ["", *moods()]}}, for_brain=True)


def brain_surface(controller: ReachyController, *, store: Any = None,
                  vision: Any = None):
    """The tools the conversation loop's own brain may ask for.

    Split in two deliberately — see ToolSurface. The descriptions go to the
    brain, the executor stays with the loop, and the brain is never handed a
    way to reach the robot.

    Results come back as text rather than as the envelope MCP sends, because
    the consumer is a sentence rather than a client: a model reading
    `{"ok": true, "data": {...}}` will sometimes say it out loud.
    """
    from ..agent.base import ToolSurface

    tools = {t.name: t for t in build_registry(controller, store=store) if t.for_brain}

    # reachy_see answers MCP with an image, which is right for an agent that
    # can look at one. The brain here cannot: it is a text model, and the
    # image block reached it as "reachy_see 没有返回可读的内容" — whereupon it
    # invented a plausible reason it could not see, blaming the lighting in a
    # room measured at 115/255. So on this path the picture goes to the vision
    # model first and the brain is handed the sentence it wrote, which is
    # exactly what the console's 看一眼 button has always done.
    if vision is not None and "reachy_see" in tools:
        async def describe(question: str = "", **extra: Any) -> dict[str, Any]:
            # A model that renamed the argument — about=, query= — has still
            # said what it wants to know, and losing that over the key would
            # cost the thing this parameter exists for.
            if not question:
                question = next(
                    (str(v) for v in extra.values() if isinstance(v, str)), "")
            provider = vision()
            prompt = ""
            if store is not None:
                from ..store.settings import resolve

                model = resolve(store).config.model
                # The eye is asked the person's question, not the standing
                # "say what is interesting" — the most interesting thing in
                # frame is rarely what somebody is holding up to be named.
                prompt = (model.answer_prompt.replace("{question}", question)
                          if question.strip() else model.describe_prompt)
            # speak=False: the brain answers in its own words, and the
            # robot saying the raw description first is it answering twice.
            return (await controller.look_and_describe(
                provider, prompt, speak=False)).to_dict()

        tools["reachy_see"] = replace(
            tools["reachy_see"], handler=describe, returns_blocks=False,
            description=(
                "Look through the robot's camera and get back a description of "
                "what is in front of it, in words. Call this whenever the user "
                "asks what you can see or what they are holding — never guess "
                "at the scene without calling this first. Do not say you are "
                "looking and then stop: 「我看看啊」 without this call is a "
                "robot that promised to look and did not."
            ),
            parameters={"question": {
                "type": "string",
                "description": (
                    "What the person wants to know about the scene, in their "
                    "own words — 「我手里拿的是什么」, 「桌上有几个杯子」. The "
                    "camera is looked at with this question in hand, so a "
                    "specific one is answered specifically. Leave it out only "
                    "for an open 'what do you see'."
                ),
            }},
        )

    async def run(name: str, arguments: dict[str, Any]) -> str:
        tool = tools.get(name)
        if tool is None:
            # Named rather than silent: a model that invented a verb should
            # learn what does exist, on this turn, rather than guess again.
            return f"没有 {name} 这个工具。可用的是：{'、'.join(sorted(tools))}"
        result = await tool(**(arguments or {}))
        return _as_words(name, result)

    specs = [
        {"name": t.name, "description": t.description, "parameters": t.parameters}
        for t in tools.values()
    ]
    return ToolSurface(specs=specs, run=run)


def _as_words(name: str, result: Any) -> str:
    """Whatever a tool returned, as something a model can read.

    reachy_see answers in content blocks with an image in them, which is the
    one case that is not JSON and the one case that matters most: the block
    the loop wants is the description the vision model already wrote.
    """
    if isinstance(result, list):
        text = " ".join(
            str(b.get("text", "")) for b in result
            if isinstance(b, dict) and b.get("type") == "text"
        ).strip()
        return text or f"{name} 没有返回可读的内容。"
    if isinstance(result, dict):
        if result.get("ok"):
            data = result.get("data") or {}
            return json.dumps(data, ensure_ascii=False) if data else f"{name} 完成了。"
        error = result.get("error") or {}
        return f"{name} 失败了：{error.get('message') or '未知原因'}"
    return str(result)
