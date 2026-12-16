"""What the loop needs from whatever is doing the thinking.

Deliberately small. The loop owns the robot — listening, acknowledging,
speaking, keeping the motors in one pair of hands — and asks a `Brain` only
the question it cannot answer itself: given what was heard, what should the
robot say and do?

That boundary is the point. A direct model call and a full agent are the same
shape from here, so which one is in use is a setting rather than a rewrite,
and the two can be measured against each other on the same loop. The
measurements matter more than the argument: every extra model round trip is
about a second of a robot standing silent in front of a person, and the
budget between "they stopped talking" and "it starts answering" is already
mostly spent on recognition and synthesis.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class Timing:
    """Where one turn's wait went.

    Reported: a whole morning where anything through a model was slow while
    direct motion stayed fast, and nothing could say which part was slow. The
    three costs were all being measured already — the recogniser returns its
    own latency, the synthesiser returns time-to-first-audio — and then added
    into a single number that could not be taken apart again.

    "Slow" is not actionable. "The model took 2.4s and the recogniser 0.3s"
    sends somebody to the right place.

    Every field is milliseconds, and they are consecutive rather than
    overlapping: together they are what the person waited through.
    """

    #: End of recording to transcript. The cloud recogniser's own figure.
    asr_ms: float = 0.0
    #: Transcript to decision. The model's own latency, summed over laps when
    #: it asked for a tool and was asked again.
    brain_ms: float = 0.0
    #: What the filler line cost *after* the model had already answered.
    #:
    #: Charged separately on purpose. "嗯……" is spoken while the brain
    #: thinks, and the answer waits for it to finish coming out of the
    #: speaker — so a model that is a little slow triggers a line whose
    #: playback then makes the model look slower than it is. Anybody tuning
    #: the model from a merged number would be chasing the robot's own voice.
    cover_ms: float = 0.0
    #: Robot actions the brain asked for mid-turn, plus the model call that
    #: follows each. A turn that looked at something is slow for a reason
    #: that is not the model.
    tool_ms: float = 0.0
    #: Decision to the first sound out of the speaker.
    tts_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.asr_ms + self.brain_ms + self.cover_ms + self.tool_ms + self.tts_ms

    def slowest(self) -> str:
        """The segment to go and look at. Empty when nothing was measured."""
        parts = {
            "asr": self.asr_ms, "brain": self.brain_ms,
            "cover": self.cover_ms, "tool": self.tool_ms, "tts": self.tts_ms,
        }
        name = max(parts, key=lambda k: parts[k])
        return name if parts[name] > 0 else ""

    def to_dict(self) -> dict[str, float | str]:
        return {
            "asr_ms": round(self.asr_ms), "brain_ms": round(self.brain_ms),
            "cover_ms": round(self.cover_ms), "tool_ms": round(self.tool_ms),
            "tts_ms": round(self.tts_ms), "total_ms": round(self.total_ms),
            "slowest": self.slowest(),
        }


@dataclass(slots=True)
class Turn:
    """One exchange, from the loop's point of view."""

    heard: str
    said: str = ""
    #: Expression and vocal colour, from the shared emotion vocabulary.
    emotion: str = "neutral"
    #: Named actions the robot performed for this turn, in order.
    actions: list[str] = field(default_factory=list)
    #: Where the wait went. None for a turn that was never timed.
    timing: Timing | None = None
    #: Wall clock, so a row saved for later can say which afternoon it was.
    at: float = 0.0
    #: The person talked over this reply and `said` is only the part they
    #: heard. See agent/barge_in.py.
    interrupted: bool = False


@dataclass(slots=True)
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)


@dataclass(slots=True)
class Reply:
    """What the brain decided.

    `text` may be empty when the robot should act without speaking — a nod is
    an answer to "you there?" — but a reply that neither speaks nor acts is a
    turn where nothing happened, which the loop reports rather than hides.
    """

    text: str = ""
    emotion: str = "neutral"
    #: Action names from agent.actions. Unknown ones are dropped with a log
    #: rather than raising: a model inventing a verb should cost the gesture,
    #: not the sentence.
    actions: list[str] = field(default_factory=list)
    #: Set when the brain wants the loop to stop after this turn.
    farewell: bool = False
    #: A tool the brain wants run before it answers. The brain never runs it:
    #: the loop does, and hands the result back on the next call. That is the
    #: same split MCP has — the model asks, the host acts — and it is what
    #: keeps "the loop owns the robot, the brain owns the answer" true once
    #: the brain can reach past the reply format.
    tool: ToolCall | None = None
    #: The sentence, still being written: an async iterator of text pieces,
    #: with `text` left empty. Set only by a brain answering in a stream, and
    #: consumed (or closed) by whoever speaks it. See agent/streaming.py.
    stream: object = None


@dataclass(slots=True)
class ToolSurface:
    """What the brain may ask for, and how the loop runs it.

    Two halves on purpose. `specs` is description only — names, what they are
    for, what they take — and is all the brain ever sees. `run` is the half
    that touches the robot, and only the loop holds it. Handing the brain a
    callable would have been fewer lines and would have quietly deleted the
    boundary this design is built on.
    """

    specs: list[dict] = field(default_factory=list)
    run: object = None          # Callable[[str, dict], Awaitable[str]]

    def __bool__(self) -> bool:
        return bool(self.specs) and self.run is not None


@runtime_checkable
class Brain(Protocol):
    name: str

    async def respond(
        self, heard: str, history: list[Turn], observations: list[str] = [],
    ) -> Reply:
        """Decide what to say and do. Must not touch the robot.

        `observations` are what the tools the brain asked for on this same
        turn returned. They belong to this turn only and are not history:
        what the robot saw once is not something to keep replaying at it.
        """
        ...

    async def aclose(self) -> None: ...


@runtime_checkable
class StreamingBrain(Protocol):
    """A brain that can hand over its answer before it has finished writing it.

    The same decision as `Brain.respond`, returned early: the Reply carries
    the emotion, gestures and farewell, and `stream` yields the sentence as it
    is written. A tool request comes back complete, with no stream. Optional:
    the loop uses it only when the brain offers it and streaming is on.
    """

    async def respond_stream(
        self, heard: str, history: list[Turn], observations: list[str] = [],
    ) -> Reply:
        ...
