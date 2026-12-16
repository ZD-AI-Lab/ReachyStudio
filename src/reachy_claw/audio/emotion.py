"""How a feeling reaches the voice.

The robot already expresses emotion with its head and antennas. Doing it in
the body alone is the uncanny half-measure: the movement says one thing while
the voice reads the sentence like a station announcement, and a person notices
the mismatch even when they cannot name it.

Doubao takes a plain-language instruction alongside the text — "say this in a
disappointed tone" — and applies it to the synthesis. So the mapping here is
from the expression names the robot already performs to the instruction that
makes the voice agree with them. One vocabulary, two channels.

Measured against the unidirectional endpoint we already use: instructions and
the pitch adjustment are both accepted there, not only on the bidirectional
one the vendor documents them under.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Colour:
    """What an emotion does to the voice."""

    instruction: str
    #: Semitones, within the vendor's [-12, 12]. Kept small: past a few
    #: semitones the voice stops sounding like the same person, which
    #: undoes the thing the whole singing plan is built on.
    pitch: int = 0
    label: str = ""


#: Keys are the expression presets in motion/presets.py. Sharing the
#: vocabulary is the point — the agent asks for one word and both the body
#: and the voice know it.
COLOURS: dict[str, Colour] = {
    "happy": Colour("[#用开心、轻快上扬的语气说]", 2, "开心"),
    "excited": Colour("[#用非常兴奋、语速偏快、充满惊喜的语气说]", 4, "兴奋"),
    "curious": Colour("[#用好奇、带着探究和一点疑问的语气说]", 1, "好奇"),
    "confused": Colour("[#用疑惑、迟疑、不太确定的语气说]", 0, "困惑"),
    "sad": Colour("[#用低落、失落的语气，慢一点说]", -4, "难过"),
    "surprised": Colour("[#用吃惊、短促而上扬的语气说]", 3, "惊讶"),
    "greet": Colour("[#用热情、友好地打招呼的语气说]", 2, "打招呼"),
    "sleepy": Colour("[#用困倦、慢吞吞、有点没精神的语气说]", -3, "犯困"),
    "neutral": Colour("", 0, "平静"),
}


def colour(emotion: str | None) -> Colour:
    """The voice colour for an emotion, or a plain one for anything unknown.

    Unknown never raises: an emotion nobody implemented should make the robot
    speak plainly, not refuse to speak.
    """
    if not emotion:
        return COLOURS["neutral"]
    return COLOURS.get(emotion.strip().lower(), COLOURS["neutral"])


def emotions() -> tuple[tuple[str, str], ...]:
    """(name, label) pairs, neutral first — it is the default, not a mood."""
    ordered = ["neutral"] + [k for k in COLOURS if k != "neutral"]
    return tuple((k, COLOURS[k].label) for k in ordered)
