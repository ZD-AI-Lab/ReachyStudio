"""The verbs a brain may ask for.

A short list on purpose. These are gestures that accompany an answer, not a
plan the robot carries out: the loop plays them while it speaks, so anything
that takes real time or could fail in an interesting way does not belong
here — that is what the MCP tools are for, and what an agent would drive.

Names are the expression and motion presets the robot already performs, so a
brain that asks for "nod" and the arbiter that plays it are using one word.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("reachy_claw.agent.actions")


def allowed() -> tuple[str, ...]:
    """Motions a brain may name, in the order they are offered to it."""
    from ..motion.presets import AGENT_MOTIONS

    return AGENT_MOTIONS


def clean(names: list[str] | None) -> list[str]:
    """Keep the ones the robot can actually perform.

    A model inventing a verb should cost the gesture, not the sentence — so
    unknown names are dropped with a log rather than failing the turn.
    """
    if not names:
        return []
    known = set(allowed())
    kept, dropped = [], []
    for name in names:
        name = str(name).strip().lower()
        (kept if name in known else dropped).append(name)
    if dropped:
        logger.info("dropping %d unknown actions", len(dropped))
    return kept[:3]          # a sentence with four gestures on it is a seizure
