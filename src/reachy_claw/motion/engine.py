"""Semantic motion API.

The layer that turns a name like ``"nod"`` into motor commands.  Callers above
this point never see keyframes, degrees or joints — that separation is what
lets the agent stay at the level of intent.
"""

from __future__ import annotations

from ..core.errors import InvalidArgument
from .arbiter import MotionArbiter, Outcome
from .presets import AGENT_MOTIONS, PRESETS, MotionPreset


class MotionEngine:
    def __init__(self, arbiter: MotionArbiter, *, default_intensity: float = 0.6) -> None:
        self._arbiter = arbiter
        self._default_intensity = default_intensity

    @staticmethod
    def available(agent_only: bool = True) -> tuple[str, ...]:
        return AGENT_MOTIONS if agent_only else tuple(sorted(PRESETS))

    def _resolve(self, name: str, agent_only: bool) -> MotionPreset:
        allowed = self.available(agent_only)
        if name not in allowed:
            raise InvalidArgument(
                f"unknown motion {name!r}",
                remedy=f"Use one of: {', '.join(allowed)}",
            )
        return PRESETS[name]

    async def play(
        self,
        name: str,
        *,
        intensity: float | None = None,
        agent_only: bool = True,
        request_id: str | None = None,
    ) -> Outcome:
        preset = self._resolve(name, agent_only)
        value = self._default_intensity if intensity is None else float(intensity)
        if not 0.0 <= value <= 1.0:
            raise InvalidArgument(
                f"intensity must be between 0.0 and 1.0, got {value}"
            )
        return await self._arbiter.submit(preset, intensity=value, request_id=request_id)

    async def reset_pose(self, request_id: str | None = None) -> Outcome:
        """SAFETY priority: preempts everything and cannot be interrupted."""
        return await self._arbiter.submit(
            PRESETS["neutral"], intensity=1.0, request_id=request_id
        )
