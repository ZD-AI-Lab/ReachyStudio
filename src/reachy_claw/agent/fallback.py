"""Fall back to a second model when the first cannot be reached.

The same shape as the recogniser's fallback, for the same reason: a robot with
someone standing in front of it should degrade rather than stop. A model that
answers badly has still answered; a model that cannot be reached has left the
robot silent, and that is the case worth spending a second on.

Only failures fall through. A reply that came back and was disappointing is
not retried elsewhere — that would spend the person's patience to arrive at a
second opinion nobody asked for.
"""

from __future__ import annotations

import logging

from .base import Brain, Reply, Turn

logger = logging.getLogger("reachy_claw.agent.fallback")


async def _ask(brain: Brain, heard: str, history: list[Turn], observations) -> Reply:
    stream = getattr(brain, "respond_stream", None)
    if stream is not None:
        return await stream(heard, history, observations)
    if observations:
        return await brain.respond(heard, history, observations)
    return await brain.respond(heard, history)


class FallbackBrain:
    def __init__(self, primary: Brain, backup: Brain) -> None:
        self._primary = primary
        self._backup = backup
        self.fell_back = 0

    @property
    def name(self) -> str:
        return f"{self._primary.name}→{self._backup.name}"

    async def respond(
        self, heard: str, history: list[Turn], observations: list[str] = (),
    ) -> Reply:
        try:
            return await self._primary.respond(heard, history, observations)
        except Exception as exc:
            self.fell_back += 1
            logger.warning(
                "%s failed (%s); trying %s",
                self._primary.name, exc, self._backup.name,
            )
        return await self._backup.respond(heard, history, observations)

    async def respond_stream(
        self, heard: str, history: list[Turn], observations: list[str] = (),
    ) -> Reply:
        """Streamed where each brain can stream, whole where it cannot.

        Falls through only up to the first line. After that the primary is
        talking, and a failure ends its sentence rather than starting a second
        opinion over the top of it — see DirectBrain.respond_stream.
        """
        try:
            return await _ask(self._primary, heard, history, observations)
        except Exception as exc:
            self.fell_back += 1
            logger.warning(
                "%s failed (%s); trying %s",
                self._primary.name, exc, self._backup.name,
            )
        return await _ask(self._backup, heard, history, observations)

    async def aclose(self) -> None:
        for brain in (self._primary, self._backup):
            try:
                await brain.aclose()
            except Exception as exc:      # pragma: no cover - closing anyway
                logger.debug("closing %s failed: %s", brain.name, exc)
