"""Fall back to a second voice when the first cannot be reached.

Thinking, seeing, hearing and speaking all reach a cloud. Of the four, a mute
robot is the one an audience notices: one that cannot think can still nod, one
that cannot see can say so, and one that cannot speak is a prop.

Only reachability failures fall through, and only before the first byte of
audio. Once the speaker has started, a failure halfway through has already
been half heard, and restarting in a different voice mid-sentence is worse
than the sentence stopping.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from .base import TTSProvider

logger = logging.getLogger("reachy_claw.audio.tts.fallback")


class FallbackTTS:
    def __init__(self, primary: TTSProvider, backup: TTSProvider) -> None:
        self._primary = primary
        self._backup = backup
        self.fell_back = 0
        #: Whether the last attempt fell back, so a cloud that is simply gone
        #: is reported once rather than once per line. Prewarming alone says
        #: seven things at startup, and seven identical warnings is how a log
        #: stops being read at the moment it matters most.
        self._was_down = False

    @property
    def name(self) -> str:
        return f"{self._primary.name}→{self._backup.name}"

    @property
    def sample_rate(self) -> int:
        # Both must agree. The sink is told the rate once, before a word is
        # synthesised, so a backup that differs would play at the wrong speed
        # at exactly the moment things are already going badly. Every provider
        # here emits 16 kHz mono, so this is a guard rather than a conversion.
        if self._primary.sample_rate != self._backup.sample_rate:
            raise ValueError(
                f"{self._primary.name} emits {self._primary.sample_rate}Hz but "
                f"{self._backup.name} emits {self._backup.sample_rate}Hz"
            )
        return self._primary.sample_rate

    @property
    def channels(self) -> int:
        if self._primary.channels != self._backup.channels:
            raise ValueError(
                f"{self._primary.name} emits {self._primary.channels} channel(s) "
                f"but {self._backup.name} emits {self._backup.channels}"
            )
        return self._primary.channels

    @property
    def gain(self) -> float:
        # The primary's, because that is what speaks unless something has
        # gone wrong; the backup's own is close enough that one line in a
        # different voice is not worth tracking which is talking.
        return getattr(self._primary, "gain", 1.0)

    @property
    def lookahead(self) -> int:
        """How far ahead the primary wants its sentences synthesised.

        Forwarded for the same reason `speed` is, and found the same way: a
        local voice asked for three, the wrapper did not pass it on, and the
        robot kept the cloud voice's one — so a fifteen-sentence answer still
        took 78 seconds of wall clock to play 59 seconds of speech. Two
        attributes have now been lost here; anything a provider declares about
        itself has to be forwarded, not just the ones that look important.
        """
        return getattr(self._primary, "lookahead", 1)

    @property
    def min_first_chars(self) -> int:
        """How much the primary wants in its first request. See say_sentences."""
        return getattr(self._primary, "min_first_chars", 0)

    @property
    def startup_audio_s(self) -> float:
        return getattr(self._primary, "startup_audio_s", 0.0)

    @property
    def startup_wait_s(self) -> float:
        return getattr(self._primary, "startup_wait_s", 8.0)

    @property
    def speed(self) -> float:
        """The primary's speaking rate, and settable through to it.

        Without this the control on the status page reported "这个音色没有语速"
        for every voice on Linux — where a fallback is always wired, so the
        provider a person was adjusting was always behind this wrapper. It
        raises rather than silently accepting when the primary has no rate:
        a slider that reports success and changes nothing is worse than one
        that says it cannot.
        """
        rate = getattr(self._primary, "speed", None)
        if rate is None:
            raise AttributeError(f"{self._primary.name} has no speaking rate")
        return rate

    @speed.setter
    def speed(self, value: float) -> None:
        if getattr(self._primary, "speed", None) is None:
            raise AttributeError(f"{self._primary.name} has no speaking rate")
        self._primary.speed = value

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        first: bytes | None = None
        iterator = self._primary.stream(text, instruction, pitch)
        try:
            async for chunk in iterator:
                if chunk:
                    first = chunk
                    break
        except Exception as exc:
            async for chunk in self._instead(text, instruction, pitch,
                                             f"could not speak ({type(exc).__name__})"):
                yield chunk
            return

        if first is None:
            # Answered, and said nothing. The listener experiences that as
            # silence, which is the failure this exists to prevent.
            async for chunk in self._instead(text, instruction, pitch,
                                             "produced no audio"):
                yield chunk
            return

        if self._was_down:
            # Worth a line of its own: somebody reading the log wants to know
            # when the cloud came back as much as when it went.
            logger.warning(
                "%s is answering again after %d line(s) in %s",
                self._primary.name, self.fell_back, self._backup.name,
            )
            self._was_down = False

        yield first
        # Past the first chunk the robot is already talking. A failure now is
        # a sentence that stops, not one to start again in another voice.
        async for chunk in iterator:
            yield chunk

    async def _instead(
        self, text: str, instruction: str, pitch: int, why: str,
    ) -> AsyncIterator[bytes]:
        self.fell_back += 1
        if not self._was_down:
            logger.warning(
                "%s %s; using %s for now", self._primary.name, why, self._backup.name,
            )
            self._was_down = True
        else:
            logger.info("still using %s (%d lines)", self._backup.name, self.fell_back)
        async for chunk in self._backup.stream(text, instruction, pitch):
            yield chunk

    async def aclose(self) -> None:
        for provider in (self._primary, self._backup):
            try:
                await provider.aclose()
            except Exception as exc:      # pragma: no cover - closing anyway
                logger.debug("closing %s failed: %s", provider.name, exc)
