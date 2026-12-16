"""Push-to-talk listening.

V0.1 freezes wake words, VAD and continuous listening, so a turn starts when
something explicitly asks the robot to listen for a fixed window. That keeps
the acceptance chain honest: there is a defined moment the recording begins,
rather than a wake word that may or may not fire.

Listening owns the microphone the same way speech owns the speaker: one
recording at a time.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from ..core.errors import InvalidArgument
from ..state.manager import State, StateManager
from .asr.base import ASRProvider, Transcript
from .source import AudioSource, Recording

logger = logging.getLogger("reachy_claw.audio.listen")

MIN_SECONDS = 1.0
MAX_SECONDS = 30.0


@dataclass(slots=True)
class ListenResult:
    transcript: Transcript
    recording: Recording


class _LiveTranscription:
    """Feeds a recogniser's stream from the recording as it happens.

    Opened on the first frame of speech rather than when listening starts:
    most listening windows at a desk end with nobody speaking, and a session
    opened for each would be a connection held open for nothing. The
    handshake measured ~140 ms, which lands inside the first syllables.
    Frames that arrive while it is opening wait in order.
    """

    def __init__(self, asr) -> None:
        self._asr = asr
        self._stream = None
        self._opening: asyncio.Task | None = None
        self._backlog: list = []
        self.failed: Exception | None = None

    def tap(self, frame) -> None:
        if self.failed is not None:
            return
        if self._stream is not None:
            self._stream.feed(frame)
            return
        self._backlog.append(frame)
        if self._opening is None:
            self._opening = asyncio.ensure_future(self._open())

    async def _open(self) -> None:
        try:
            stream = await self._asr.open_stream()
        except Exception as exc:
            self.failed = exc
            return
        for frame in self._backlog:          # in order, before anything newer
            stream.feed(frame)
        self._backlog = []
        self._stream = stream

    @property
    def text(self) -> str | None:
        """Recognised so far, or None when the stream cannot say."""
        if self._stream is None:
            return "" if self._opening is not None and self.failed is None else None
        return getattr(self._stream, "text", None)

    @property
    def changed_at(self) -> float | None:
        return getattr(self._stream, "changed_at", None)

    @property
    def fed_s(self) -> float:
        """Seconds of audio handed over, including what is still queued."""
        waiting = sum(f.size for f in self._backlog) / 16000
        return getattr(self._stream, "fed_s", 0.0) + waiting

    @property
    def decoded_s(self) -> float | None:
        """Seconds of it the recogniser has got through, or None if it cannot
        say. Barge-in uses the gap: see agent/barge_in.py."""
        return getattr(self._stream, "decoded_s", None)

    async def finish(self):
        """The streamed transcript, or None if there is none to use."""
        if self._opening is None:
            return None                      # nobody spoke
        await self._opening
        if self._stream is None:
            return None
        return await self._stream.finish()

    async def abort(self) -> None:
        if self._opening is not None and not self._opening.done():
            self._opening.cancel()
        if self._stream is not None:
            await self._stream.abort()


#: Words have stopped arriving for this long: they have finished speaking,
#: whatever the level says. Longer than the level rule's own silence (0.7 s),
#: so in a quiet room that rule still ends the turn and this never fires.
WORDS_STILL_S = 1.2

#: Loud for this long and not one word: it is the room, not a person.
NO_WORDS_S = 4.0


class _WordsJudge:
    """Ends a recording on what was recognised rather than on the level.

    The level rule assumes the room goes quiet between sentences. Measured on
    the robot on 2026-09-15, with steady noise from outside the window (peaks
    0.13-0.17, as loud as a person at a metre): every recording ran to the
    20-second limit, and every silent window was "somebody speaking". The
    recogniser knew better — it returned the question word for word, and
    nothing at all for the noise. So it decides the two cases the level rule
    cannot, and the level rule keeps deciding everything else.
    """

    def __init__(self, live: _LiveTranscription) -> None:
        self._live = live
        self._speaking_since: float | None = None
        self.reason = ""

    def __call__(self, detector) -> bool:
        import time

        from ..agent.streaming import speakable
        from .vad import Phase

        if detector.phase is not Phase.SPEAKING:
            return False
        text = self._live.text
        if text is None:
            return False                     # a stream that cannot tell
        now = time.perf_counter()
        if self._speaking_since is None:
            self._speaking_since = now
        if speakable(text):
            changed = self._live.changed_at or self._speaking_since
            if now - changed >= WORDS_STILL_S:
                self.reason = "words stopped"
                return True
        elif now - self._speaking_since >= NO_WORDS_S:
            self.reason = "no words"
            return True
        return False


def _streams(asr) -> bool:
    """A wrapper says whether what it wraps can stream; anything else, by
    having the method. Named `can_stream` on purpose: a plain `streams` was
    read off a test double's list of opened streams, and an empty list said
    no."""
    can = getattr(asr, "can_stream", None)
    return bool(can) if can is not None else hasattr(asr, "open_stream")


class ListenService:
    def __init__(
        self,
        source: AudioSource,
        asr: ASRProvider,
        state: StateManager | None = None,
        *,
        min_seconds: float = MIN_SECONDS,
        max_seconds: float = MAX_SECONDS,
    ) -> None:
        self._source = source
        self._asr = asr
        self._state = state
        self._min_seconds = min_seconds
        self._max_seconds = max_seconds
        self._lock = asyncio.Lock()
        self._warmup: asyncio.Task | None = None

    @property
    def listening(self) -> bool:
        return self._lock.locked()

    @property
    def streaming_asr(self):
        """The recogniser, if it can stream; otherwise None."""
        return self._asr if _streams(self._asr) else None

    def use(self, asr: ASRProvider) -> ASRProvider:
        """Listen with a different recogniser from here on. Returns the old one.

        The microphone is retuned to it: the source resamples to whatever the
        recogniser asked for, and a swap that left the old rate in place would
        feed 16k audio to a model expecting something else — heard as a voice
        at the wrong pitch, which every recogniser transcribes as nonsense.

        The caller closes what it gets back, and calls `prepare()` again to
        warm the new model.
        """
        old, self._asr = self._asr, asr
        self._source.target_rate = asr.sample_rate
        return old

    @property
    def source(self):
        """The microphone, for a caller that wants audio rather than words.

        Recording a corpus is the case: the same clearing and draining this
        service does, without a recogniser in the way.
        """
        return self._source

    async def prepare(self) -> None:
        """Prepare the microphone, and warm the model without blocking startup.

        Loading whisper takes ~2.5s warm and minutes on a first run that has to
        download it. Doing that inline pushed the MCP server past the startup
        timeout of a real client, so it happens in the background instead: the
        first reachy_listen waits for it, everything else starts immediately.
        """
        await self._source.prepare()
        warmup = getattr(self._asr, "warmup", None)
        if warmup is not None:
            self._warmup = asyncio.ensure_future(self._warm(warmup))

    async def _warm(self, warmup) -> None:
        try:
            await warmup()
        except Exception as exc:
            logger.warning("ASR warm-up failed; the first listen will be slow: %s", exc)

    async def listen(self, seconds: float, *, endpoint=None, seed=None,
                     floor: float | None = None) -> ListenResult:
        """Record and transcribe.

        `endpoint`, when given, ends the recording when the speaker stops
        instead of when `seconds` runs out. `seconds` still bounds the wait:
        the window a person needs is the length of what they were going to
        say, and nobody knows that in advance, but something has to stop a
        turn that never ends.
        """
        if not self._min_seconds <= seconds <= self._max_seconds:
            raise InvalidArgument(
                f"seconds must be between {self._min_seconds:g} and "
                f"{self._max_seconds:g}, got {seconds:g}",
                remedy="Five seconds suits a single spoken sentence.",
            )
        if self.listening:
            raise InvalidArgument(
                "the robot is already listening",
                remedy="Wait for the current reachy_listen call to return.",
            )

        if self._warmup is not None and not self._warmup.done():
            logger.info("waiting for the ASR model to finish loading")
            await self._warmup

        async with self._lock:
            if self._state is not None:
                await self._state.enter(State.LISTENING)
            # Only an endpointed recording can stream: a fixed window has no
            # "they have started" to open the stream on.
            live = (_LiveTranscription(self._asr)
                    if (endpoint is not None or seed is not None) and _streams(self._asr)
                    else None)
            judge = _WordsJudge(live) if live is not None else None
            try:
                if seed is not None:
                    # Someone is already talking: only endpointing can pick up
                    # from the middle of a sentence.
                    from .vad import Settings
                    recording = await self._source.record_until_silence(
                        endpoint or Settings(), seed=seed, floor=floor,
                        tap=live.tap if live else None, stop=judge,
                    )
                else:
                    recording = await (
                        self._source.record_until_silence(
                            endpoint, tap=live.tap if live else None, stop=judge)
                        if endpoint is not None else self._source.record(seconds)
                    )
                if judge is not None and judge.reason:
                    recording.ended_by = judge.reason
            except BaseException:
                if live is not None:
                    await live.abort()
                raise
            finally:
                # Stop the listening animation before transcribing: the robot
                # is thinking now, not listening.
                if self._state is not None:
                    await self._state.enter(State.THINKING)

            if recording.ended_by == "no words":
                # Already known to hold no words; asking the recogniser again
                # would cost a second and say the same.
                if live is not None:
                    await live.abort()
                logger.info("%.1fs of sound and no words: the room, not a person",
                            recording.captured_s)
                return ListenResult(
                    Transcript(text="", duration_s=recording.captured_s), recording
                )

            if recording.silent:
                if live is not None:
                    await live.abort()
                logger.info("recording was silent (rms %.5f)", recording.rms)
                return ListenResult(
                    Transcript(text="", duration_s=recording.captured_s), recording
                )

            transcript, how = None, "whole"
            if live is not None:
                try:
                    transcript = await live.finish()
                    how = "streamed"
                except Exception as exc:
                    # The recording is kept locally, so a stream that failed
                    # costs the head start and nothing else.
                    logger.warning("streamed recognition failed (%s); "
                                   "transcribing the recording instead", exc)
                    transcript = None
                if live.failed is not None:
                    logger.warning("could not open a recognition stream (%s); "
                                   "transcribing the recording instead", type(live.failed).__name__)
            if transcript is None:
                how = "whole"
                transcript = await self._asr.transcribe(
                    recording.audio, recording.sample_rate
                )
            logger.info(
                "transcribed %.2fs in %.0fms (%s): %d characters",
                recording.captured_s, transcript.latency_ms, how, len(transcript.text),
            )
            return ListenResult(transcript, recording)

    async def aclose(self) -> None:
        if self._warmup is not None and not self._warmup.done():
            self._warmup.cancel()
        await self._asr.aclose()
