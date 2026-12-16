"""Speech playback: one voice at a time.

The speaker needs the same single-owner treatment as the motors. Two
utterances playing at once is not a degraded experience, it is noise.

V0.1 freezes barge-in, so the rules are simple: an utterance that is already
playing runs to completion, and a request arriving during it takes the single
waiting slot, replacing whoever was waiting. As with motion, contention never
returns an error — a model told "busy" simply retries, which makes the problem
worse rather than better.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import StrEnum

from ..core.errors import InvalidArgument
from ..state.manager import State, StateManager
from .sink import AudioSink, PlaybackStats
from .tts.base import TTSProvider

logger = logging.getLogger("reachy_claw.audio.speech")

#: Guards against an agent handing the robot an essay to read aloud.
MAX_TEXT_CHARS = 500

#: How long a whole streamed answer may run. See AudioConfig.max_answer_s: the
#: sink's own sixty seconds was set when an utterance was one sentence, and it
#: cut a story off mid-paragraph once answers became whole.
MAX_ANSWER_S = 240.0


class SpeechOutcome(StrEnum):
    SPOKEN = "spoken"
    SUPERSEDED = "superseded"   # replaced in the waiting slot by a newer request


@dataclass(slots=True)
class SpeechResult:
    outcome: SpeechOutcome
    stats: PlaybackStats


class SpeechService:
    def __init__(
        self,
        sink: AudioSink,
        tts: TTSProvider,
        state: StateManager | None = None,
        *,
        max_chars: int = MAX_TEXT_CHARS,
        max_answer_s: float = MAX_ANSWER_S,
    ) -> None:
        self._sink = sink
        self._max_answer_s = max_answer_s
        self._tts = tts
        self._state = state
        self._max_chars = max_chars
        self._lock = asyncio.Lock()
        self._waiting: object | None = None
        #: text -> the PCM it synthesised to. See prewarm().
        self._prepared: dict[str, bytes] = {}

    @property
    def speaking(self) -> bool:
        return self._lock.locked()

    def use(self, tts: TTSProvider) -> TTSProvider:
        """Speak with a different provider from here on. Returns the old one.

        The prepared audio goes with it. Filler lines are held as the PCM one
        voice produced, so a swap that kept them would leave the robot saying
        "让我看看" in the voice it used to have and the rest in the new one —
        which is exactly how a changed setting looks like it did not apply.

        The caller closes what it gets back: this service cannot know whether
        the provider is still wanted elsewhere.
        """
        old, self._tts = self._tts, tts
        self._prepared.clear()
        return old

    async def _still_speaking(self) -> None:
        """Told to the state every couple of seconds while audio is going out.

        Without it the speaking watchdog counts from the moment the utterance
        began, and a long answer outlives it: reported on the robot, a story
        past 30 s kept talking with the head still, because the state had
        fallen back to IDLE and taken the speech wobble with it. The watchdog
        still protects against a real stall — a playback that stops pushing
        stops touching too.
        """
        if self._state is not None:
            await self._state.touch()

    async def prepare(self) -> None:
        await self._sink.prepare()

    async def prewarm(self, texts: tuple[str, ...] | list[str]) -> int:
        """Synthesise short fixed lines once and keep the audio.

        A cloud voice takes about 800ms to its first sample, which is most of
        the gap this exists to cover. A line the robot will say hundreds of
        times — "让我看看" while it waits for a model — does not have to pay
        that gap every time, because its text never changes.

        Failures are logged, not raised: a filler line that cannot be
        synthesised should degrade to speaking it normally, not stop the robot
        from starting.
        """
        for text in texts:
            if self._lock.locked():
                # A voice swap can start this background work just before a
                # conversation. CosyVoice serves one request at a time; six
                # filler lines ahead of the answer made it wait 10-30 s.
                logger.info("stopping voice prewarm to let foreground speech through")
                break
            if text in self._prepared:
                continue
            try:
                chunks = [chunk async for chunk in self._tts.stream(text) if chunk]
            except Exception as exc:
                logger.warning("could not prepare speech: %s", type(exc).__name__)
                continue
            self._prepared[text] = b"".join(chunks)
        logger.info("%d line(s) ready to play without synthesising", len(self._prepared))
        return len(self._prepared)

    @property
    def prepared(self) -> tuple[str, ...]:
        return tuple(self._prepared)

    async def say_prepared(self, text: str) -> SpeechResult:
        """Say a prewarmed line straight from memory, or fall back to say()."""
        pcm = self._prepared.get(text)
        if pcm is None:
            return await self.say(text)

        async def _once():
            yield pcm

        async with self._lock:
            if self._state is not None:
                await self._state.enter(State.SPEAKING)
            try:
                stats = await self._sink.play(
                    _once(),
                    source_rate=self._tts.sample_rate,
                    source_channels=self._tts.channels,
                    gain=getattr(self._tts, "gain", 1.0),
                    on_progress=self._still_speaking,
                )
            finally:
                if self._state is not None:
                    await self._state.to_idle()
            return SpeechResult(SpeechOutcome.SPOKEN, stats)

    async def say(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> SpeechResult:
        text = (text or "").strip()
        if not text:
            raise InvalidArgument(
                "text is empty", remedy="Pass the sentence the robot should say."
            )
        if len(text) > self._max_chars:
            raise InvalidArgument(
                f"text is {len(text)} characters; the limit is {self._max_chars}",
                remedy="Say something shorter, or split it across turns. "
                       "Speech is for conversation, not for reading documents aloud.",
            )

        token = object()
        self._waiting = token
        async with self._lock:
            if self._waiting is not token:
                # A newer utterance claimed the slot while we queued.
                logger.info("utterance superseded before it started")
                return SpeechResult(SpeechOutcome.SUPERSEDED, PlaybackStats())
            self._waiting = None

            if self._state is not None:
                await self._state.enter(State.SPEAKING)
            try:
                stats = await self._sink.play(
                    self._tts.stream(text, instruction, pitch),
                    source_rate=self._tts.sample_rate,
                    source_channels=self._tts.channels,
                    gain=getattr(self._tts, "gain", 1.0),
                    on_progress=self._still_speaking,
                )
            finally:
                if self._state is not None:
                    await self._state.to_idle()

            logger.info(
                "spoke %d chars: first audio %sms, %.2fs of speech",
                len(text),
                round(stats.first_audio_ms) if stats.first_audio_ms else "?",
                stats.audio_seconds,
            )
            return SpeechResult(SpeechOutcome.SPOKEN, stats)

    async def say_stream(
        self, chunks, instruction: str = "", pitch: int = 0
    ) -> SpeechResult:
        """Say text that is still being written.

        Measured against the bidirectional endpoint: for a one-sentence answer
        this saves nothing, because the clauses arrive too close together for
        the service to start early. For a three-sentence one it saved 3.3
        seconds — first audio at 2.0s against 5.3s. So this exists for the
        conversation loop, and the single-sentence paths keep calling say().

        A provider with no streaming input collects the text and synthesises
        it whole, which is correct, just without the head start.
        """
        stream_text = getattr(self._tts, "stream_text", None)

        async def audio():
            if stream_text is None:
                text = "".join([piece async for piece in chunks])
                async for chunk in self._tts.stream(text, instruction, pitch):
                    yield chunk
                return
            async for chunk in stream_text(chunks, instruction, pitch):
                yield chunk

        async with self._lock:
            if self._state is not None:
                await self._state.enter(State.SPEAKING)
            try:
                stats = await self._sink.play(
                    audio(),
                    source_rate=self._tts.sample_rate,
                    source_channels=self._tts.channels,
                    gain=getattr(self._tts, "gain", 1.0),
                    on_progress=self._still_speaking,
                )
            finally:
                if self._state is not None:
                    await self._state.to_idle()
            logger.info(
                "spoke a stream: first audio %sms, %.2fs of speech",
                round(stats.first_audio_ms) if stats.first_audio_ms else "?",
                stats.audio_seconds,
            )
            return SpeechResult(SpeechOutcome.SPOKEN, stats)

    async def say_sentences(
        self, sentences, instruction: str = "", pitch: int = 0,
        *, progress: Utterance | None = None, lookahead: int | None = None,
    ) -> SpeechResult:
        """Say sentences as they arrive, synthesising the next one early.

        Sentence by sentence through the provider's ordinary `stream`, rather
        than through a provider that takes streaming text. That way it works
        with every voice here — the cloud one, the WebSocket one, and the
        system voice this falls back to when the network is gone — and an
        interruption can be placed at a sentence rather than guessed from a
        speaking rate.

        While one sentence plays, the next `lookahead` are already being
        synthesised, so there is no gap between them to hear.

        How far ahead is the provider's to say. One was right while every
        voice was a cloud one: a sentence synthesised is money spent, and one
        the person interrupts is spent for nothing. A local voice spends no
        money and is slower — CosyVoice takes 1.5-2.5s a sentence, and a short
        sentence is 1.5s of audio, so one ahead does not cover the next.
        Measured on the robot: a seven-sentence answer took 29s of wall clock
        to play 24.2s of speech, and those five seconds were heard as the
        robot stopping between sentences.

        A sentence that cannot be synthesised is skipped with a warning, and a
        text stream that fails ends the speech where it got to. Nothing here
        raises once the robot has started talking.
        """
        progress = progress if progress is not None else Utterance()
        if lookahead is None:
            lookahead = getattr(self._tts, "lookahead", 1)
        end = object()
        slots = asyncio.Semaphore(max(0, lookahead) + 1)
        jobs: asyncio.Queue = asyncio.Queue()
        synthesising: list[asyncio.Task] = []
        rate, channels = self._tts.sample_rate, self._tts.channels

        async def synthesise(text: str, out: asyncio.Queue) -> None:
            try:
                async for chunk in self._tts.stream(text, instruction, pitch):
                    if chunk:
                        await out.put(chunk)
            except Exception as exc:
                logger.warning("could not synthesise speech: %s", type(exc).__name__)
            finally:
                await out.put(None)

        # The opening sentence is often two or three characters — "好。",
        # "行，我讲一个。" — and a short sentence buys little time. Measured on
        # the robot: a 2.3s opener leaves a 0.16s gap before the next sentence
        # is ready, which nobody hears, while a 1.0s opener leaves 1.5s, which
        # everybody does. The synthesiser's cost is per request and barely
        # depends on length, so joining a short opener to what follows is
        # nearly free — and only happens when the opener is short, so an
        # answer that starts with a real sentence is unaffected.
        least = getattr(self._tts, "min_first_chars", 0)

        async def produce() -> None:
            opening: list[str] = []
            try:
                async for sentence in sentences:
                    sentence = (sentence or "").strip()
                    if not sentence:
                        continue
                    if least and progress.first_text_at is None:
                        opening.append(sentence)
                        if sum(len(part) for part in opening) < least:
                            continue
                        sentence, opening = "".join(opening), []
                    await slots.acquire()
                    index = progress.written(sentence)
                    out: asyncio.Queue = asyncio.Queue()
                    synthesising.append(asyncio.ensure_future(synthesise(sentence, out)))
                    await jobs.put((index, out))
                if opening:
                    # The whole answer was shorter than the opener's minimum.
                    # Saying it is the point; holding it back would be silence.
                    await slots.acquire()
                    index = progress.written("".join(opening))
                    out = asyncio.Queue()
                    synthesising.append(
                        asyncio.ensure_future(synthesise("".join(opening), out)))
                    await jobs.put((index, out))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                progress.error = str(exc).strip() or type(exc).__name__
                logger.warning("the answer stopped halfway")
            finally:
                jobs.put_nowait(end)
                closing = getattr(sentences, "aclose", None)
                if closing is not None:
                    try:
                        await closing()
                    except Exception:
                        logger.debug("closing the sentence stream", exc_info=True)

        async def packets():
            while True:
                job = await jobs.get()
                if job is end:
                    return
                index, out = job
                try:
                    while (chunk := await out.get()) is not None:
                        yield index, chunk
                    yield index, None
                finally:
                    slots.release()

        async def audio():
            source = packets()
            reserve = getattr(self._tts, "startup_audio_s", 0.0)
            feeder = None
            pending = []
            exhausted = False
            try:
                if reserve > 0:
                    # Keep synthesis moving while collecting a small reserve.
                    # Queue gets can time out without cancelling the generator
                    # or losing a PCM packet. The bounded queue also preserves
                    # backpressure and limits work discarded on interruption.
                    ready = asyncio.Queue(maxsize=8)

                    async def feed():
                        async for packet in source:
                            await ready.put(packet)
                        await ready.put(end)

                    feeder = asyncio.create_task(feed())
                    deadline = time.perf_counter() + getattr(
                        self._tts, "startup_wait_s", 8.0)
                    seconds = 0.0
                    while seconds < reserve:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            break
                        try:
                            packet = await asyncio.wait_for(ready.get(), remaining)
                        except TimeoutError:
                            break
                        if packet is end:
                            exhausted = True
                            break
                        pending.append(packet)
                        if packet[1] is not None:
                            seconds += len(packet[1]) / (2 * channels) / rate
                    logger.info("speech startup reserve: %.2fs audio, %s",
                                seconds, "answer complete" if exhausted else "streaming")

                async def buffered():
                    for packet in pending:
                        yield packet
                    if exhausted:
                        return
                    if feeder is None:
                        async for packet in source:
                            yield packet
                    else:
                        while (packet := await ready.get()) is not end:
                            yield packet

                async for index, chunk in buffered():
                    if chunk is None:
                        progress.finished(index)
                    else:
                        # Only handed-off audio counts as heard. Prefilling
                        # must not advance interruption history or its clock.
                        progress.played(index, len(chunk) / (2 * channels) / rate)
                        yield chunk
            finally:
                if feeder is not None:
                    feeder.cancel()
                    await asyncio.gather(feeder, return_exceptions=True)
                await source.aclose()

        async with self._lock:
            if self._state is not None:
                await self._state.enter(State.SPEAKING)
            producer = asyncio.ensure_future(produce())
            output = audio()
            try:
                stats = await self._sink.play(
                    output, source_rate=rate, source_channels=channels,
                    gain=getattr(self._tts, "gain", 1.0),
                    on_progress=self._still_speaking,
                    max_seconds=self._max_answer_s,
                )
            finally:
                await output.aclose()
                producer.cancel()
                for task in synthesising:
                    task.cancel()
                await asyncio.gather(producer, *synthesising, return_exceptions=True)
                if self._state is not None:
                    await self._state.to_idle()
            logger.info(
                "spoke %d sentence(s) as written: first audio %sms, %.2fs of speech, "
                "%d playback underrun(s), %.2fs of gaps",
                len(progress.sentences),
                round(stats.first_audio_ms) if stats.first_audio_ms else "?",
                stats.audio_seconds,
                stats.underruns,
                stats.gap_seconds,
            )
            return SpeechResult(SpeechOutcome.SPOKEN, stats)

    async def aclose(self) -> None:
        await self._sink.close()
        await self._tts.aclose()


class Utterance:
    """What has been written and what has come out of the speaker, per sentence.

    Kept so that an interrupted answer can be remembered as what the person
    actually heard. The timeline mirrors the sink's: audio time runs with the
    clock while the robot has something to play, and the clock skips ahead
    over a gap, because the robot plays the next chunk the moment it arrives.
    """

    def __init__(self, chars_per_s: float = 4.4) -> None:
        self._chars_per_s = chars_per_s
        self.sentences: list[str] = []
        #: Seconds of audio per sentence so far.
        self.seconds: list[float] = []
        self.complete: list[bool] = []
        #: perf_counter when the first sentence was written, and when its first
        #: sound was handed to the speaker. The gap between the two is the
        #: synthesiser's; before the first, the model's.
        self.first_text_at: float | None = None
        self.first_audio_at: float | None = None
        #: Set when the text stream failed partway.
        self.error = ""
        self._origin: float | None = None
        self._audio_s = 0.0

    def written(self, sentence: str) -> int:
        if self.first_text_at is None:
            self.first_text_at = time.perf_counter()
        self.sentences.append(sentence)
        self.seconds.append(0.0)
        self.complete.append(False)
        return len(self.sentences) - 1

    def played(self, index: int, seconds: float) -> None:
        now = time.perf_counter()
        if self.first_audio_at is None:
            self.first_audio_at = now
        if self._origin is None or self._audio_s < now - self._origin:
            self._origin = now - self._audio_s
        self._audio_s += seconds
        self.seconds[index] += seconds

    def finished(self, index: int) -> None:
        self.complete[index] = True

    @property
    def text(self) -> str:
        return "".join(self.sentences)

    def heard(self, at: float | None = None) -> str:
        """The part of the answer that had come out of the speaker by `at`."""
        from ..agent.barge_in import heard_part

        if self._origin is None:
            return ""
        at = time.perf_counter() if at is None else at
        position = max(0.0, min(self._audio_s, at - self._origin))
        out, start = [], 0.0
        for sentence, seconds, complete in zip(self.sentences, self.seconds, self.complete):
            if seconds <= 0.0:
                break
            if position >= start + seconds:
                out.append(sentence)
                start += seconds
                continue
            # This sentence's own pace where it is known, which beats a rate
            # measured on another sentence at another speed.
            speakable = sum(1 for ch in sentence if ch not in "，。？！、,.?!；;：: ")
            rate = speakable / seconds if complete and seconds > 0 else self._chars_per_s
            part = heard_part(sentence, position - start, rate)
            if part and part != "……":
                out.append(part)
            break
        return "".join(out)
