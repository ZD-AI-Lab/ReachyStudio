"""Recording from the robot's microphone.

The one non-obvious rule here is that the buffer must be cleared before every
recording. Measured on hardware: a 5-second recording without clearing returns
**14.66 seconds** of audio, roughly ten of them captured before the user
started speaking. Handing that to ASR does not degrade the transcript, it
transcribes the wrong thing entirely.

    without clear   5.0s wall -> 14.66s audio  (2.93x)
    with clear      5.0s wall ->  4.66s audio  (0.93x)

There are **two** buffers, and clearing only one is not enough. The daemon's
appsink is emptied over REST, but the SDK's client-side appsink on this machine
holds its own ~10s backlog that keeps filling for as long as the connection is
open. So the local buffer is drained by pulling and discarding until it runs
dry, and only then does the timed capture begin.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import numpy as np

from ..backend.base import RobotBackend

logger = logging.getLogger("reachy_claw.audio.source")


@dataclass(slots=True)
class Recording:
    audio: np.ndarray          # float32 mono
    sample_rate: int
    requested_s: float
    captured_s: float
    rms: float
    chunks: int
    #: Set when endpointing was used. Tuning this from another room is
    #: guesswork without them: what the room measured, what a voice had to
    #: beat, and how loud the loudest thing actually was.
    room_rms: float | None = None
    threshold: float | None = None
    peak_rms: float | None = None
    heard_speech: bool | None = None
    #: True when more audio arrived than was asked for and the oldest was
    #: dropped — normally a sign that clearing the backlog did not take.
    truncated: bool = False
    #: What ended it, when it was not the level rule: "words stopped" or
    #: "no words". See audio/listen.py, _WordsJudge.
    ended_by: str = ""

    @property
    def silent(self) -> bool:
        return self.rms < 0.002


#: How long a carried-on recording may deliver nothing before it is treated
#: as closed. Live audio arrives every 20 ms.
SEEDED_SILENCE_S = 1.5


#: How far past the bar the backlog has to be before it counts as a voice.
#: The bar itself is not enough: a capture whose peak was 0.0088 against a bar
#: of 0.0060 passed, the detector was told a sentence was already under way,
#: and it then ended that sentence at the first quiet stretch — before the
#: person had finished. Speech is peaky, so this asks the peak for the margin
#: and the body only to clear the bar.
CARRY_PEAK_MARGIN = 3.0


def _is_speech(audio: np.ndarray, settings, floor: float | None) -> bool:
    """Whether this much audio is somebody talking rather than a quiet room.

    Deciding whether audio pulled from the microphone's backlog is worth
    carrying into the recording. Getting this wrong is expensive in both
    directions: carried when it should not be, the detector believes a
    sentence is under way and ends it early; not carried when it should be,
    the first words of the sentence are lost.
    """
    if audio.size == 0:
        return False
    audio = audio.astype(np.float64)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.abs(audio).max())
    bar = max(floor or 0.0, settings.floor_rms) * settings.threshold
    return rms >= bar and peak >= bar * CARRY_PEAK_MARGIN

class AudioSource:
    """Records a fixed window and returns mono audio at the requested rate."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        target_rate: int = 16000,
        poll_interval_s: float = 0.004,
        settle_s: float = 0.05,
        drain_timeout_s: float = 1.5,
        keep_s: float = 0.8,
    ) -> None:
        self._backend = backend
        self._target_rate = target_rate
        self._poll_interval_s = poll_interval_s
        self._settle_s = settle_s
        self._drain_timeout_s = drain_timeout_s
        #: How much of the drained audio to keep. The same 0.8s barge-in hands
        #: to the next turn, and for the same reason: that is about how much of
        #: a sentence is lost when the microphone is caught up mid-word.
        self._keep_s = keep_s
        self._rate: int | None = None
        self._channels: int | None = None

    @property
    def target_rate(self) -> int:
        """The rate audio comes out at. Settable: the recogniser can change
        under a running console, and it is the one who decides this."""
        return self._target_rate

    @target_rate.setter
    def target_rate(self, rate: int) -> None:
        self._target_rate = int(rate)

    async def prepare(self) -> tuple[int, int]:
        if self._rate is None or self._channels is None:
            self._rate, self._channels = await self._backend.audio_input_format()
            logger.info("microphone format: %d Hz x %d", self._rate, self._channels)
        return self._rate, self._channels

    async def record(self, seconds: float) -> Recording:
        rate, channels = await self.prepare()

        # Non-negotiable: drop the backlog first, or ASR hears the past.
        await self._backend.clear_input_buffer()
        await self._backend.start_recording()
        if self._settle_s:
            await asyncio.sleep(self._settle_s)
        # The tail is dropped here on purpose. This path promises exactly
        # `seconds` of audio — a corpus take, the console's microphone test —
        # and audio from before it began would break that promise and trip the
        # "the backlog was not cleared" guard. The conversation path keeps it;
        # see record_until_silence.
        drained, _tail = await self._drain_local_buffer()

        chunks: list[np.ndarray] = []
        started = time.perf_counter()
        try:
            while time.perf_counter() - started < seconds:
                chunk = await self._backend.get_audio_chunk()
                if chunk is None:
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
        finally:
            try:
                await self._backend.stop_recording()
            except Exception as exc:
                logger.warning("stop_recording failed: %s", exc)

        raw = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        mono = self._downmix(raw, channels)
        if rate != self._target_rate:
            mono = self._resample(mono, rate, self._target_rate)

        # Clearing the backlog is best-effort by design, so guard the outcome:
        # keep only the newest `seconds`, because the backlog is old audio at
        # the front and what the user just said is at the end.
        wanted = int(seconds * self._target_rate)
        truncated = mono.size > wanted * 1.05
        if truncated:
            logger.warning(
                "captured %.2fs for a %.1fs window; keeping the newest audio "
                "(the input backlog was not cleared)",
                mono.size / self._target_rate, seconds,
            )
            mono = mono[-wanted:]

        rms = float(np.sqrt((mono.astype(np.float64) ** 2).mean())) if mono.size else 0.0
        recording = Recording(
            audio=mono,
            sample_rate=self._target_rate,
            requested_s=seconds,
            captured_s=round(mono.size / self._target_rate, 2),
            rms=round(rms, 5),
            chunks=len(chunks),
            truncated=truncated,
        )
        logger.info(
            "recorded %.2fs of %.1fs requested (rms %.4f)",
            recording.captured_s, seconds, recording.rms,
        )
        return recording

    async def start_capture(self) -> "Capture":
        """Begin recording, and return only once audio is being kept.

        For a caller that is about to make the sound it wants recorded — a
        second machine playing a phrase into the room, a person about to
        speak. The two-step shape exists because "start, wait a bit, play"
        loses the beginning: measured, a fixed 1.5s wait after the request
        still cut the opening 「北京」 off the first sentence, because the
        backlog had not finished draining when the sound began.

        So the buffers are cleared and drained here, before returning, the
        same two steps every other recording path takes. When this returns,
        the next sound the room makes is in the recording.
        """
        rate, channels = await self.prepare()
        await self._backend.clear_input_buffer()
        await self._backend.start_recording()
        if self._settle_s:
            await asyncio.sleep(self._settle_s)
        await self._drain_local_buffer()
        capture = Capture(self, rate, channels)
        capture.begin()
        return capture

    async def record_until_silence(self, settings=None, *, seed=None,
                                   floor: float | None = None,
                                   tap=None, stop=None) -> Recording:
        """Record until whoever is talking stops, rather than for a fixed time.

        The window a person needs is the length of what they were going to
        say, which nobody knows in advance. A fixed one catches half the
        sentences: short ones leave seconds of silence for the recogniser to
        chew on, long ones are cut off mid-word.

        Chunks are converted as they arrive rather than at the end, because
        the detector's thresholds are in the target rate and mono — comparing
        levels across a resample would be comparing two different signals.
        """
        from .vad import Phase, Settings, SpeechDetector

        rate, channels = await self.prepare()
        detector = SpeechDetector(
            sample_rate=self._target_rate, settings=settings or Settings()
        )

        if seed is None:
            began = time.perf_counter()
            await self._backend.clear_input_buffer()
            cleared = time.perf_counter()
            await self._backend.start_recording()
            if self._settle_s:
                await asyncio.sleep(self._settle_s)
            opened = time.perf_counter()
            _, tail = await self._drain_local_buffer()
            # Said at INFO because this window is the single largest thing
            # deciding whether the recogniser gets the sentence right. Anything
            # a person says while it is open is discarded, and measured on the
            # corpus, losing the first 100ms is enough to turn 「算了你帮我查
            # 一下」 into 「再频帮我查一下」 — the opening word becomes a
            # different word rather than going missing, which is how it is
            # reported: "it mishears". Losing 300ms drops the character
            # outright. So the number belongs where somebody reading a log
            # about a misheard sentence will see it.
            logger.info("recording opened in %.0f ms (clear %.0f, start %.0f, "
                        "drain %.0f)", (time.perf_counter() - began) * 1000,
                        (cleared - began) * 1000, (opened - cleared) * 1000,
                        (time.perf_counter() - opened) * 1000)
            # Somebody who starts talking the moment the robot stops saying
            # 我在 is heard by the microphone before this recording begins, and
            # the drain above would throw their first words away — reported as
            # "帮我讲一个二三百字以上的故事" arriving as "的二三百字以上的故事",
            # which the robot then answers as though it were the question.
            #
            # `resume` is the right handover — barge-in uses it — but only for
            # what it says on the label: the person is talking *now*. Handed
            # silence it puts the detector into "already speaking", and every
            # recording then opened by announcing it had heard somebody at a
            # peak of 0.002 against a bar of 0.006, kept two seconds of
            # nothing, and reported that nobody spoke. Two of those in a row
            # end a conversation, so the robot answered 我在 and went deaf.
            #
            # So the tail is measured first, and carried only when it is loud
            # enough to be a voice by the same rule the detector itself uses.
            if tail:
                carried = self._downmix(np.concatenate(tail), channels)
                if rate != self._target_rate:
                    carried = self._resample(carried, rate, self._target_rate)
                if carried.size and _is_speech(carried, detector.settings, floor):
                    logger.info(
                        "carrying %.2fs from the drain: somebody was already talking",
                        carried.size / self._target_rate)
                    detector.resume(carried, floor)
        else:
            # Carried on from a recording that is already open — the barge-in
            # watcher's. Here `resume` means what it says: somebody is talking
            # right now, and this is what they have said so far. Clearing or
            # draining would throw away exactly the words this exists to keep.
            #
            # Losing this line is not a missing pre-roll, it is a deaf turn:
            # the detector calibrates from scratch against a room it is still
            # measuring, waits out `max_wait_s`, and reports that nobody
            # spoke — which is the "it stopped for me and then heard nothing"
            # a real conversation produced twice.
            detector.resume(np.asarray(seed, dtype=np.float32), floor)

        # `tap` receives exactly the audio the endpointer keeps — pre-roll
        # first, then each frame of the utterance as it arrives — so a stream
        # fed from it hears what a whole-recording transcription would have.
        forwarded = 0

        def forward() -> None:
            nonlocal forwarded
            if tap is None:
                return
            kept = detector._kept
            while forwarded < len(kept):
                tap(kept[forwarded])
                forwarded += 1

        forward()

        started = time.perf_counter()
        last_audio = started
        chunks = 0
        # A hard stop above every soft one: a detector that never says done —
        # a stuck stream, a room that is loud all afternoon — must not hold
        # the robot for the rest of the day.
        deadline = started + detector.settings.max_wait_s + \
            detector.settings.max_speech_s + 5.0
        try:
            while detector.phase is not Phase.DONE:
                elapsed = time.perf_counter() - started
                if started + elapsed > deadline:
                    logger.warning("endpointing gave up after %.0fs", deadline - started)
                    break
                # The detector counts the audio it was fed, and over a laggy
                # link that runs behind the clock: a 6s budget for somebody to
                # start talking was measured taking 10.8s of a person's actual
                # waiting. Whoever is standing there experiences the clock, so
                # the wait is bounded by both.
                if (detector.phase in (Phase.CALIBRATING, Phase.WAITING)
                        and elapsed > detector.settings.max_wait_s):
                    logger.info(
                        "nobody spoke within %.1fs (the stream was %.1fs behind)",
                        elapsed, elapsed - detector.result().waited_seconds,
                    )
                    break
                chunk = await self._backend.get_audio_chunk()
                if chunk is None:
                    if (seed is not None
                            and time.perf_counter() - last_audio > SEEDED_SILENCE_S):
                        # Carried-on recordings arrive already open; if the
                        # stream went away underneath (a reconnect), nothing
                        # will ever come, and the hard deadline is half a
                        # minute of somebody waiting.
                        logger.warning("the carried-on recording stopped delivering audio")
                        break
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                last_audio = time.perf_counter()
                chunks += 1
                frame = self._downmix(
                    np.asarray(chunk, dtype=np.float32).reshape(-1), channels
                )
                if rate != self._target_rate:
                    frame = self._resample(frame, rate, self._target_rate)
                detector.feed(frame)
                forward()
                if stop is not None and detector.phase is not Phase.DONE and stop(detector):
                    break
        finally:
            try:
                await self._backend.stop_recording()
            except Exception as exc:
                logger.warning("stop_recording failed: %s", exc)

        outcome = detector.result()
        recording = Recording(
            audio=outcome.audio,
            sample_rate=self._target_rate,
            requested_s=round(time.perf_counter() - started, 2),
            captured_s=round(outcome.speech_seconds, 2),
            rms=round(
                float(np.sqrt((outcome.audio.astype(np.float64) ** 2).mean()))
                if outcome.audio.size else 0.0, 5,
            ),
            chunks=chunks,
            truncated=outcome.truncated,
            room_rms=round(outcome.noise_rms, 5),
            threshold=round(outcome.threshold, 5),
            peak_rms=round(outcome.peak_rms, 5),
            heard_speech=outcome.heard_speech,
        )
        logger.info(
            "endpointed: %s after waiting %.1fs (%.2fs of speech; "
            "room %.5f, bar %.5f, peak %.5f)",
            "heard someone" if outcome.heard_speech else "nobody spoke",
            outcome.waited_seconds, outcome.speech_seconds,
            outcome.noise_rms, outcome.threshold, outcome.peak_rms,
        )
        return recording

    async def _drain_local_buffer(self) -> tuple[int, list[np.ndarray]]:
        """Empty the SDK's client-side appsink, keeping only its last moment.

        Clearing the daemon does nothing for the buffer on this machine, and
        that one also holds about ten seconds. Pull until it runs dry.

        What is pulled is mostly old — that is the whole reason for draining —
        but the end of it is not. Somebody who starts talking the instant the
        robot finishes saying "我在" is heard by the microphone before the
        recording begins, and their first words were pulled here and dropped.
        Reported as: it answers 我在, then misses the front of the sentence.

        So the last `KEEP_S` of the drain comes back with it. Older than that
        is genuinely the past and stays discarded; that much is at worst a
        fraction of a second of room tone, and at best the beginning of the
        sentence the whole turn is about.
        """
        started = time.perf_counter()
        discarded = 0
        empty_streak = 0
        tail: list[np.ndarray] = []
        while time.perf_counter() - started < self._drain_timeout_s:
            chunk = await self._backend.get_audio_chunk()
            if chunk is None:
                empty_streak += 1
                # One empty pull and it has caught up. It used to wait for
                # three in a row, which on the robot never came: each pull
                # crosses a thread, live chunks land every 20 ms, and the
                # drain ran its whole timeout every time — measured, 1.5 s
                # and 1.6 s of live audio thrown away at the start of every
                # recording, the first words of every turn. One empty pull,
                # checked by speaking two seconds before a recording began:
                # nothing of it reached the transcript.
                if empty_streak >= 1:
                    break
                await asyncio.sleep(self._poll_interval_s)
                continue
            empty_streak = 0
            piece = np.asarray(chunk, dtype=np.float32).reshape(-1)
            discarded += int(piece.size)
            tail.append(piece)
            # Only the newest matter, and a ten second backlog would otherwise
            # be held in memory for the sake of its last fraction.
            while len(tail) > 1 and sum(p.size for p in tail[1:]) >= self._keep_s * 48000:
                tail.pop(0)
        logger.debug("drained %d samples in %.0f ms before recording",
                    discarded, (time.perf_counter() - started) * 1000)
        return discarded, tail

    @staticmethod
    def _downmix(samples: np.ndarray, channels: int) -> np.ndarray:
        if channels <= 1 or samples.size == 0:
            return samples
        usable = (samples.size // channels) * channels
        return samples[:usable].reshape(-1, channels).mean(axis=1).astype(np.float32)

    @staticmethod
    def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if samples.size == 0:
            return samples
        from math import gcd

        divisor = gcd(source_rate, target_rate)
        try:
            from scipy.signal import resample_poly

            return resample_poly(
                samples, target_rate // divisor, source_rate // divisor
            ).astype(np.float32)
        except ImportError:  # pragma: no cover
            n = int(round(samples.size * target_rate / source_rate))
            positions = np.linspace(0, samples.size - 1, n)
            return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


class Capture:
    """An open recording, stopped by whoever started it.

    Kept deliberately thin: it collects chunks and hands them to the same
    downmix and resample the fixed-window path uses, so a file recorded this
    way is the audio the recogniser would have been given.
    """

    def __init__(self, source: AudioSource, rate: int, channels: int) -> None:
        self._source = source
        self._rate = rate
        self._channels = channels
        self._chunks: list[np.ndarray] = []
        self._task: asyncio.Task | None = None
        self._started = 0.0

    def begin(self) -> None:
        self._started = time.perf_counter()
        self._task = asyncio.ensure_future(self._collect())

    async def _collect(self) -> None:
        while True:
            chunk = await self._source._backend.get_audio_chunk()
            if chunk is None:
                await asyncio.sleep(self._source._poll_interval_s)
                continue
            self._chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))

    async def stop(self) -> Recording:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        try:
            await self._source._backend.stop_recording()
        except Exception as exc:
            logger.warning("stop_recording failed: %s", exc)

        raw = (np.concatenate(self._chunks) if self._chunks
               else np.zeros(0, dtype=np.float32))
        mono = self._source._downmix(raw, self._channels)
        if self._rate != self._source._target_rate:
            mono = self._source._resample(mono, self._rate, self._source._target_rate)
        rms = float(np.sqrt((mono.astype(np.float64) ** 2).mean())) if mono.size else 0.0
        seconds = round(mono.size / self._source._target_rate, 2)
        logger.info("captured %.2fs (rms %.4f)", seconds, rms)
        return Recording(
            audio=mono, sample_rate=self._source._target_rate,
            requested_s=round(time.perf_counter() - self._started, 2),
            captured_s=seconds, rms=round(rms, 5), chunks=len(self._chunks),
            truncated=False,
        )
