"""Deciding when somebody started and stopped talking.

Without this a turn is a fixed window opened by a button, and a fixed window
catches half of the sentences: the short ones leave four seconds of silence
for the recogniser to chew on, and the long ones get cut off mid-word.

The detector is energy-based and calibrated rather than absolute. An absolute
threshold is a promise about a room, and this robot has been measured at 0.004
RMS in a quiet office and 0.02 with a laptop playing across the desk — a
number that works in one is deaf or hair-triggered in the other. So it listens
to the room first and sets the bar above whatever it finds.

Two details decide whether it feels right rather than merely working:

*The floor keeps being re-measured.* A one-shot calibration is a bet that the
room is quiet for the first moment of the turn, and it lost on the first
hardware run: somebody was already talking, their voice was measured as the
room, the bar landed above them and the robot heard nothing for the rest of
the turn. So the floor is a low percentile of the recent past, recomputed
every frame until speech starts — a voice raises it briefly and it falls back
as soon as the room does.

*A pre-roll.* Speech is detected a few frames after it begins, so the frames
before the decision are kept. Without them every utterance loses its first
consonant, and the recogniser hears 「你好」 as 「好」.

*Silence has to persist.* People pause inside sentences. Ending on the first
quiet frame turns one sentence into three, and each fragment reaches the model
without the rest of what was being said.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

logger = logging.getLogger("reachy_claw.audio.vad")


class Phase(StrEnum):
    CALIBRATING = "calibrating"
    WAITING = "waiting"          # room is quiet, nobody has started
    SPEAKING = "speaking"
    DONE = "done"


@dataclass(slots=True)
class Settings:
    #: How much louder than the room's own noise counts as a voice. A ratio
    #: rather than a level, because the room is what changes.
    threshold: float = 3.0
    #: A floor under the measured level, so a quiet moment does not set the
    #: bar where the room itself trips it.
    #:
    #: Set from a distribution, not from a peak, after three wrong guesses in
    #: both directions. Measured through this microphone on 2026-09-07, 245
    #: frames of an empty room and 434 while a voice played across the desk:
    #:
    #:     room    median 0.00123   99th 0.00205   max 0.00282
    #:     speech  median 0.02494   75th 0.05476   90th 0.07558
    #:
    #: A voice is twelve times the room, so the signal was never the problem.
    #: The previous 0.012 put the bar at 0.036 — above the median of speech —
    #: and a whole conversation was recorded as silence with the peak at
    #: 0.048 poking through and nothing sustained enough to count. At 0.002
    #: the bar lands at 0.006: twice the loudest frame the empty room ever
    #: produced, and under roughly 70% of the frames of a voice.
    floor_rms: float = 0.002
    #: And a ceiling on it, so a voice arriving during the first moment of a
    #: turn cannot set a bar it then fails to clear.
    ceiling_rms: float = 0.02
    #: How much recent audio the floor is estimated from.
    window_ms: int = 1500
    #: How long before a decision may be made at all.
    calibrate_ms: int = 300
    #: Speech has to persist before it counts, or a door does — but "persist"
    #: means most of a window rather than every frame of one. A voice dips
    #: below any threshold between syllables, and requiring an unbroken run
    #: means a bar a voice clearly clears is never reached.
    #:
    #: 400 ms rather than 250, because the loudest thing in this room is the
    #: robot. Measured through its own microphone, ten centimetres from its
    #: own servos: still, the level sits at 0.0033 with 1% of frames above
    #: 0.05; moving, the median barely shifts to 0.0041 but the 99th
    #: percentile reaches 0.50 and the peak 0.59. The noise is not a floor to
    #: calibrate against, it is bursts — and a burst lasts as long as a goto,
    #: a few hundred milliseconds. At 20 ms a frame, 250 ms needed six loud
    #: frames and a servo could supply them; 400 ms needs nine, which speech
    #: gives for seconds on end and a motor does not.
    start_ms: int = 400
    start_fraction: float = 0.45
    #: And silence has to persist before it ends, or a pause does.
    silence_ms: int = 700
    #: The window, and the percentile of it, that the room is re-measured
    #: from while somebody speaks. Three seconds and the 10th: a sentence
    #: is mostly voice, so the quiet tail of three seconds of it is the gaps
    #: between words, which is the room.
    end_window_ms: int = 3000
    end_percentile: float = 10.0
    end_warmup_ms: int = 300
    #: Kept from before the decision, so the first syllable survives.
    pre_roll_ms: int = 300
    #: Give up waiting for somebody to speak.
    max_wait_s: float = 8.0
    #: And stop them if they never do.
    max_speech_s: float = 20.0


@dataclass(slots=True)
class Result:
    audio: np.ndarray
    heard_speech: bool
    speech_seconds: float
    waited_seconds: float
    noise_rms: float
    peak_rms: float
    #: What the level had to beat. Reported because tuning this from a
    #: different room is otherwise guesswork: the numbers that matter are the
    #: room's own noise and how far above it a voice actually lands.
    threshold: float = 0.0
    #: True when max_speech_s ended it rather than a silence.
    truncated: bool = False


@dataclass(slots=True)
class SpeechDetector:
    """Fed frames, tells you when the utterance is over.

    Pure and synchronous on purpose: the awkward part of endpointing is the
    state machine, and a state machine that needs a microphone to test is one
    that does not get tested.
    """

    sample_rate: int = 16000
    settings: Settings = field(default_factory=Settings)

    phase: Phase = Phase.CALIBRATING
    noise_rms: float = 0.0
    peak_rms: float = 0.0
    _recent: deque = field(default_factory=deque)
    _pre_roll: deque = field(default_factory=deque)
    _kept: list[np.ndarray] = field(default_factory=list)
    _window: deque = field(default_factory=deque)
    #: Levels heard since the speech began, for re-estimating the room from
    #: the gaps between words. See `_end_threshold`.
    _spoken: deque = field(default_factory=deque)
    _quiet_ms: float = 0.0
    _waited_ms: float = 0.0
    _speech_ms: float = 0.0
    truncated: bool = False

    def __post_init__(self) -> None:
        self._pre_roll = deque(maxlen=64)
        self._recent = deque(maxlen=256)

    @property
    def threshold(self) -> float:
        floor = min(max(self.noise_rms, self.settings.floor_rms),
                    self.settings.ceiling_rms)
        return floor * self.settings.threshold

    def _remeasure(self, frame_ms: float) -> None:
        """The room, as the quietest part of the recent past.

        A percentile rather than a mean: somebody talking through the whole
        window should raise the floor a little, not to their own level. A
        one-shot calibration lost this on the first hardware run — a voice
        arriving during it was measured as the room, and the bar landed above
        the person who was speaking.
        """
        keep = max(1, int(self.settings.window_ms / max(frame_ms, 1.0)))
        while len(self._recent) > keep:
            self._recent.popleft()
        if self._recent:
            self.noise_rms = float(np.percentile(self._recent, 20))

    def _end_threshold(self, frame_ms: float) -> float:
        """What counts as quiet once somebody is speaking. Only ever lower.

        Reported on the robot: a long sentence ended after its first few
        words. The log carried the reason — "room 0.04962, bar 0.06000". The
        room had been measured in the moment listening began, right after the
        robot said 我在, with its own voice and servos still in the air: forty
        times the office's usual 0.001, so the bar went to its ceiling. Speech
        at a metre sits around 0.025 median, so more than half of a sentence
        read as silence to that bar, and 700 ms of it arrived mid-sentence.

        So the room is re-measured from the gaps between words while the
        person talks, over a longer window and a lower percentile than before
        speech — long enough that the speech itself does not raise it. A
        contaminated start falls away as the tail dies; a room that really is
        loud stays loud and keeps its bar. The bar can move down within an
        utterance, never up, so a sentence cannot end early because a burst
        of noise raised it.
        """
        keep = max(1, int(self.settings.end_window_ms / max(frame_ms, 1.0)))
        while len(self._spoken) > keep:
            self._spoken.popleft()
        # Re-estimated from 300 ms on. Waiting for a full second let the early
        # ending happen first: replayed with a contaminated start and a voice
        # at 0.6 of the recorded level, the sentence was cut at 1.8 s, before
        # a second of speech had been heard to re-measure from. The tenth
        # percentile of a short stretch of speech is still well above the
        # room's own level, so estimating early can lower the bar but never
        # past the gaps between words.
        if len(self._spoken) < max(1, int(self.settings.end_warmup_ms / max(frame_ms, 1.0))):
            return self.threshold
        room = max(float(np.percentile(self._spoken, self.settings.end_percentile)),
                   self.settings.floor_rms)
        return min(self.threshold, room * self.settings.threshold)

    def feed(self, frame: np.ndarray) -> Phase:
        """One frame in, the phase after it out."""
        if frame.size == 0:
            return self.phase
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        self.peak_rms = max(self.peak_rms, rms)
        ms = 1000.0 * frame.size / self.sample_rate

        if self.phase is Phase.CALIBRATING:
            self._recent.append(rms)
            self._remeasure(ms)
            self._pre_roll.append(frame)
            self._waited_ms += ms
            if self._waited_ms >= self.settings.calibrate_ms:
                self.phase = Phase.WAITING
                logger.info(
                    "room %.5f, a voice must beat %.5f", self.noise_rms, self.threshold
                )
            return self.phase

        if self.phase is Phase.WAITING:
            # Still measuring: the room is what changes, and a floor fixed at
            # the start of the turn is a bet on the first moment of it.
            self._recent.append(rms)
            self._remeasure(ms)
            self._pre_roll.append(frame)
            self._waited_ms += ms
            # Most of a window, not all of it: between syllables a voice
            # dips under any bar, and an unbroken run is a condition a real
            # sentence never satisfies.
            self._window.append((ms, rms >= self.threshold))
            span = sum(m for m, _ in self._window)
            while span > self.settings.start_ms and len(self._window) > 1:
                dropped, _ = self._window.popleft()
                span -= dropped
            loud = sum(m for m, was_loud in self._window if was_loud)
            if span >= self.settings.start_ms * 0.8 and \
                    loud >= span * self.settings.start_fraction:
                self.phase = Phase.SPEAKING
                self._kept = self._recent_pre_roll()
                self._speech_ms = sum(
                    1000.0 * f.size / self.sample_rate for f in self._kept
                )
                self._quiet_ms = 0.0
            if self._waited_ms >= self.settings.max_wait_s * 1000:
                self.phase = Phase.DONE
            return self.phase

        if self.phase is Phase.SPEAKING:
            self._kept.append(frame)
            self._speech_ms += ms
            self._spoken.append(rms)
            if rms >= self._end_threshold(ms):
                self._quiet_ms = 0.0
            else:
                self._quiet_ms += ms
                if self._quiet_ms >= self.settings.silence_ms:
                    self.phase = Phase.DONE
            if self._speech_ms >= self.settings.max_speech_s * 1000:
                self.truncated = True
                self.phase = Phase.DONE
            return self.phase

        return self.phase

    def resume(self, seed: np.ndarray, floor: float | None = None) -> None:
        """Begin in the middle of an utterance that is already under way.

        For the moment after a barge-in: the person is talking *now*, and a
        detector that starts by calibrating and then waiting for them to start
        loses their opening words. Measured on the day's recordings, starting a
        fresh detector at the instant somebody began "北京今天的最高气温是26度"
        transcribed "天，天气的最高气温是26度" — calibration and the start window
        between them ate the first 0.7 seconds, and the pre-roll only reaches
        back 0.3.

        `seed` is what was already heard; `floor` is the room's level to judge
        the end of the sentence against. The room measured while the robot was
        speaking is not it — the echo canceller pulls the whole microphone down
        during playback — so without one the configured floor is used.
        """
        self.phase = Phase.SPEAKING
        self.noise_rms = max(floor or 0.0, self.settings.floor_rms)
        seed = np.asarray(seed, dtype=np.float32)
        self._kept = [seed] if seed.size else []
        self._speech_ms = 1000.0 * seed.size / self.sample_rate
        self._quiet_ms = 0.0
        if seed.size:
            self.peak_rms = max(self.peak_rms, float(np.sqrt(np.mean(seed ** 2))))

    def _recent_pre_roll(self) -> list[np.ndarray]:
        """The frames just before the decision, newest-last."""
        wanted_ms = self.settings.pre_roll_ms
        kept: list[np.ndarray] = []
        total = 0.0
        for frame in reversed(self._pre_roll):
            kept.append(frame)
            total += 1000.0 * frame.size / self.sample_rate
            if total >= wanted_ms:
                break
        kept.reverse()
        return kept

    def result(self) -> Result:
        audio = (
            np.concatenate(self._kept) if self._kept
            else np.zeros(0, dtype=np.float32)
        )
        return Result(
            audio=audio,
            heard_speech=bool(self._kept),
            speech_seconds=audio.size / self.sample_rate,
            waited_seconds=self._waited_ms / 1000.0,
            noise_rms=self.noise_rms,
            peak_rms=self.peak_rms,
            threshold=self.threshold,
            truncated=self.truncated,
        )
