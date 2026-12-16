"""Interrupting: the robot stops talking when you start.

Built on a measurement rather than a belief. The manual used to say the
microphone was suppressed while the robot spoke; on 2026-09-14 it was measured
and it is not. The array's echo canceller removes the robot's own voice:

    robot speaking alone (volume 82)      max RMS 0.028, longest run above 0.02: 60 ms
    person over it, 1 m, normal voice     p90 0.07–0.21, recognised 3/3
    person over it, from the side         recognised 2/2
    person over it, soft voice            detected 2/2, recognised 0/2
    music playing, nobody talking         longest run above 0.02: 150 ms

So a plain level rule separates them — most of a 400 ms window above 0.02 —
and it is the same shape as the endpointer's start rule. What it cannot do is
recognise a soft voice over the robot: the echo canceller pulls the whole
microphone down during playback. Hence the design: detect, stop, then listen.
The words overlapped with the robot are not transcribed on their own; the
recording simply carries on, clean, once the robot has stopped.

The user's own observation settles the trade-off between missing an
interruption and inventing one. People interrupting each other often try two
or three times, so a missed first attempt is ordinary; a robot that stops
mid-sentence for no reason is not. The defaults lean towards not triggering.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .streaming import speakable

logger = logging.getLogger("reachy_claw.agent.barge_in")

TARGET_RATE = 16000
FRAME_S = 0.03
#: Wait before draining the local buffer, as AudioSource does.
SETTLE_S = 0.05

#: How many new characters confirm an interruption for a recogniser that has
#: been listening to the whole reply. One is not enough, and the difference is
#: the whole fix: feeding the local model continuously cut what it invents out
#: of the robot's own voice from a word every four seconds of nomination to a
#: single character in 69 seconds — but a nomination is pending for about
#: two-thirds of a reply in a loud room, so that one character still landed
#: inside one. Measured on the same three recordings: at one character, one
#: false stop in 22 nominations; at two, none. A person interrupting says
#: more than one syllable, and the user's rule is that a missed interruption
#: is ordinary because people try again. Cloud recognisers keep the old
#: threshold of one: it was verified with a real person on 2026-09-16 and
#: invents nothing here, so there is nothing to trade away.
CONTINUOUS_CONFIRM_CHARS = 2


@dataclass(frozen=True, slots=True)
class BargeInSettings:
    #: Level a voice has to clear. 0.02 is where the robot's own voice never
    #: stayed and a person talking over it always did.
    bar_rms: float = 0.02
    #: Most of this window has to be above the bar.
    window_ms: int = 400
    fraction: float = 0.45
    #: Ignored at the start of playback, while the echo canceller has not yet
    #: heard any of the robot's voice to cancel.
    grace_ms: int = 300
    #: How much of what came before the decision is handed on, so the first
    #: words survive. The rule needs ~180-400 ms of a voice to fire.
    seed_ms: int = 800
    #: With a recogniser that streams, how long a level trigger has to produce
    #: a word before it is written off as the room. See SpeechWatch.
    confirm_ms: int = 2000


@dataclass(slots=True)
class Interruption:
    #: What was heard up to the decision, at 16 kHz mono, to be carried on.
    seed: np.ndarray
    #: Seconds from the start of watching to the decision.
    after_s: float


def wants_the_whole_watch(asr) -> bool:
    """Whether this recogniser should hear the robot's whole reply.

    Two ways to use a recogniser here, and which one is right turns out to
    depend on the recogniser rather than on taste.

    The cloud one is opened when the level rule nominates, and fed 800ms of
    what came before plus whatever follows. That keeps a metered service off
    the meter for the 95% of a reply nobody talks over. Measured on the robot
    on 2026-09-19, three replies with nobody in the room: 21 nominations,
    every one dismissed for having no words. It does not mind the fragment.

    The local one does. The same three replies, recorded and fed back both
    ways: continuously, the streaming model produced one character in 69
    seconds; fed a fragment starting at a loud moment, one nomination in
    twenty produced a word — and live it stopped the robot in two rounds out
    of three, on 「怎么」 and 「这不」, neither of which the robot had said. A
    model given a fragment that begins mid-sound assembles a syllable out of
    it; given the sound from the start, it does not.

    So a recogniser that is cheap to run continuously says so, and then the
    level rule nominates against what it had already heard rather than
    against silence. `sherpa` sets it; the cloud providers do not, because
    for them this would mean uploading every reply the robot makes.
    """
    return bool(getattr(asr, "continuous_barge_in", False))


class SpeechWatch:
    """Listens while the robot speaks, and says when somebody started talking.

    On a decision it leaves the recording **open**: the listen that follows
    carries on from it. When it ends without one — the robot finished, or the
    watch was cancelled — it closes the recording itself.
    """

    def __init__(self, backend, settings: BargeInSettings | None = None,
                 *, asr=None, poll_interval_s: float = 0.004) -> None:
        self._backend = backend
        self.settings = settings or BargeInSettings()
        #: A recogniser that streams, or None for the level rule alone.
        #:
        #: The level rule cannot tell a voice from a loud room. On the robot on
        #: 2026-09-15, with steady noise outside, it stopped all four replies
        #: at once. The recogniser can: it returned every sentence said to the
        #: robot and nothing for the noise. So when it is there, the level only
        #: nominates, and the first recognised word decides — about half a
        #: second later, which the user judged worth it: people interrupting
        #: try two or three times anyway, a robot stopping for nothing does not
        #: get forgiven.
        self._asr = asr
        self._poll_interval_s = poll_interval_s
        self.frames = 0
        self.peak_rms = 0.0
        #: Level triggers the recogniser found no words in.
        self.dismissed = 0
        #: Frames past the grace period that cleared the bar.
        self.loud_frames = 0
        #: How long the words took to confirm the level's nomination — the
        #: part of "they spoke, it stopped" that is ours. None until one does.
        self.confirmed_after_s: float | None = None
        #: Whether this recogniser is fed the whole watch or only a nomination.
        #: See `wants_the_whole_watch`.
        self._continuous = wants_the_whole_watch(asr)

    async def run(self) -> Interruption:
        """Returns on an interruption. Otherwise runs until cancelled."""
        from ..audio.source import AudioSource

        rate, channels = await self._backend.audio_input_format()
        s = self.settings
        frame_samples = int(TARGET_RATE * FRAME_S)
        window = max(1, round(s.window_ms / (FRAME_S * 1000)))
        grace = round(s.grace_ms / (FRAME_S * 1000))
        loud: deque[bool] = deque(maxlen=window)
        history: deque[np.ndarray] = deque(maxlen=max(1, round(s.seed_ms / (FRAME_S * 1000))))
        pending = np.zeros(0, dtype=np.float32)
        started = time.perf_counter()
        handed_over = False
        #: While a level trigger waits for a word: the stream, when it began,
        #: and everything heard since, to be handed on with the seed.
        #: With a recogniser that takes the whole watch the stream is opened
        #: here instead, on the first frame, and `nominated` is what says a
        #: level trigger is waiting on it.
        live = None
        nominated = False
        nominated_at = 0.0
        #: What the recogniser had already said when the level nominated. Only
        #: what arrives after that is somebody talking; anything already there
        #: is the robot's own voice, which it has been listening to all along.
        baseline = ""
        #: Audio fed to the recogniser by the time the level nominated; new
        #: words only count once the decoder has caught up with it.
        fed_at_nomination = 0.0
        since: list[np.ndarray] = []
        seed: list[np.ndarray] = []

        await self._backend.clear_input_buffer()
        await self._backend.start_recording()
        try:
            # The same two steps every other recording takes, and this one did
            # not: the daemon's buffer is cleared above, but the SDK keeps its
            # own ~10 s backlog on this machine, and the watcher was judging
            # that. Found on the robot in a room with steady noise outside:
            # every reply was "interrupted" 0.06 s after it began — less than
            # the grace period, which is only possible on audio that was
            # already sitting there.
            await asyncio.sleep(SETTLE_S)
            await AudioSource(self._backend)._drain_local_buffer()
            started = time.perf_counter()
            if self._continuous and self._asr is not None:
                from ..audio.listen import _LiveTranscription

                live = _LiveTranscription(self._asr)
            while True:
                chunk = await self._backend.get_audio_chunk()
                if chunk is None:
                    await asyncio.sleep(self._poll_interval_s)
                    continue
                mono = AudioSource._downmix(np.asarray(chunk, dtype=np.float32).reshape(-1), channels)
                if rate != TARGET_RATE:
                    mono = AudioSource._resample(mono, rate, TARGET_RATE)
                pending = np.concatenate([pending, mono])
                while pending.size >= frame_samples:
                    frame, pending = pending[:frame_samples], pending[frame_samples:]
                    self.frames += 1
                    history.append(frame)
                    rms = float(np.sqrt(np.mean(frame ** 2)))
                    self.peak_rms = max(self.peak_rms, rms)
                    if self._continuous and live is not None:
                        # From the very first frame, grace included: what this
                        # recogniser needs is the robot's voice from its
                        # beginning, not a fragment cut out of the middle.
                        live.tap(frame)
                    # Both counts: frames alone can race through a backlog in
                    # no time, the clock alone knows nothing about the audio.
                    if self.frames <= grace or \
                            time.perf_counter() - started < s.grace_ms / 1000:
                        continue
                    if nominated and live is not None:
                        since.append(frame)
                        if not self._continuous:
                            live.tap(frame)
                        heard = live.text or ""
                        # Decoding runs on its own thread and falls behind
                        # while the machine is busy. Text appearing now may
                        # have been made from audio fed before the room got
                        # loud — on the robot that showed up as replies
                        # stopping 1.4-1.9s in, confirmed by 「这是从过」,
                        # which nobody had said. Until the decoder has
                        # reached the moment of the nomination, whatever it
                        # says is still part of what was already there.
                        decoded = live.decoded_s
                        if self._continuous and decoded is not None \
                                and decoded < fed_at_nomination:
                            baseline = heard
                            heard = ""
                        # New words, not words. With the whole watch fed in,
                        # whatever the recogniser had already made of the
                        # robot's own voice is there before anybody speaks;
                        # only what arrives after the level nominated is
                        # somebody. With a fragment there is nothing before,
                        # so `baseline` is empty and this reads the same.
                        enough = CONTINUOUS_CONFIRM_CHARS if self._continuous else 1
                        if live.failed is not None:
                            raise RuntimeError("interruption recogniser failed") from live.failed
                        if (speakable(heard)
                                and len(heard) - len(baseline) >= enough):
                            handed_over = True
                            now = time.perf_counter()
                            after = now - started
                            # Two numbers, because they answer different
                            # questions: the first is when in the reply they
                            # spoke, which is up to them; the second is how
                            # long the robot kept talking after they did,
                            # which is the only part the Bridge decides.
                            self.confirmed_after_s = now - nominated_at
                            logger.info(
                                "barge-in after %.2fs, confirmed %.2fs after the "
                                "level nominated, %d characters",
                                after, self.confirmed_after_s, len(heard),
                            )
                            await live.abort()
                            return Interruption(seed=np.concatenate(seed + since),
                                                after_s=after)
                        if time.perf_counter() - nominated_at > s.confirm_ms / 1000:
                            self.dismissed += 1
                            logger.info("loud for a moment but no words; not stopping")
                            if self._continuous:
                                # The stream stays open: closing it would put
                                # the next nomination back on a fragment.
                                nominated, since = False, []
                            else:
                                await live.abort()
                                live, nominated, since = None, False, []
                            loud.clear()
                        continue
                    loud.append(rms >= s.bar_rms)
                    self.loud_frames += rms >= s.bar_rms
                    if len(loud) == window and sum(loud) >= s.fraction * window:
                        seed = list(history)
                        if self._asr is None:
                            handed_over = True
                            after = time.perf_counter() - started
                            logger.info("barge-in after %.2fs (peak %.4f)", after, self.peak_rms)
                            return Interruption(seed=np.concatenate(seed), after_s=after)
                        if not self._continuous:
                            from ..audio.listen import _LiveTranscription

                            live = _LiveTranscription(self._asr)
                            for earlier in seed:
                                live.tap(earlier)
                        baseline = (live.text or "") if live is not None else ""
                        fed_at_nomination = live.fed_s if live is not None else 0.0
                        nominated = True
                        nominated_at = time.perf_counter()
                        since = []
        finally:
            if live is not None and not handed_over:
                await live.abort()
            if not handed_over:
                # What a missed interruption needs to be diagnosed: was the
                # voice ever loud enough, and for how much of the time.
                logger.info(
                    "watched %.1fs without stopping: peak %.4f, %d of %d frames over %.3f, "
                    "%d dismissed for no words",
                    time.perf_counter() - started, self.peak_rms, self.loud_frames,
                    max(0, self.frames - grace), s.bar_rms, self.dismissed,
                )
                try:
                    await self._backend.stop_recording()
                except Exception:
                    logger.debug("stop_recording after watching", exc_info=True)


def heard_part(text: str, spoken_s: float, chars_per_s: float) -> str:
    """The part of a sentence a listener actually heard before it was cut off.

    Kept in the conversation's history instead of the whole reply, so the next
    answer does not assume the person heard what they talked over. An
    estimate from time and speaking rate: measured, this voice says about 4.4
    characters a second at speed 0.9, punctuation not counted.
    """
    budget = max(0.0, spoken_s) * chars_per_s
    out, counted = [], 0.0
    for ch in text:
        if counted >= budget:
            break
        out.append(ch)
        if ch not in "，。？！、,.?!；;：: ":
            counted += 1
    kept = "".join(out).rstrip("，。？！、,.?!；;：: ")
    return f"{kept}……" if len(kept) < len(text.rstrip("。？！.?!")) else text


def chars_per_second(speed: float) -> float:
    """Measured at 4.4 per second at speed 0.9; the rate scales with the setting."""
    return 4.4 * max(0.3, float(speed or 1.0)) / 0.9
