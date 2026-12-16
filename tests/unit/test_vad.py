"""Endpointing: when somebody started and when they stopped."""

import numpy as np
import pytest

from reachy_claw.audio.vad import Phase, Settings, SpeechDetector

RATE = 16000
FRAME = 1600            # 100ms


def frames(detector: SpeechDetector, amplitude: float, count: int,
           seed: int = 0) -> Phase:
    rng = np.random.default_rng(seed)
    phase = detector.phase
    for _ in range(count):
        phase = detector.feed(
            (rng.standard_normal(FRAME) * amplitude).astype(np.float32)
        )
    return phase


#: Levels measured through this robot's microphone: a quiet office reads
#: 0.007 to 0.022 rms, and speech from across the desk peaks around 0.2.
ROOM = 0.008
VOICE = 0.2


def detector(**kw) -> SpeechDetector:
    settings = Settings(calibrate_ms=300, start_ms=250, silence_ms=700,
                        pre_roll_ms=300, **kw)
    return SpeechDetector(sample_rate=RATE, settings=settings)


def test_a_pause_inside_a_sentence_does_not_end_the_turn():
    """People pause inside sentences. Ending on the first quiet frame makes
    three turns out of one, each reaching the model without the rest."""
    d = detector()
    frames(d, ROOM, 6)
    assert frames(d, VOICE, 8) is Phase.SPEAKING
    assert frames(d, ROOM, 3) is Phase.SPEAKING, "a 300ms pause is a pause"
    assert frames(d, VOICE, 4) is Phase.SPEAKING
    assert frames(d, ROOM, 10) is Phase.DONE


def test_the_first_syllable_survives():
    """Speech is detected a few frames after it starts. Without the frames
    before the decision, 「你好」 reaches the recogniser as 「好」."""
    d = detector()
    frames(d, ROOM, 6)
    frames(d, VOICE, 4)
    frames(d, ROOM, 10)

    kept = d.result()
    # 300ms of pre-roll plus the speech itself, not the speech alone.
    assert kept.speech_seconds > 0.3 + 0.2


def test_the_threshold_follows_the_room():
    """An absolute threshold is a promise about a room, and this one has been
    measured at 0.007 and at 0.022 within an hour."""
    quiet = detector()
    frames(quiet, ROOM, 8)

    noisy = detector()
    frames(noisy, 0.05, 8)

    assert noisy.threshold > quiet.threshold
    assert frames(noisy, 0.05, 6) is Phase.WAITING, "ordinary for a loud room"


def test_the_floor_cannot_be_raised_above_a_voice():
    """A voice arriving during the first moment of a turn must not set a bar
    it then fails to clear. On hardware it did: the speech was measured as the
    room, the bar landed at 0.37, and nothing was heard for the whole turn."""
    d = detector()
    frames(d, VOICE, 10)                # somebody is already talking

    assert d.threshold <= 0.06 * 3 + 1e-9
    assert frames(d, VOICE, 6) is Phase.SPEAKING, "it can still hear them"


def test_the_floor_falls_back_when_the_room_goes_quiet():
    """A one-shot calibration is a bet on the first moment of the turn. The
    floor is only re-measured while waiting — once somebody is speaking it no
    longer matters what the room was."""
    # A start threshold nothing can reach: loud, but never enough to trigger,
    # which is the only way to watch the floor move while the room is loud.
    d = SpeechDetector(sample_rate=RATE, settings=Settings(
        calibrate_ms=300, start_ms=100_000, silence_ms=700, pre_roll_ms=300,
    ))
    frames(d, VOICE, 6)
    assert d.phase is Phase.WAITING
    high = d.noise_rms

    frames(d, ROOM, 25)
    assert d.noise_rms < high / 2


def test_a_single_bang_does_not_deafen_it():
    """A low percentile, not a mean: one slammed door would otherwise set the
    bar above a voice."""
    d = detector()
    rng = np.random.default_rng(1)
    for i in range(10):
        amplitude = 0.5 if i == 2 else ROOM
        d.feed((rng.standard_normal(FRAME) * amplitude).astype(np.float32))

    assert d.threshold < VOICE, f"the bar landed at {d.threshold}"


def test_nobody_speaking_gives_up_rather_than_waiting_for_ever():
    d = detector(max_wait_s=1.0)
    assert frames(d, ROOM, 30) is Phase.DONE

    outcome = d.result()
    assert outcome.heard_speech is False
    assert outcome.audio.size == 0


def test_somebody_who_never_stops_is_stopped():
    d = detector(max_speech_s=1.0)
    frames(d, ROOM, 6)
    assert frames(d, VOICE, 40) is Phase.DONE

    outcome = d.result()
    assert outcome.truncated is True
    assert outcome.heard_speech is True


def test_an_empty_frame_changes_nothing():
    d = detector()
    before = d.phase
    assert d.feed(np.zeros(0, dtype=np.float32)) is before


def test_the_configured_floor_and_ceiling_reach_the_detector():
    """A setting the page can change and the detector never reads is worse
    than no setting: it is a knob that visibly does nothing. Three of these
    have already shipped in this project (sing_style, sing_speed,
    sing_intensity), so the plumbing gets a test rather than a reading."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    config = Config()
    config.audio.vad_floor_rms = 0.077
    config.audio.vad_ceiling_rms = 0.088
    controller = ReachyController(config, FakeBackend())

    settings = controller._endpoint(5.0)
    assert settings is not None
    assert settings.floor_rms == 0.077
    assert settings.ceiling_rms == 0.088


def test_a_noisy_start_does_not_end_a_quieter_sentence_early():
    """Reported on the robot: "room 0.04962, bar 0.06000", and a long sentence
    ended after its first words. The room had been measured while the robot's
    own 我在 and servos were still in the air; the bar went to its ceiling, and
    speech quieter than that read as silence mid-sentence. Replayed on a
    recorded voice at 0.6 of its level, the old rule ended at 1.8 s of 7.7."""
    import numpy as np

    rng = np.random.default_rng(1)
    rate, frame = 16000, 320

    def noise(seconds, rms):
        return (rng.standard_normal(int(seconds * rate)) * rms).astype(np.float32)

    def syllables(seconds):
        # Speech is not level: a stressed syllable, then three softer ones
        # that sit under a raised bar, with short gaps between words. The
        # soft run lasts ~900 ms — longer than the 700 ms end rule.
        out, amplitudes, i = [], (0.12, 0.035, 0.03, 0.035), 0
        while sum(map(len, out)) < seconds * rate:
            amp = amplitudes[i % len(amplitudes)]
            out.append((np.sin(np.arange(int(0.18 * rate)) * 0.09) * amp).astype(np.float32))
            out.append(noise(0.12, 0.002))
            i += 1
        return np.concatenate(out)

    audio = np.concatenate([noise(0.7, 0.05), syllables(6.0), noise(2.0, 0.0012)])

    def ended_at(settings):
        detector = SpeechDetector(rate, settings)
        for i in range(0, len(audio) - frame + 1, frame):
            if detector.feed(audio[i:i + frame]) is Phase.DONE:
                return i / rate
        return len(audio) / rate

    assert ended_at(Settings(end_warmup_ms=10**9)) < 3.0, "the scenario no longer reproduces the fault"
    assert ended_at(Settings()) >= 6.7, "the sentence was cut before it ended"


def test_a_steadily_loud_room_still_ends_the_sentence():
    """The bar only moves down within an utterance, and a room that stays
    loud keeps it high: the sentence still ends when the voice stops."""
    import numpy as np

    rng = np.random.default_rng(2)
    rate, frame = 16000, 320
    room = lambda s: (rng.standard_normal(int(s * rate)) * 0.03).astype(np.float32)
    voice = (np.sin(np.arange(int(3.0 * rate)) * 0.09) * 0.25).astype(np.float32)
    audio = np.concatenate([room(0.7), voice + room(3.0), room(4.0)])
    detector = SpeechDetector(rate, Settings())
    for i in range(0, len(audio) - frame + 1, frame):
        if detector.feed(audio[i:i + frame]) is Phase.DONE:
            break
    assert detector.phase is Phase.DONE
    assert detector.result().speech_seconds < 5.0
