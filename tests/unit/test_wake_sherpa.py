"""The Chinese wake word engine, against the model that ships with it."""

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from reachy_claw.wake.base import WakeWordDetector
from reachy_claw.wake.sherpa_engine import (
    DEFAULT_KEYWORDS, MODEL_DIR, KeywordError, SherpaKeywordDetector,
    parse_keywords, vocabulary,
)

CLIPS = Path(__file__).parent.parent / "fixtures" / "wake"


def _clip(name: str) -> np.ndarray:
    with wave.open(str(CLIPS / f"{name}.wav")) as handle:
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)


def _heard(detector, samples) -> list[str]:
    step = detector.frame_samples
    found = []
    for i in range(0, len(samples) - step + 1, step):
        detection = detector.feed(samples[i:i + step])
        if detection is not None:
            found.append(detection.phrase)
    return found


@pytest.fixture(scope="module")
def detector():
    return SherpaKeywordDetector()


def test_it_satisfies_the_detector_protocol(detector):
    assert isinstance(detector, WakeWordDetector)
    assert detector.sample_rate == 16000
    assert detector.frame_samples == 1600


@pytest.mark.parametrize("clip, phrase", [
    ("nihao_xiaozhi", "你好小智"),
    ("xiaozhi_tongxue", "小智同学"),
    ("hello_xiaozhi", "hello小智"),
])
def test_each_phrase_wakes_it_by_name(detector, clip, phrase):
    detector.reset()
    assert _heard(detector, _clip(clip)) == [phrase]


@pytest.mark.parametrize("clip", ["nihao_xiaozhang", "tongxuemen_hao"])
def test_a_phrase_that_only_sounds_close_does_not(detector, clip):
    detector.reset()
    assert _heard(detector, _clip(clip)) == []


def test_silence_wakes_nothing(detector):
    detector.reset()
    assert _heard(detector, np.zeros(16000 * 5, dtype=np.int16)) == []


def test_one_utterance_is_reported_once(detector):
    """The same phrase twice inside the refractory period is one wake."""
    detector.reset()
    twice = np.concatenate([_clip("nihao_xiaozhi"), _clip("nihao_xiaozhi")])
    assert _heard(detector, twice) == ["你好小智"]


def test_the_shipped_model_is_complete():
    for name in ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"):
        assert (MODEL_DIR / name).stat().st_size > 0, name


def test_the_default_keywords_are_all_in_the_vocabulary():
    assert [k.label for k in parse_keywords(DEFAULT_KEYWORDS, vocabulary())] == [
        "你好小智", "小智同学", "hello小智",
    ]


def test_an_unknown_token_is_an_error_not_a_crash():
    """The native library aborts the whole process on a token it does not have
    — exit code 255, confirmed with this model by bypassing the check. In the
    console that would be a typo in a setting taking down the robot's only
    server, so the check has to happen before the library sees the keyword.

    (The first version of this test used the neutral-tone "ue", which the old
    model lacks. This model has it, so validation rightly let it through, the
    test passed nothing, and the assertion caught that.)

    Run in a child process: if validation ever stops catching it, the abort
    kills the child and this test fails, instead of killing the test run."""
    code = (
        "from reachy_claw.wake.sherpa_engine import SherpaKeywordDetector, KeywordError\n"
        "try:\n"
        "    SherpaKeywordDetector(['x iǎo zzz @坏的'])\n"
        "except KeywordError as exc:\n"
        "    print('caught', exc)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=60, cwd=Path(__file__).parent.parent.parent / "src")
    assert done.returncode == 0, f"the process died: {done.stderr[-300:]}"
    assert "caught" in done.stdout and "zzz" in done.stdout


@pytest.mark.parametrize("line, fragment", [
    ("x iǎo zh ì", "@"),
    ("x iǎo zh ì @", "名字"),
    ("x iǎo zh ì @小 智", "空格"),
    ("@小智", "发音"),
    ("x iǎo zh ì :abc @小智", "数值"),
])
def test_malformed_keywords_say_what_is_wrong(line, fragment):
    with pytest.raises(KeywordError) as caught:
        parse_keywords([line], vocabulary())
    assert fragment in str(caught.value)


def test_per_keyword_boost_and_threshold_survive_the_round_trip():
    [keyword] = parse_keywords(["x iǎo zh ì t óng x ué :2.0 #0.15 @小智同学"], vocabulary())
    assert keyword.boost == 2.0 and keyword.threshold == 0.15
    assert keyword.line() == "x iǎo zh ì t óng x ué :2.0 #0.15 @小智同学"


def test_no_keywords_is_refused():
    with pytest.raises(KeywordError):
        parse_keywords(["", "  "], vocabulary())
