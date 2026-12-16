"""The run log: one row per turn, in its own file."""

import time

import pytest

from reachy_claw.agent.base import Timing, Turn
from reachy_claw.store.runs import RunLog


def _turn(heard="你好", said="你也好", **timing) -> Turn:
    return Turn(heard=heard, said=said, timing=Timing(**timing), at=time.time())


def test_a_turn_comes_back_with_its_segments(tmp_path):
    log = RunLog(tmp_path / "runs.db")
    log.record(_turn(asr_ms=300, brain_ms=1200, tts_ms=500), "direct:doubao", keep_text=True)

    row = log.recent()[0]
    assert row["heard"] == "你好" and row["said"] == "你也好"
    assert (row["asr_ms"], row["brain_ms"], row["tts_ms"]) == (300, 1200, 500)
    assert row["slowest"] == "brain"
    assert row["brain"] == "direct:doubao"


def test_the_log_never_costs_a_turn(tmp_path):
    """A robot that stops talking because its diary is full would be a worse
    bug than the one the diary exists to solve."""
    log = RunLog(tmp_path / "runs.db")
    log.close()                     # the connection is gone; every write fails

    log.record(_turn())             # must not raise
    log.record(_turn())
    assert log.failed == 2 and log.written == 0


def test_turning_off_transcripts_keeps_the_timings_and_drops_the_words(tmp_path):
    """For a robot left in a public place: how long each turn took, and none
    of what was said."""
    log = RunLog(tmp_path / "runs.db")
    log.record(_turn("我的手机号是一三八", "记住了", asr_ms=300, brain_ms=900),
               keep_text=False)

    row = log.recent()[0]
    assert "一三八" not in row["heard"]
    assert row["heard"] == "（9 字）"
    assert row["asr_ms"] == 300 and row["brain_ms"] == 900


def test_the_summary_names_the_segment_that_ate_the_afternoon(tmp_path):
    log = RunLog(tmp_path / "runs.db")
    for _ in range(5):
        log.record(_turn(asr_ms=200, brain_ms=2500, tts_ms=400))
    for _ in range(2):
        log.record(_turn(asr_ms=200, brain_ms=300, tts_ms=400))

    summary = log.summary()
    assert summary["turns"] == 7
    assert summary["slowest"] == "brain"
    # The median, not the mean: two fast turns should not erase five slow ones.
    assert summary["brain_ms"] == 2500


def test_a_window_only_covers_its_window(tmp_path):
    """"Was it slow this morning" is a question about a time range."""
    log = RunLog(tmp_path / "runs.db")
    old = Turn(heard="旧", said="旧", timing=Timing(brain_ms=9000),
               at=time.time() - 86400)
    log.record(old)
    log.record(_turn(brain_ms=100))

    assert log.summary()["turns"] == 2
    recent = log.summary(since=time.time() - 3600)
    assert recent["turns"] == 1 and recent["brain_ms"] == 100


def test_each_conversation_gets_its_own_id(tmp_path):
    log = RunLog(tmp_path / "runs.db")
    log.record(_turn())
    first = log.session
    log.start_session()
    log.record(_turn())

    sessions = {row["session"] for row in log.recent()}
    assert len(sessions) == 2 and first in sessions


def test_an_empty_log_says_so_rather_than_dividing_by_zero(tmp_path):
    assert RunLog(tmp_path / "runs.db").summary() == {"turns": 0}


def test_a_turn_with_no_timing_is_still_recorded(tmp_path):
    """A turn that was never timed is still a turn that happened."""
    log = RunLog(tmp_path / "runs.db")
    log.record(Turn(heard="喂", said="在", at=time.time()), keep_text=True)

    row = log.recent()[0]
    assert row["heard"] == "喂" and row["asr_ms"] is None and row["slowest"] == ""


def test_one_long_song_does_not_become_the_thing_to_fix(tmp_path):
    """Caught in its own output: the summary printed "工具 0ms ← 最耗时".

    Nonsense on its face, and worse than nonsense underneath — the flag came
    from the sum, where one 65-second song beat everything, while the number
    beside it was the median, which was zero because two turns in three used
    no tool at all. A song is *supposed* to take a minute, so pointing at it
    sends somebody to fix the one segment that is working.
    """
    log = RunLog(tmp_path / "runs.db")
    log.record(_turn(asr_ms=2121, brain_ms=2101, tool_ms=65643, tts_ms=363))
    log.record(_turn(asr_ms=1671, brain_ms=987, tts_ms=578))
    log.record(_turn(asr_ms=1527, brain_ms=985, tts_ms=334))

    summary = log.summary()
    assert summary["slowest"] == "asr", "the song was flagged as the problem"
    assert summary["tool_ms"] == 0
    # And the song is still visible, rather than hidden by the fix.
    assert summary["totals"]["tool_ms"] == 65643
