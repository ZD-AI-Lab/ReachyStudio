"""Local recognition: streamed while talking, refined once they stop.

The models are 700MB and are not in git, so everything here runs against a
stand-in recogniser with sherpa's shape. What is being tested is the part that
is ours: that `feed` never waits, that text and `changed_at` move while
somebody is still talking — the two things the endpointer and barge-in read —
and that the second pass can be slow, broken or empty without costing the turn
its answer.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest

from reachy_claw.audio.asr import sherpa as local
from reachy_claw.core.config import Config
from reachy_claw.mcp.server import build_asr


class _OnlineStream:
    def __init__(self) -> None:
        self.heard = np.zeros(0, dtype=np.float32)
        self.ended = False

    def accept_waveform(self, rate, samples):
        assert rate == local.SAMPLE_RATE
        self.heard = np.concatenate([self.heard, np.asarray(samples)])

    def input_finished(self):
        self.ended = True


class FakeStreaming:
    """Answers with one character per 0.1s of audio it has been given."""

    def __init__(self, *, delay: float = 0.0, fails: bool = False) -> None:
        self.delay, self.fails = delay, fails
        self.streams: list[_OnlineStream] = []

    def create_stream(self):
        if self.fails:
            raise RuntimeError("model is broken")
        stream = _OnlineStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream):
        return False

    def decode_stream(self, stream):
        if self.delay:
            time.sleep(self.delay)

    def get_result(self, stream):
        # Only audio loud enough to be a voice produces characters, as on the
        # real model: that is why a tail of silence can be appended without
        # inventing words, and why a room's hum yields nothing.
        loud = int(np.count_nonzero(np.abs(stream.heard) > 0.05))
        return "字" * int(loud / (local.SAMPLE_RATE * 0.1))


class _OfflineResult:
    def __init__(self, text):
        self.text = text


class _OfflineStream:
    def __init__(self):
        self.heard = np.zeros(0, dtype=np.float32)
        self.result = _OfflineResult("")

    def accept_waveform(self, rate, samples):
        self.heard = np.concatenate([self.heard, np.asarray(samples)])


class FakeOffline:
    def __init__(self, *, text: str = "精修过的整句", delay: float = 0.0,
                 fails: bool = False) -> None:
        self.text, self.delay, self.fails = text, delay, fails
        self.streams: list[_OfflineStream] = []

    def create_stream(self):
        self.streams.append(_OfflineStream())
        return self.streams[-1]

    def decode_stream(self, stream):
        if self.delay:
            time.sleep(self.delay)
        if self.fails:
            raise RuntimeError("refinement is broken")
        stream.result = _OfflineResult(self.text)


def _models(tmp_path, *, offline: bool = True):
    """Directories shaped like the real releases, empty files inside."""
    streaming = tmp_path / "streaming-paraformer"
    streaming.mkdir()
    for name in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt"):
        (streaming / name).touch()
    if not offline:
        return streaming, None
    refine = tmp_path / "sensevoice-2025"
    refine.mkdir()
    for name in ("model.int8.onnx", "tokens.txt"):
        (refine / name).touch()
    return streaming, refine


def _asr(tmp_path, monkeypatch, *, streaming=None, offline=None, refine_ms=300):
    streaming_dir, refine_dir = _models(tmp_path, offline=offline is not None)
    engine = streaming or FakeStreaming()
    monkeypatch.setattr(local, "_build_streaming", lambda *a, **k: engine)
    monkeypatch.setattr(local, "_build_offline", lambda *a, **k: offline)
    asr = local.SherpaASR(
        str(streaming_dir),
        str(refine_dir) if refine_dir else "off",
        refine_ms=refine_ms,
        # What these check is which of the two passes is answered with. The
        # marks go on afterwards and would turn every expected string into a
        # string plus a full stop, which tests the punctuation model instead.
        punct_model="off",
    )
    return asr, engine


def _speech(seconds: float) -> np.ndarray:
    return np.full(int(local.SAMPLE_RATE * seconds), 0.1, dtype=np.float32)


class TestWhileSomebodyIsTalking:
    async def test_words_and_their_timestamp_move_as_audio_arrives(
        self, tmp_path, monkeypatch
    ):
        """What `_WordsJudge` and barge-in read. Without both, a loud room
        never ends a turn and the robot never stops for an interruption."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline())
        stream = await asr.open_stream()

        stream.feed(_speech(0.3))
        await _until(lambda: stream.text == "字字字")
        first = stream.changed_at
        assert first is not None

        stream.feed(_speech(0.2))
        await _until(lambda: stream.text == "字字字字字")
        assert stream.changed_at > first
        await stream.abort()

    async def test_feeding_does_not_wait_for_the_decoder(
        self, tmp_path, monkeypatch
    ):
        """Decoding holds the GIL; the loop is also driving the head, the
        speaker and a model. `feed` queues and returns."""
        asr, _ = _asr(
            tmp_path, monkeypatch, streaming=FakeStreaming(delay=0.2), offline=None
        )
        stream = await asr.open_stream()

        started = time.perf_counter()
        for _ in range(5):
            stream.feed(_speech(0.1))
        assert time.perf_counter() - started < 0.1
        await stream.abort()

    async def test_the_recogniser_hears_exactly_what_was_fed_plus_its_tail(
        self, tmp_path, monkeypatch
    ):
        """The tail is silence, added so the model emits its last characters:
        measured on its own sample, 「是星」 without it and 「是星期」 with."""
        asr, engine = _asr(tmp_path, monkeypatch, offline=None)
        stream = await asr.open_stream()
        stream.feed(_speech(1.0))
        await asyncio.wait_for(stream.finish(), 5)

        heard = engine.streams[0]
        assert heard.ended
        expected = local.SAMPLE_RATE * (1.0 + local.TAIL_PAD_S)
        assert heard.heard.size == pytest.approx(expected, abs=10)


class TestTheSecondPass:
    async def test_the_refined_sentence_is_what_the_turn_answers_on(
        self, tmp_path, monkeypatch
    ):
        """Measured over 25 recordings: 38.1% character error streamed,
        13.6% refined."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline())
        stream = await asr.open_stream()
        stream.feed(_speech(0.5))
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "精修过的整句"
        assert transcript.duration_s == pytest.approx(0.5, abs=0.01)

    async def test_it_reads_the_whole_utterance_not_the_last_piece(
        self, tmp_path, monkeypatch
    ):
        refiner = FakeOffline()
        asr, _ = _asr(tmp_path, monkeypatch, offline=refiner)
        stream = await asr.open_stream()
        for _ in range(4):
            stream.feed(_speech(0.25))
        await asyncio.wait_for(stream.finish(), 5)
        heard = refiner.streams[0].heard
        lead = int(local.SAMPLE_RATE * local.HEAD_PAD_S)
        assert heard.size == local.SAMPLE_RATE + lead
        assert not heard[:lead].any(), "the second pass got no lead-in"

    async def test_the_second_pass_is_given_a_run_up(self, tmp_path, monkeypatch):
        """Without it, it drops the first character: measured on a person,
        「算了」 came back 「了」, 「这个」 came back 「个」 and 「昨天」 came back
        「天」, while the streaming model had all three right."""
        refiner = FakeOffline()
        asr, _ = _asr(tmp_path, monkeypatch, offline=refiner)
        await asr.transcribe(_speech(0.5), local.SAMPLE_RATE)
        heard = refiner.streams[0].heard
        lead = int(local.SAMPLE_RATE * local.HEAD_PAD_S)
        assert not heard[:lead].any()
        assert heard[lead:].any()

    async def test_a_late_refinement_does_not_hold_up_the_answer(
        self, tmp_path, monkeypatch
    ):
        """It sits between "they stopped talking" and "the robot answers".
        A worse transcript now beats a better one after the pause got long."""
        asr, _ = _asr(
            tmp_path, monkeypatch,
            offline=FakeOffline(delay=2.0), refine_ms=100,
        )
        stream = await asr.open_stream()
        stream.feed(_speech(0.4))
        started = time.perf_counter()
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "字字字字"
        assert time.perf_counter() - started < 1.0

    async def test_a_broken_refinement_still_answers(self, tmp_path, monkeypatch):
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(fails=True))
        stream = await asr.open_stream()
        stream.feed(_speech(0.3))
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "字字字"

    async def test_an_empty_refinement_keeps_the_streamed_words(
        self, tmp_path, monkeypatch
    ):
        """Silence from the second pass is not a decision that nobody spoke —
        the first pass already heard words, and dropping them would send the
        loop asking 「没听清」 about a sentence it had."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(text=""))
        stream = await asr.open_stream()
        stream.feed(_speech(0.3))
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "字字字"

    async def test_a_long_recording_is_not_sent_to_the_second_pass(
        self, tmp_path, monkeypatch
    ):
        """Measured on a 50s recording of a room with people talking: the
        offline model returned 29 characters where the streamed text had 51,
        losing the end rather than saying it could not. A turn is capped at
        20s, so this is the setting somebody raises later."""
        refiner = FakeOffline()
        asr, _ = _asr(tmp_path, monkeypatch, offline=refiner)
        stream = await asr.open_stream()
        stream.feed(_speech(30))            # measured: it loses words past ~25s
        transcript = await asyncio.wait_for(stream.finish(), 20)
        assert refiner.streams == []
        assert transcript.text.startswith("字字字")

    async def test_a_refinement_that_lost_half_the_words_is_not_used(
        self, tmp_path, monkeypatch
    ):
        """Better spelling is not worth fewer words. Streamed text stutters,
        so a little shorter is normal — a third shorter is content gone."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(text="两个字"))
        stream = await asr.open_stream()
        stream.feed(_speech(1.0))           # ten streamed characters
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "字" * 10

    async def test_a_slightly_shorter_refinement_is_still_the_better_answer(
        self, tmp_path, monkeypatch
    ):
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(text="精修八个字的句"))
        stream = await asr.open_stream()
        stream.feed(_speech(0.8))           # eight streamed characters
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "精修八个字的句"

    async def test_without_a_refiner_the_streamed_text_is_the_answer(
        self, tmp_path, monkeypatch
    ):
        asr, _ = _asr(tmp_path, monkeypatch, offline=None)
        assert not asr.refines
        stream = await asr.open_stream()
        stream.feed(_speech(0.2))
        transcript = await asyncio.wait_for(stream.finish(), 5)
        assert transcript.text == "字字"


class TestWhenItGoesWrong:
    async def test_a_model_that_cannot_run_is_reported_by_finish(
        self, tmp_path, monkeypatch
    ):
        """So the listener transcribes the recording it kept instead of
        answering an empty string — the recording is always kept."""
        asr, _ = _asr(
            tmp_path, monkeypatch, streaming=FakeStreaming(fails=True), offline=None
        )
        stream = await asr.open_stream()
        stream.feed(_speech(0.2))
        with pytest.raises(local.SherpaASRError):
            await asyncio.wait_for(stream.finish(), 5)

    async def test_aborting_stops_the_decoder(self, tmp_path, monkeypatch):
        """Barge-in opens and drops streams constantly; one that kept decoding
        would still be spending CPU during the next turn."""
        asr, engine = _asr(tmp_path, monkeypatch, offline=None)
        stream = await asr.open_stream()
        stream.feed(_speech(0.3))
        await asyncio.wait_for(stream.abort(), 5)
        assert not engine.streams[0].ended

    async def test_a_whole_recording_goes_through_the_refiner(
        self, tmp_path, monkeypatch
    ):
        """The path the fallback and the test button use."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline())
        transcript = await asr.transcribe(_speech(0.5), local.SAMPLE_RATE)
        assert transcript.text == "精修过的整句"

    async def test_audio_at_the_wrong_rate_is_refused(self, tmp_path, monkeypatch):
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline())
        with pytest.raises(ValueError, match="16000"):
            await asr.transcribe(_speech(0.5), 44100)


class TestFindingTheModels:
    def test_models_are_recognised_by_what_is_in_them(self, tmp_path):
        """By shape, not by folder name: the same model downloaded again under
        its full release name has to keep working."""
        streaming, refine = _models(tmp_path)
        assert local.find_models(tmp_path) == (streaming, refine)

    def test_a_directory_with_nothing_in_it_finds_nothing(self, tmp_path):
        assert local.find_models(tmp_path) == (None, None)
        assert local.find_models(tmp_path / "nowhere") == (None, None)

    def test_the_tested_pair_wins_when_several_would_do(self, tmp_path):
        streaming, refine = _models(tmp_path)
        other = tmp_path / "a-streaming-zipformer"
        other.mkdir()
        for name in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
            (other / name).touch()
        # Alphabetically first, and still not the one that was measured.
        assert local.find_models(tmp_path) == (streaming, refine)

    def test_a_missing_model_says_so_rather_than_failing_later(self, tmp_path):
        with pytest.raises(local.SherpaASRError, match="asr-models"):
            local.SherpaASR(str(tmp_path / "nowhere"), "off")


class TestProviderSelection:
    def test_local_recognition_can_be_chosen(self, tmp_path, monkeypatch):
        streaming, refine = _models(tmp_path)
        cfg = Config()
        cfg.audio.asr_provider = "sherpa"
        cfg.audio.sherpa_model = str(streaming)
        cfg.audio.sherpa_refine_model = str(refine)
        cfg.audio.asr_fallback = ""
        provider = build_asr(cfg)
        assert provider.name == "sherpa:streaming-paraformer+sensevoice-2025"
        assert hasattr(provider, "open_stream")

    def test_the_cloud_can_fall_back_to_it(self, tmp_path):
        streaming, refine = _models(tmp_path)
        cfg = Config()
        cfg.audio.asr_provider = "doubao"
        cfg.audio.doubao_asr_api_key = "k"
        cfg.audio.asr_fallback = "sherpa"
        cfg.audio.sherpa_model = str(streaming)
        cfg.audio.sherpa_refine_model = str(refine)
        assert "doubao-asr→sherpa:" in build_asr(cfg).name

    def test_a_machine_without_the_models_keeps_the_cloud(self, tmp_path):
        """The weights are not in git; a Mac that never downloaded them must
        not lose its ears over a fallback it cannot build."""
        cfg = Config()
        cfg.audio.asr_provider = "doubao"
        cfg.audio.doubao_asr_api_key = "k"
        cfg.audio.asr_fallback = "sherpa"
        cfg.audio.sherpa_model = str(tmp_path / "nowhere")
        assert build_asr(cfg).name == "doubao-asr"


@pytest.mark.skipif(
    not local.available(),
    reason="本地识别模型不在这台机器上（~/asr-models，不进 git）",
)
class TestAgainstTheRealModels:
    """The one thing a stand-in cannot check: that sherpa's API is the one
    this provider was written against. Skipped wherever the weights are not."""

    async def test_a_spoken_sentence_comes_back_streamed_then_refined(self):
        import wave

        # A generous deadline on purpose: what is being checked is that the
        # second pass runs and changes the answer, not how fast this machine
        # is while the rest of the suite has its threads busy.
        asr = local.SherpaASR(refine_ms=5000, punct_model="off")
        wavs = sorted((asr._path / "test_wavs").glob("*.wav"))
        if not wavs:
            pytest.skip("模型目录里没有样例录音")
        with wave.open(str(wavs[0])) as f:
            if f.getframerate() != local.SAMPLE_RATE:
                pytest.skip("样例录音不是 16kHz")
            audio = np.frombuffer(
                f.readframes(f.getnframes()), dtype=np.int16
            ).astype(np.float32) / 32768.0

        stream = await asr.open_stream()
        step = local.SAMPLE_RATE // 10
        for start in range(0, len(audio), step):
            stream.feed(audio[start:start + step])
        await _until(lambda: bool(stream.text), timeout=30)
        streamed = stream.text
        transcript = await asyncio.wait_for(stream.finish(), 30)
        await asr.aclose()

        assert streamed and transcript.text
        # The second pass is why this provider has two models in it.
        assert transcript.text != streamed
        assert stream.refined

    async def test_steady_noise_produces_no_words(self):
        """A recogniser that hears words in a room stops the robot for
        nobody — the one failure the user said not to trade away."""
        asr = local.SherpaASR(punct_model="off")
        rng = np.random.default_rng(20260919)
        noise = (rng.standard_normal(local.SAMPLE_RATE * 6) * 0.08).astype(np.float32)
        transcript = await asr.transcribe(noise, local.SAMPLE_RATE)
        await asr.aclose()
        assert transcript.text == ""


async def _until(condition, timeout: float = 5.0) -> None:
    """Wait for the worker thread to catch up, without wedging the suite."""
    deadline = time.perf_counter() + timeout
    while not condition():
        if time.perf_counter() > deadline:
            raise AssertionError("condition never became true")
        await asyncio.sleep(0.01)


class TestWeighingTheTwoPasses:
    """`choose_text` on its own: the rule both paths answer by."""

    def test_the_refined_text_is_the_answer(self):
        assert local.choose_text("流式的", "精修的句子") == "精修的句子"

    def test_a_syllable_found_in_flat_audio_is_the_room(self):
        """Measured on 202 seconds of this office's own noise: the streaming
        model found nothing and the offline one produced 「嗯」 or 「啊」.
        Answering the air conditioning is worse than asking again."""
        assert local.choose_text("", "嗯", burst=1.6) == ""

    def test_a_syllable_found_in_a_burst_is_somebody_being_brief(self):
        """The other half of the same case, and the reason length cannot
        decide it. A person answering 「对」 through the robot's microphone
        measured 28.7-70.2 times its own floor; the noise that invents 「嗯」
        never passed 3.7. Dropping this one made the robot ask 「没听清」 about
        two of ten real one-word answers."""
        assert local.choose_text("", "对", burst=70.2) == "对"

    def test_nothing_from_either_stays_nothing(self):
        assert local.choose_text("", "") == ""

    def test_the_streamed_text_survives_a_silent_second_pass(self):
        assert local.choose_text("有字", "") == "有字"

    async def test_a_whole_recording_answers_by_the_same_rule(
        self, tmp_path, monkeypatch
    ):
        """The fallback path and the console's test button go through
        `transcribe`, and a rule that only holds on one path is not a rule."""
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(text="嗯"))
        flat = np.full(local.SAMPLE_RATE * 2, 0.03, dtype=np.float32)
        transcript = await asr.transcribe(flat, local.SAMPLE_RATE)
        assert transcript.text == ""

    async def test_a_burst_the_stream_missed_survives_the_whole_path(
        self, tmp_path, monkeypatch
    ):
        asr, _ = _asr(tmp_path, monkeypatch, offline=FakeOffline(text="对"))
        # Quiet, then a syllable: the shape of a one-word answer. Too short
        # for the stand-in streaming model to produce anything, which is the
        # case being tested.
        said = np.full(local.SAMPLE_RATE // 2, 0.001, dtype=np.float32)
        said[4000:5400] = 0.15          # 0.09s — too short for the stream
        transcript = await asr.transcribe(said, local.SAMPLE_RATE)
        assert transcript.text == "对"


def test_punctuation_is_skipped_when_the_model_is_not_here(tmp_path):
    """An improvement, not a requirement. A machine without the model hears
    exactly as well as before, with no marks and no failure."""
    from reachy_claw.audio.asr import sherpa as local

    asr = object.__new__(local.SherpaASR)
    asr._punct_path = None
    asr._punct = None
    assert asr.punctuate("你先退出吧") == "你先退出吧"


def test_a_punctuation_model_that_fails_does_not_lose_the_sentence(tmp_path):
    """A sentence without marks is understood. A turn that raises is not —
    and this runs on every final transcript, so it is on the path of every
    single thing anybody says."""
    from reachy_claw.audio.asr import sherpa as local

    class Broken:
        def add_punctuation(self, text):
            raise RuntimeError("no")

    asr = object.__new__(local.SherpaASR)
    asr._punct_path = tmp_path / "model.onnx"
    asr._punct = Broken()
    assert asr.punctuate("你先退出吧") == "你先退出吧"


def test_the_marks_reach_the_text_the_model_is_given(tmp_path):
    from reachy_claw.audio.asr import sherpa as local

    class Marks:
        def add_punctuation(self, text):
            return text + "？"

    asr = object.__new__(local.SherpaASR)
    asr._punct_path = tmp_path / "model.onnx"
    asr._punct = Marks()
    assert asr.punctuate("你能听到吗") == "你能听到吗？"
    assert asr.punctuate("") == ""
