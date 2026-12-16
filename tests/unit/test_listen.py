"""Listening: push-to-talk, buffer hygiene, and honest empty transcripts."""

import asyncio
import json

import numpy as np
import pytest

from reachy_claw.audio.asr.base import ASRProvider
from reachy_claw.audio.asr.fake import FakeASR
from reachy_claw.audio.listen import ListenService
from reachy_claw.audio.source import AudioSource
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import ErrorCode, NotConnected
from reachy_claw.mcp.server import create_server
from reachy_claw.state.manager import State

from .conftest import connected_client


def test_fake_asr_satisfies_the_provider_protocol():
    assert isinstance(FakeASR(), ASRProvider)


async def test_the_input_backlog_is_cleared_before_every_recording():
    """Hardware: skipping this returns 14.66s of audio for a 5s window,
    ten seconds of it recorded before the user started speaking."""
    backend = FakeBackend()
    await backend.connect()
    source = AudioSource(backend)

    await source.record(0.3)
    await source.record(0.3)

    assert backend.clears == 2


async def test_the_client_side_buffer_is_drained_before_recording():
    """Clearing the daemon does nothing for the SDK's own appsink on this
    machine, which holds its own ~10s backlog. Both must be emptied."""
    backend = FakeBackend()
    await backend.connect()
    backend.backlog_chunks = 500              # ~10s, as the appsink caps

    recording = await AudioSource(backend).record(0.5)

    assert backend.drained_chunks > 0
    assert backend.backlog_chunks == 0
    assert recording.truncated is False
    assert recording.captured_s == pytest.approx(0.5, abs=0.2)


async def test_draining_stops_at_live_audio_instead_of_eating_it():
    """Measured on the robot: every recording's drain ran its full 1.5 s and
    threw away 1.6 s of audio — live audio, the start of whatever was being
    said. Each pull crosses a thread and costs a few milliseconds, so waiting
    for three empty pulls in a row never happened between 20 ms chunks."""
    import time

    class ThreadedMic(FakeBackend):
        async def get_audio_chunk(self):
            await asyncio.sleep(0.008)                  # the to_thread hop
            return await super().get_audio_chunk()

    backend = ThreadedMic()
    await backend.connect()
    await backend.start_recording()
    backend.backlog_chunks = 50
    source = AudioSource(backend)
    began = time.perf_counter()
    await source._drain_local_buffer()
    assert backend.backlog_chunks == 0
    # 50 pulls at 8 ms is 0.4 s of real backlog; the old rule ran to 1.5 s.
    assert time.perf_counter() - began < 1.0, "kept draining live audio"


async def test_audio_arriving_faster_than_real_time_is_still_trimmed():
    """Defence in depth: if draining cannot keep up, keep only the newest
    audio. The backlog is old audio at the front; what the user just said is
    at the end, so the tail survives."""

    class FloodingMic(FakeBackend):
        """Never runs dry: always returns another buffered chunk."""

        async def get_audio_chunk(self):
            import numpy as np
            if not self.recording:
                return None
            return np.zeros(int(self.mic_rate * 0.02) * self.mic_channels,
                            dtype=np.float32)

    backend = FloodingMic()
    await backend.connect()
    recording = await AudioSource(backend, drain_timeout_s=0.05).record(0.5)

    assert recording.truncated is True
    assert recording.captured_s == pytest.approx(0.5, abs=0.1)


async def test_recording_returns_mono_at_the_asr_rate():
    backend = FakeBackend()
    await backend.connect()
    backend.mic_rate, backend.mic_channels = 16000, 2

    recording = await AudioSource(backend, target_rate=16000).record(0.5)

    assert recording.audio.ndim == 1
    assert recording.sample_rate == 16000
    assert recording.captured_s == pytest.approx(0.5, abs=0.15)


def _service(backend, state=None, **asr_kw) -> ListenService:
    return ListenService(AudioSource(backend), FakeASR(**asr_kw), state)


async def test_silence_returns_an_empty_transcript_not_an_invention():
    """A model told "I heard nothing" will say so; given noise it will guess."""

    class SilentMic(FakeBackend):
        async def get_audio_chunk(self):
            if not self.recording:
                return None
            await asyncio.sleep(0.02)
            return np.zeros(320, dtype=np.float32)

    backend = SilentMic()
    await backend.connect()
    result = await _service(backend).listen(1.0)

    assert result.transcript.text == ""
    assert result.recording.silent is True


async def test_listening_drives_the_state_machine():
    backend = FakeBackend()
    await backend.connect()
    controller = ReachyController(Config(), backend)
    async with controller:
        service = ListenService(
            AudioSource(backend), FakeASR(latency_s=0.05), controller.state
        )
        task = asyncio.ensure_future(service.listen(1.0))
        await asyncio.sleep(0.3)
        during = controller.state.current
        await task
        after = controller.state.current

    assert during is State.LISTENING
    # Recording is over but the answer is not ready: that is thinking.
    assert after is State.THINKING


async def test_only_one_recording_at_a_time():
    backend = FakeBackend()
    await backend.connect()
    service = _service(backend)

    first = asyncio.ensure_future(service.listen(1.0))
    await asyncio.sleep(0.1)
    controller_error = None
    try:
        await service.listen(1.0)
    except Exception as exc:
        controller_error = exc
    await first

    assert controller_error is not None
    assert "already listening" in str(controller_error)


@pytest.mark.parametrize("seconds", [0.2, 45.0])
async def test_absurd_windows_are_rejected_with_advice(seconds):
    controller = ReachyController(Config(), FakeBackend())
    result = await controller.listen(seconds)

    assert result.ok is False
    assert result.error.code is ErrorCode.INVALID_ARGUMENT
    assert result.error.remedy


async def test_listen_failure_returns_an_envelope_not_an_exception():
    class DeafBackend(FakeBackend):
        async def get_audio_chunk(self):
            raise NotConnected("Not connected to the robot")

    controller = ReachyController(Config(), DeafBackend())
    await controller.connection.connect()
    result = await controller.listen(1.0)

    assert result.ok is False
    assert result.error.remedy


async def test_reachy_listen_over_mcp_reports_what_it_heard():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_listen", {"seconds": 1.0})

    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    data = payload["data"]
    assert data["heard_speech"] is True
    assert data["transcript"]
    # `seconds` bounds how long they may speak rather than filling the time:
    # ending when somebody stops is a better reading of "give them a few
    # seconds" than recording silence to the end of it.
    assert data["recorded_s"] <= 1.0 + 0.4


async def test_the_requested_window_still_bounds_a_talker_who_does_not_stop():
    """Ignoring the number entirely would answer a different question than
    the one the caller asked."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.controller import ReachyController

    backend = FakeBackend(speed=0.0)
    backend.speech_from, backend.speech_until = 0.4, 60.0     # never stops
    controller = ReachyController(Config(), backend)
    async with controller:
        result = await controller.listen(1.5)

    assert result.ok is True
    assert result.data["recorded_s"] <= 1.5 + 0.5


async def test_turning_endpointing_off_records_the_whole_window():
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.controller import ReachyController

    config = Config()
    config.audio.vad_enabled = False
    controller = ReachyController(config, FakeBackend(speed=0.0))
    async with controller:
        result = await controller.listen(2.0)

    assert result.data["recorded_s"] == pytest.approx(2.0, abs=0.4)


async def test_capabilities_now_advertise_the_full_v01_surface():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        caps = json.loads(
            (await client.read_resource("reachy://capabilities")).contents[0].text
        )

    assert caps["vision"] and caps["audio_input"] and caps["audio_output"]
    assert caps["head_motion"] and caps["antennas"]


class TestWhisperArtefactRejection:
    """Whisper emits subtitle credits from its training data on near-silent
    audio. Sprint 4b acceptance caught '字幕by索兰娅' produced by nothing but
    room noise — an agent handed that believes the user said it."""

    @staticmethod
    def _reject(text, segments=()):
        from reachy_claw.audio.asr.whisper_mlx import MLXWhisperASR

        return MLXWhisperASR._reject_if_not_speech(text, list(segments))

    def test_a_training_artefact_is_discarded(self):
        assert self._reject("字幕by索兰娅") == ""
        assert self._reject("请不吝点赞订阅转发打赏") == ""

    def test_whisper_reporting_no_speech_discards_the_transcript(self):
        segments = [{"no_speech_prob": 0.92}, {"no_speech_prob": 0.88}]
        assert self._reject("大家好", segments) == ""

    def test_confident_speech_is_kept(self):
        segments = [{"no_speech_prob": 0.02}]
        assert self._reject("你好，我是高书宝", segments) == "你好，我是高书宝"

    def test_speech_without_confidence_data_is_kept(self):
        assert self._reject("你看看我手里拿的是什么") == "你看看我手里拿的是什么"


async def test_model_loading_does_not_block_startup():
    """A slow model load pushed the MCP server past a client's startup timeout."""
    import time as _time

    class SlowASR(FakeASR):
        def __init__(self):
            super().__init__()
            self.warmed = False

        async def warmup(self):
            await asyncio.sleep(0.4)
            self.warmed = True

    backend = FakeBackend()
    await backend.connect()
    asr = SlowASR()
    service = ListenService(AudioSource(backend), asr)

    started = _time.perf_counter()
    await service.prepare()
    elapsed = _time.perf_counter() - started

    assert elapsed < 0.1, f"prepare() blocked for {elapsed:.2f}s on the model load"
    assert asr.warmed is False          # still loading in the background

    # The first listen waits for it, so it never runs against a cold model.
    await service.listen(1.0)
    assert asr.warmed is True
    await service.aclose()


def test_mlx_inference_is_serialised():
    """MLX segfaults on concurrent inference rather than raising.

    Two paths can overlap without anyone intending it: a background warm-up
    still running when a transcription arrives, or a second provider built for
    a connectivity test while the controller's own is warming. It surfaced as
    an intermittent crash that swallowed the test results, with two threads
    both inside the same call.
    """
    import threading

    from reachy_claw.audio.asr import whisper_mlx
    from reachy_claw.audio.asr.whisper_mlx import MLXWhisperASR

    overlapping = []
    inside = threading.Semaphore(0)
    proceed = threading.Event()

    def fake_transcribe(*_a, **_kw):
        inside.release()
        proceed.wait(timeout=2)
        return {"text": "", "language": "zh"}

    import sys
    import types

    stub = types.ModuleType("mlx_whisper")
    stub.transcribe = fake_transcribe
    monkey = sys.modules.get("mlx_whisper")
    sys.modules["mlx_whisper"] = stub
    try:
        asr = MLXWhisperASR()
        first = threading.Thread(target=asr._run, args=(np.zeros(16, np.float32),))
        first.start()
        assert inside.acquire(timeout=2), "the first call never started"

        # A second caller must block on the lock, not enter alongside.
        second = threading.Thread(target=asr._run, args=(np.zeros(16, np.float32),))
        second.start()
        entered_together = inside.acquire(timeout=0.3)
        overlapping.append(entered_together)

        proceed.set()
        first.join(timeout=3)
        second.join(timeout=3)
    finally:
        if monkey is not None:
            sys.modules["mlx_whisper"] = monkey
        else:
            sys.modules.pop("mlx_whisper", None)

    assert overlapping == [False], "two threads were inside MLX at once"


def test_the_rule_for_carrying_audio_is_the_detectors_own():
    """Whether the microphone's backlog held somebody talking or an empty
    room. The decision has to be the same one the detector makes frame by
    frame — a level that beats the room by the configured ratio — because
    handing it over on anything weaker is what put the detector into "already
    speaking" on silence and left the robot deaf after 我在."""
    import numpy as np

    from reachy_claw.audio.source import _is_speech
    from reachy_claw.audio.vad import Settings

    settings = Settings()
    room = np.random.default_rng(0).normal(0, 0.0005, 8000).astype(np.float32)
    voice = np.sin(np.linspace(0, 400 * 2 * np.pi, 8000)).astype(np.float32) * 0.2

    assert _is_speech(voice, settings, None) is True
    assert _is_speech(room, settings, None) is False
    assert _is_speech(np.zeros(0, dtype=np.float32), settings, None) is False

    # The case that got through the first version of this rule and cost a
    # sentence: barely over the bar, which the detector then took as a
    # sentence already under way and ended at the first pause. Measured from
    # the robot: bar 0.0060, peak 0.0088, transcript 「一秒」.
    marginal = (np.sin(np.linspace(0, 400 * 2 * np.pi, 8000)).astype(np.float32)
                * 0.0088)
    assert _is_speech(marginal, settings, None) is False
    # A room that is itself loud raises the bar with it, the way the detector
    # does: the ratio is what matters, not an absolute level.
    assert _is_speech(voice, settings, 0.2) is False


async def test_words_spoken_before_the_recording_opened_are_carried(caplog):
    """Somebody who starts talking the moment the robot stops saying 我在 is
    heard by the microphone before the recording begins, and the drain that
    clears the backlog would throw their first words away. Reported from a
    real conversation: 「帮我讲一个二三百字以上的故事」 arrived as 「的二三百字
    以上的故事」, and the robot answered the fragment."""
    import logging

    from reachy_claw.audio.source import AudioSource

    backend = FakeBackend()
    await backend.connect()
    backend.backlog_chunks = 20
    backend.backlog_amplitude = 0.3          # already mid-sentence

    with caplog.at_level(logging.INFO, logger="reachy_claw.audio.source"):
        await asyncio.wait_for(
            AudioSource(backend).record_until_silence(), timeout=20)

    assert any("carrying" in r.message for r in caplog.records), (
        "opened deaf to somebody who was already speaking")


async def test_a_quiet_backlog_is_not_mistaken_for_somebody_talking(caplog):
    """The other half, and the one that broke a working robot for an evening.
    Carried unconditionally, the drain's tail put the detector into "already
    speaking": every recording announced it had heard somebody at a peak of
    0.002 against a bar of 0.006, kept two seconds of silence, and reported
    that nobody spoke. Two of those in a row end a conversation, so the robot
    answered 我在 and was deaf from then on."""
    import logging

    from reachy_claw.audio.source import AudioSource

    backend = FakeBackend()
    await backend.connect()
    backend.backlog_chunks = 20
    backend.backlog_amplitude = 0.0005       # a quiet room, not a voice

    with caplog.at_level(logging.INFO, logger="reachy_claw.audio.source"):
        await asyncio.wait_for(
            AudioSource(backend).record_until_silence(), timeout=20)

    assert not any("carrying" in r.message for r in caplog.records), (
        "a quiet backlog was carried as though somebody were talking")


async def test_a_recording_carried_on_from_an_interruption_keeps_those_words():
    """After a barge-in the microphone is already open and the words that
    stopped the robot are in hand; `seed` is the whole handover. Reported
    twice from real conversations: the robot stopped when it was told to and
    then heard nothing at all for the rest of that turn. Without this the
    detector calibrates from scratch against a room it is still measuring,
    waits out its patience and reports that nobody spoke — and the sentence
    somebody actually said is gone."""
    backend = FakeBackend()
    await backend.connect()
    await backend.start_recording()          # the watcher left it open
    seed = (0.2 * np.sin(np.arange(8000) * 0.08)).astype(np.float32)

    recording = await asyncio.wait_for(
        AudioSource(backend).record_until_silence(seed=seed), timeout=20)

    assert recording.heard_speech is not False, (
        "a turn carried on from an interruption reported an empty room")
    assert np.array_equal(recording.audio[:seed.size], seed), (
        "the words that interrupted the robot are missing from the recording")
