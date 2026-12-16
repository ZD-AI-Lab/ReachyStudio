"""Speech output: format conversion, real-time pacing, and one voice at a time."""

import asyncio
import json

import numpy as np
import pytest

from reachy_claw.audio.sink import AudioSink
from reachy_claw.audio.speech import SpeechOutcome, SpeechService
from reachy_claw.audio.tts.base import TTSProvider
from reachy_claw.audio.tts.fake import FakeTTS
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import ErrorCode, NotConnected
from reachy_claw.mcp.server import create_server

from .conftest import connected_client


async def test_playback_gaps_exclude_the_initial_synthesis_wait():
    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend, warmup_s=0)

    async def stalled():
        await asyncio.sleep(0.12)
        yield np.zeros(320, dtype="<i2").tobytes()  # 20 ms
        await asyncio.sleep(0.10)
        yield np.zeros(320, dtype="<i2").tobytes()

    stats = await sink.play(stalled(), source_rate=16000)
    assert stats.first_audio_ms >= 100
    assert stats.underruns == 1
    assert 0.05 <= stats.gap_seconds < 0.15
    assert stats.audio_seconds == pytest.approx(0.04)


async def test_slow_first_packet_alone_is_not_a_playback_underrun():
    backend = FakeBackend()
    await backend.connect()

    async def slow_start():
        await asyncio.sleep(0.10)
        yield np.zeros(320, dtype="<i2").tobytes()

    stats = await AudioSink(backend, warmup_s=0).play(slow_start(), source_rate=16000)
    assert stats.first_audio_ms >= 80
    assert stats.underruns == 0
    assert stats.gap_seconds == 0


async def test_startup_reserve_crosses_sentences_without_marking_unplayed_words_heard():
    from reachy_claw.audio.speech import Utterance

    first_ready, continue_synthesis = asyncio.Event(), asyncio.Event()

    class Voice(FakeTTS):
        startup_audio_s = 0.04
        startup_wait_s = 0.5

        async def stream(self, text, instruction="", pitch=0):
            if text == "第一句。":
                first_ready.set()
            else:
                await continue_synthesis.wait()
            yield np.zeros(320, dtype="<i2").tobytes()

    backend = FakeBackend()
    await backend.connect()
    progress = Utterance()
    speech = SpeechService(AudioSink(backend, warmup_s=0), Voice())

    async def sentences():
        yield "第一句。"
        yield "第二句。"

    task = asyncio.create_task(speech.say_sentences(sentences(), progress=progress))
    try:
        await asyncio.wait_for(first_ready.wait(), 1)
        for _ in range(5):
            await asyncio.sleep(0)
        assert not backend.pushed_audio
        assert progress.first_audio_at is None
        assert progress.heard() == ""
        assert not any(progress.complete)
        continue_synthesis.set()
        result = await asyncio.wait_for(task, 1)
        assert backend.pushed_samples == 640
        assert progress.text == "第一句。第二句。"
        assert progress.complete == [True, True]
        assert result.stats.underruns == 0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_startup_timeout_does_not_cancel_synthesis_or_lose_the_next_packet():
    played = asyncio.Event()

    class Backend(FakeBackend):
        async def push_audio(self, samples):
            await super().push_audio(samples)
            played.set()

    class Voice(FakeTTS):
        startup_audio_s = 1.0
        startup_wait_s = 0.06

        async def stream(self, text, instruction="", pitch=0):
            yield np.zeros(320, dtype="<i2").tobytes()
            await played.wait()
            yield np.zeros(320, dtype="<i2").tobytes()

    backend = Backend()
    await backend.connect()
    speech = SpeechService(AudioSink(backend, warmup_s=0), Voice())

    async def sentences():
        yield "继续说。"

    result = await asyncio.wait_for(speech.say_sentences(sentences()), 1)
    assert result.stats.first_audio_ms >= 40
    assert backend.pushed_samples == 640


async def test_cancelling_during_startup_closes_synthesis_without_speaking():
    generated, closed = asyncio.Event(), asyncio.Event()

    class Voice(FakeTTS):
        startup_audio_s = 1.0
        startup_wait_s = 8.0

        async def stream(self, text, instruction="", pitch=0):
            try:
                yield np.zeros(320, dtype="<i2").tobytes()
                generated.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

    backend = FakeBackend()
    await backend.connect()
    speech = SpeechService(AudioSink(backend, warmup_s=0), Voice())

    async def sentences():
        yield "尚未播放。"

    task = asyncio.create_task(speech.say_sentences(sentences()))
    await asyncio.wait_for(generated.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert closed.is_set()
    assert not backend.pushed_audio


async def test_short_answer_flushes_at_eof_instead_of_waiting_for_the_reserve():
    voice = FakeTTS(seconds_per_char=0.01, first_chunk_delay_s=0)
    voice.startup_audio_s = 3.0
    voice.startup_wait_s = 8.0
    backend = FakeBackend()
    await backend.connect()
    speech = SpeechService(AudioSink(backend, warmup_s=0), voice)

    async def sentences():
        yield "好。"

    result = await asyncio.wait_for(speech.say_sentences(sentences()), 0.5)
    assert result.stats.audio_seconds == pytest.approx(0.02)


async def test_interrupting_with_a_full_startup_queue_does_not_hang_cleanup():
    pushing = asyncio.Event()

    class Backend(FakeBackend):
        async def push_audio(self, samples):
            pushing.set()
            await asyncio.Event().wait()

    backend = Backend()
    await backend.connect()
    voice = FakeTTS(seconds_per_char=0.1, first_chunk_delay_s=0, chunk_ms=10)
    voice.startup_audio_s = 0.01
    voice.startup_wait_s = 8.0
    speech = SpeechService(AudioSink(backend, warmup_s=0), voice)

    async def sentences():
        yield "这句话足够长，能填满后台的音频队列。"

    task = asyncio.create_task(speech.say_sentences(sentences()))
    await asyncio.wait_for(pushing.wait(), 1)
    for _ in range(30):
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert not speech.speaking


def test_fake_tts_satisfies_the_provider_protocol():
    assert isinstance(FakeTTS(), TTSProvider)


async def test_audio_is_resampled_to_the_speaker_rate():
    """Providers rarely emit the robot's rate; conversion happens once, here."""
    backend = FakeBackend()
    await backend.connect()
    backend.audio_rate = 16000
    tts = FakeTTS(sample_rate=24000, seconds_per_char=0.1, first_chunk_delay_s=0.0)

    stats = await AudioSink(backend).play(tts.stream("abcde"), source_rate=24000)

    # 5 chars * 0.1s = 0.5s of speech, at 16kHz regardless of the source rate.
    assert backend.pushed_samples == pytest.approx(0.5 * 16000, rel=0.02)
    assert stats.audio_seconds == pytest.approx(0.5, rel=0.02)


async def test_stereo_input_is_mixed_down_to_mono():
    backend = FakeBackend()
    await backend.connect()
    interleaved = np.zeros(1600 * 2, dtype="<i2")
    interleaved[0::2] = 1000       # left
    interleaved[1::2] = 3000       # right

    async def chunks():
        yield interleaved.tobytes()

    await AudioSink(backend).play(chunks(), source_rate=16000, source_channels=2)

    pushed = np.concatenate(backend.pushed_audio)
    assert pushed.size == 1600
    assert pushed.mean() == pytest.approx(2000 / 32768, rel=0.02)


async def test_playback_is_paced_at_real_time():
    """Pushing faster than real time overruns the robot's buffer."""
    backend = FakeBackend()
    await backend.connect()
    tts = FakeTTS(seconds_per_char=0.1, first_chunk_delay_s=0.0, chunk_ms=20)

    stats = await AudioSink(backend, lead_s=0.1).play(
        tts.stream("abcdefgh"), source_rate=tts.sample_rate
    )

    assert stats.audio_seconds == pytest.approx(0.8, rel=0.05)
    assert stats.wall_seconds == pytest.approx(stats.audio_seconds, abs=0.25)


async def test_first_audio_latency_is_reported():
    """The number the listener actually feels."""
    backend = FakeBackend()
    await backend.connect()
    tts = FakeTTS(first_chunk_delay_s=0.15, seconds_per_char=0.05)
    sink = AudioSink(backend)
    await sink.prepare()             # warm the resampler, as the controller does

    stats = await sink.play(tts.stream("hello"), source_rate=tts.sample_rate)

    assert 100 < stats.first_audio_ms < 500


def _service(backend, **tts_kw) -> SpeechService:
    return SpeechService(AudioSink(backend), FakeTTS(**tts_kw))


async def test_only_one_utterance_plays_at_a_time():
    backend = FakeBackend()
    await backend.connect()
    service = _service(backend, seconds_per_char=0.05, first_chunk_delay_s=0.0)

    first = asyncio.ensure_future(service.say("first utterance"))
    await asyncio.sleep(0.05)
    assert service.speaking

    second = await service.say("second")
    assert (await first).outcome is SpeechOutcome.SPOKEN
    assert second.outcome is SpeechOutcome.SPOKEN
    # One device open for both: utterances are serialised by the lock, not by
    # reopening the speaker each time.
    assert backend.play_started == 1


async def test_a_newer_request_replaces_the_one_that_is_waiting():
    """Contention never errors; the freshest thing to say wins the slot."""
    backend = FakeBackend()
    await backend.connect()
    service = _service(backend, seconds_per_char=0.06, first_chunk_delay_s=0.0)

    playing = asyncio.ensure_future(service.say("currently playing"))
    await asyncio.sleep(0.05)
    queued = asyncio.ensure_future(service.say("stale"))
    await asyncio.sleep(0.01)
    newest = asyncio.ensure_future(service.say("newest"))

    assert (await playing).outcome is SpeechOutcome.SPOKEN
    assert (await queued).outcome is SpeechOutcome.SUPERSEDED
    assert (await newest).outcome is SpeechOutcome.SPOKEN


@pytest.mark.parametrize("text", ["", "   "])
async def test_empty_text_is_rejected(text):
    backend = FakeBackend()
    await backend.connect()
    controller = ReachyController(Config(), backend)
    result = await controller.speak(text)
    assert result.ok is False
    assert result.error.code is ErrorCode.INVALID_ARGUMENT


async def test_an_essay_is_refused_with_advice():
    """The robot is for conversation, not for reading documents aloud."""
    controller = ReachyController(Config(), FakeBackend())
    result = await controller.speak("啊" * 501)

    assert result.ok is False
    assert "500" in result.error.message
    assert "shorter" in result.error.remedy


async def test_speak_failure_returns_an_envelope_not_an_exception():
    class MuteBackend(FakeBackend):
        async def push_audio(self, samples):
            raise NotConnected("Not connected to the robot")

    controller = ReachyController(Config(), MuteBackend())
    await controller.connection.connect()
    result = await controller.speak("你好")

    assert result.ok is False
    assert result.error.remedy


async def test_reachy_speak_over_mcp_reports_first_audio_latency():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_speak", {"text": "你好，很高兴见到你。"})

    payload = json.loads(result.content[0].text)
    assert payload["ok"] is True
    assert payload["data"]["outcome"] == "spoken"
    assert payload["data"]["first_audio_ms"] is not None
    assert payload["data"]["speech_seconds"] > 0


async def test_capabilities_advertise_audio_output():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        caps = json.loads(
            (await client.read_resource("reachy://capabilities")).contents[0].text
        )
    assert caps["audio_output"] is True


async def test_no_audio_is_pushed_before_the_device_is_ready():
    """Regression: the SDK silently drops samples pushed before its appsrc is up.

    On hardware this logged "AppSrc is not initialized" six times and ate the
    start of every utterance. The device is now opened once at startup and
    left open, so nothing is ever pushed into a cold appsrc.
    """
    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend, warmup_s=0.0)
    tts = FakeTTS(seconds_per_char=0.02, first_chunk_delay_s=0.0)

    await sink.prepare()
    await sink.play(tts.stream("hello"), source_rate=tts.sample_rate)
    await sink.play(tts.stream("again"), source_rate=tts.sample_rate)

    assert backend.dropped_before_start == 0
    assert backend.play_started == 1       # opened once, not per utterance
    await sink.close()
    assert backend.playing is False


async def test_the_speaker_is_released_on_shutdown():
    controller = ReachyController(Config(), FakeBackend())
    async with controller:
        await controller.speak("你好")
    assert controller.connection.backend.playing is False


class TestDoubaoErrorHandling:
    """Doubao reports failures as HTTP 200 with an error body.

    Checking only the status code pushed that JSON to the speaker as if it were
    audio: the call reported success, the first-audio figure looked plausible,
    and the robot made no sound.
    """

    @staticmethod
    def _interpret(payload: bytes):
        from reachy_claw.audio.tts.doubao import DoubaoTTS
        return DoubaoTTS._decode_line(payload)

    def test_an_error_body_raises_instead_of_being_played(self):
        from reachy_claw.audio.tts.doubao import DoubaoTTSError

        body = (b'{"reqid":"","code":55000000,'
                b'"message":"resource ID is mismatched with speaker related resource"}')
        with pytest.raises(DoubaoTTSError) as exc:
            self._interpret(body)
        assert "55000000" in str(exc.value)

    def test_a_speaker_mismatch_says_how_to_fix_it(self):
        from reachy_claw.audio.tts.doubao import DoubaoTTSError

        body = b'{"code":55000000,"message":"resource ID is mismatched with speaker"}'
        with pytest.raises(DoubaoTTSError) as exc:
            self._interpret(body)
        assert "audio.doubao_voice" in str(exc.value)

    def test_an_auth_error_says_the_schemes_are_exclusive(self):
        from reachy_claw.audio.tts.doubao import DoubaoTTSError

        body = b'{"code":40000001,"message":"invalid token"}'
        with pytest.raises(DoubaoTTSError) as exc:
            self._interpret(body)
        assert "exclusive" in str(exc.value)

    def test_base64_audio_in_a_json_line_is_decoded(self):
        import base64
        audio = b"\x11\x22" * 20
        line = b'{"code":0,"data":"' + base64.b64encode(audio) + b'"}'
        assert self._interpret(line) == [audio]


async def test_a_response_with_no_audio_is_a_failure_not_a_silent_success():
    """"first audio 564ms, speech 0.00s" is not a successful utterance."""
    from reachy_claw.audio.tts.doubao import DoubaoTTS, DoubaoTTSError
    import httpx

    async def handler(request):
        return httpx.Response(200, content=b"", headers={"content-type": "text/plain"})

    provider = DoubaoTTS(
        "k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(DoubaoTTSError, match="no audio"):
        async for _ in provider.stream("你好"):
            pass
    await provider.aclose()


class TestDoubaoStreamFraming:
    """A JSON line routinely spans several HTTP chunks.

    Measured on the real service: 19 chunks for 12 lines, with only 12 of them
    ending on a newline. Decoding each chunk independently fed the speaker a
    mixture of real audio and the text of half-parsed JSON — audible as noise
    you could almost hear words in.
    """

    @staticmethod
    async def _collect(chunks: list[bytes]) -> bytes:
        import httpx
        from reachy_claw.audio.tts.doubao import DoubaoTTS

        async def handler(_request):
            return httpx.Response(
                200,
                content=b"".join(chunks),
                headers={"content-type": "text/plain; charset=utf-8"},
            )

        provider = DoubaoTTS(
            "k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        out = b"".join([c async for c in provider.stream("你好")])
        await provider.aclose()
        return out

    @staticmethod
    def _line(audio: bytes) -> bytes:
        import base64
        return b'{"code":0,"message":"","data":"' + base64.b64encode(audio) + b'"}\n'

    async def test_a_line_split_across_chunks_is_reassembled(self):
        audio = bytes(range(256)) * 8
        line = self._line(audio)
        # split mid-base64, exactly as the service does
        chunks = [line[:40], line[40:120], line[120:]]

        assert await self._collect(chunks) == audio

    async def test_several_lines_arriving_in_one_chunk(self):
        a, b = b"\x01\x02" * 30, b"\x03\x04" * 30
        assert await self._collect([self._line(a) + self._line(b)]) == a + b

    async def test_the_terminator_carries_no_audio(self):
        audio = b"\x05\x06" * 40
        tail = b'{"code":20000000,"message":"OK","data":null}\n'
        assert await self._collect([self._line(audio), tail]) == audio

    async def test_unparseable_bytes_are_discarded_not_played(self):
        """Feeding stray bytes to the speaker is what produced the noise."""
        audio = b"\x07\x08" * 40
        assert await self._collect([b'{"truncated', b'\n', self._line(audio)]) == audio

    async def test_a_raw_pcm_stream_is_not_split_on_newlines(self):
        """0x0A appears inside PCM; splitting on it would corrupt the audio."""
        pcm = bytes([0x0A, 0x00] * 100)
        assert await self._collect([pcm]) == pcm


@pytest.mark.asyncio
async def test_a_prepared_line_costs_no_synthesis_to_say():
    """A line the robot says hundreds of times has a fixed text, so it should
    not pay the cloud voice's ~800ms first-audio gap every single time."""
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend()
    await backend.connect()
    tts = FakeTTS()
    speech = SpeechService(AudioSink(backend), tts, None)
    await speech.prepare()

    assert await speech.prewarm(("让我看看", "我瞅瞅啊")) == 2
    assert set(speech.prepared) == {"让我看看", "我瞅瞅啊"}

    before = backend.pushed_samples
    calls = getattr(tts, "calls", None)
    synthesised_before = len(calls) if calls is not None else None

    result = await speech.say_prepared("让我看看")
    assert result.stats.audio_seconds > 0
    assert backend.pushed_samples > before, "it really played"
    if synthesised_before is not None:
        assert len(tts.calls) == synthesised_before, "and synthesised nothing"


@pytest.mark.asyncio
async def test_an_unprepared_line_still_gets_said():
    """Prewarming is an optimisation; failing it must not make the robot mute."""
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend()
    await backend.connect()
    speech = SpeechService(AudioSink(backend), FakeTTS(), None)
    await speech.prepare()

    result = await speech.say_prepared("这句没预热过")
    assert result.stats.audio_seconds > 0


@pytest.mark.asyncio
async def test_the_buffer_depth_is_per_call():
    """Measured on the LAN: pushes leave here on time to within 6ms even with
    the camera and a dance running, so a gap the listener hears came from the
    link or the robot. A thicker buffer is the only thing on this side that
    helps — and music and speech want different answers, because the cost of
    a thick one is a stop that takes longer to bite."""
    import time

    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.backend.fake import FakeBackend

    async def one_second():
        for _ in range(5):
            yield b"\x00\x00" * 3200          # 200ms at 16kHz

    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.25, warmup_s=0.0)
    await sink.prepare()

    pushed_at = []
    original = backend.push_audio

    async def timed(samples):
        pushed_at.append(time.perf_counter())
        await original(samples)

    backend.push_audio = timed

    started = time.perf_counter()
    stats = await sink.play(one_second(), source_rate=16000, lead_s=5.0)

    assert stats.audio_seconds == pytest.approx(1.0, abs=0.01)
    # The whole second is handed over almost at once; the call still waits for
    # it to play out, which is why the buffer depth is invisible in the total.
    assert pushed_at[-1] - started < 0.2
    assert time.perf_counter() - started > 0.9


@pytest.mark.asyncio
async def test_a_thin_lead_still_paces_to_real_time():
    import time

    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.backend.fake import FakeBackend

    async def one_second():
        for _ in range(5):
            yield b"\x00\x00" * 3200

    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend, lead_s=5.0, warmup_s=0.0)
    await sink.prepare()

    pushed_at = []
    original = backend.push_audio

    async def timed(samples):
        pushed_at.append(time.perf_counter())
        await original(samples)

    backend.push_audio = timed

    started = time.perf_counter()
    await sink.play(one_second(), source_rate=16000, lead_s=0.1)
    assert pushed_at[-1] - started > 0.6, "the per-call value wins over the default"


def test_the_voice_endpoints_bypass_the_proxy_by_default():
    """The Sprint 0 trap in its third and fourth place. Both endpoints are
    domestic and this machine's proxy is for reaching abroad: measured, first
    audio went from ~800ms direct to 1708ms through it. httpx and websockets
    each read the environment unless told not to."""
    from reachy_claw.audio.tts.doubao import DoubaoTTS

    assert DoubaoTTS("k")._client.trust_env is False
    assert DoubaoTTS("k", network="system")._client.trust_env is True


def test_the_asr_socket_carries_the_same_decision():
    from reachy_claw.audio.asr.doubao import DoubaoASR

    direct = DoubaoASR(endpoint="wss://x", resource_id="r", api_key="k")
    through = DoubaoASR(endpoint="wss://x", resource_id="r", api_key="k",
                        network="system")
    assert direct._network == "direct"
    assert through._network == "system"


@pytest.mark.asyncio
async def test_saying_a_stream_works_without_a_streaming_provider():
    """Streaming input is an optimisation. A provider that cannot take it
    collects the text and synthesises it whole, which is correct — just
    without the head start."""
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend()
    await backend.connect()
    tts = FakeTTS()
    assert not hasattr(tts, "stream_text"), "the fixture is the case under test"

    speech = SpeechService(AudioSink(backend), tts, None)
    await speech.prepare()

    async def pieces():
        yield "第一句，"
        yield "第二句。"

    result = await speech.say_stream(pieces())
    assert result.stats.audio_seconds > 0


@pytest.mark.asyncio
async def test_saying_a_stream_uses_a_provider_that_takes_one():
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    class _Streaming(FakeTTS):
        def __init__(self):
            super().__init__()
            self.streamed: list[str] = []

        async def stream_text(self, chunks, instruction="", pitch=0):
            async for piece in chunks:
                self.streamed.append(piece)
                async for audio in self.stream(piece, instruction, pitch):
                    yield audio

    backend = FakeBackend()
    await backend.connect()
    tts = _Streaming()
    speech = SpeechService(AudioSink(backend), tts, None)
    await speech.prepare()

    async def pieces():
        yield "第一句，"
        yield "第二句。"

    await speech.say_stream(pieces())
    assert tts.streamed == ["第一句，", "第二句。"], "each piece went out as it arrived"


@pytest.mark.asyncio
async def test_quiet_output_is_lifted_without_clipping():
    """The cloud voice uses less than half the range it has.

    Measured across eight utterances its peak sits between 0.419 and 0.476,
    which was being made up for by running the robot's own speaker near
    maximum — where a small driver distorts. Lifting here and lowering the
    hardware is the same loudness with less of it spent on distortion.
    """
    import numpy as np

    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend)

    quiet = (np.sin(np.linspace(0, 40, 16000)) * 0.45).astype(np.float32)
    pcm = (quiet * 32767).astype("<i2").tobytes()

    async def one():
        yield pcm

    await sink.play(one(), source_rate=16000, gain=1.9)
    played = np.concatenate(backend.pushed_audio)
    peak = float(np.abs(played).max())
    assert 0.80 < peak <= 0.98, f"lifted to {peak:.3f}"


@pytest.mark.asyncio
async def test_a_loud_line_is_clipped_rather_than_wrapped():
    """The safety net for a line louder than the ones that were measured.

    A fixed factor is what keeps playback streaming — normalising means
    knowing the peak of a whole sentence before playing any of it, which
    costs the 350ms start. So the factor can be wrong occasionally, and when
    it is, the sample has to be held at the ceiling rather than overflowing.
    """
    import numpy as np

    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend()
    await backend.connect()
    sink = AudioSink(backend)

    loud = (np.sin(np.linspace(0, 40, 16000)) * 0.95).astype(np.float32)

    async def one():
        yield (loud * 32767).astype("<i2").tobytes()

    await sink.play(one(), source_rate=16000, gain=1.9)
    played = np.concatenate(backend.pushed_audio)
    assert float(np.abs(played).max()) <= 0.98 + 1e-6, "it overflowed"


def test_every_voice_declares_how_far_below_full_scale_it_sits():
    """One factor cannot serve both: measured, the cloud voice peaks at
    0.42-0.48 and the local one at 0.54-0.71, so the same lift would clip one
    where it merely helps the other."""
    from reachy_claw.audio.tts.doubao import DoubaoTTS
    from reachy_claw.audio.tts.doubao_ws import DoubaoStreamTTS
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.audio.tts.system import SystemTTS

    assert DoubaoTTS("k").gain == 1.9
    assert DoubaoStreamTTS("k").gain == 1.9
    assert SystemTTS().gain == 1.3
    assert FakeTTS().gain == 1.0
    for provider in (DoubaoTTS("k"), DoubaoStreamTTS("k"), SystemTTS(), FakeTTS()):
        assert 1.0 <= provider.gain <= 2.5, provider.name


@pytest.mark.asyncio
async def test_a_long_answer_keeps_the_speaking_state_alive():
    """Reported on the robot: a story past the 30 s speaking watchdog kept
    talking with the head still. The state had fallen back to IDLE under the
    utterance, taking the speech wobble with it, because nothing said the
    robot was still speaking."""
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.motion.arbiter import MotionArbiter
    from reachy_claw.state.manager import State, StateManager

    backend = FakeBackend()
    await backend.connect()
    state = StateManager(MotionArbiter(backend), speaking_watchdog_s=1.0)
    speech = SpeechService(AudioSink(backend, warmup_s=0.0),
                           FakeTTS(seconds_per_char=0.2, first_chunk_delay_s=0.0,
                                   chunk_ms=20),
                           state)
    await speech.prepare()

    seen: list[State] = []

    async def watch():
        for _ in range(24):
            await asyncio.sleep(0.1)
            seen.append(state.current)

    watching = asyncio.ensure_future(watch())
    await speech.say("十个字的一句话再多几个字")   # 13 chars * 0.2s = 2.6s, past the watchdog
    watching.cancel()
    try:
        await watching
    except asyncio.CancelledError:
        pass

    assert State.IDLE not in seen, f"the watchdog cut in mid-utterance: {seen}"
    assert state.current is State.IDLE, "the state should be idle once it has finished"


@pytest.mark.asyncio
async def test_a_whole_answer_is_not_cut_off_at_the_single_utterance_limit():
    """The sixty-second ceiling was set when an utterance was one sentence
    handed over as text, and it guards against an agent passing the robot an
    essay to read aloud. An answer spoken while the model is still writing is
    a different thing: measured on the robot, a thirteen-sentence story was
    cut at "playback exceeded 60s" with a paragraph still to say — which from
    the room reads as the robot losing its thread rather than as a limit.

    Both limits are shrunk here so the test costs a second rather than a
    minute; what is being checked is which of the two applies.
    """
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    speech = SpeechService(
        AudioSink(backend, lead_s=0.0, max_seconds=0.5),
        FakeTTS(seconds_per_char=0.1, first_chunk_delay_s=0.0, chunk_ms=50),
        max_answer_s=30.0,
    )

    async def sentences():
        for _ in range(4):
            yield "这是一句话。"          # 6 chars -> 0.6s each, 2.4s in total

    result = await asyncio.wait_for(speech.say_sentences(sentences()), timeout=30)
    assert result.stats.audio_seconds > 0.5 * 1.5, (
        f"stopped at {result.stats.audio_seconds:.2f}s, which is the "
        f"single-utterance ceiling rather than the answer's own")


@pytest.mark.asyncio
async def test_a_two_character_opener_is_joined_to_what_follows():
    """A voice that costs about a second per request whatever the length buys
    nothing from a two-character opening sentence: one second of synthesis for
    one second of playback, and the sentence after it arrives late. Measured on
    the robot: an 11-character opener leaves a 0.16s gap nobody hears, a
    2-character one leaves 1.5s that everybody does."""
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    voice = FakeTTS(seconds_per_char=0.02, first_chunk_delay_s=0.0, chunk_ms=50)
    voice.min_first_chars = 10
    speech = SpeechService(AudioSink(backend, lead_s=0.0), voice)

    async def sentences():
        yield "好。"
        yield "江湖人称铁手判官的沈惊寒。"
        yield "一生只办过三桩案子。"

    await asyncio.wait_for(speech.say_sentences(sentences()), timeout=30)

    assert voice.calls[0].startswith("好。"), voice.calls
    assert len(voice.calls[0]) >= 10, (
        f"the opener went on its own: {voice.calls[0]!r}")
    assert len(voice.calls) == 2, f"joined too much: {voice.calls}"


@pytest.mark.asyncio
async def test_an_answer_shorter_than_the_opener_minimum_is_still_said():
    """Holding sentences back until they add up is right until the answer ends
    first. 「好。」 on its own is a whole reply, and the alternative to saying
    it is silence."""
    from reachy_claw.audio.sink import AudioSink
    from reachy_claw.audio.speech import SpeechService
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.backend.fake import FakeBackend

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    voice = FakeTTS(seconds_per_char=0.02, first_chunk_delay_s=0.0, chunk_ms=50)
    voice.min_first_chars = 10
    speech = SpeechService(AudioSink(backend, lead_s=0.0), voice)

    async def sentences():
        yield "好。"

    await asyncio.wait_for(speech.say_sentences(sentences()), timeout=30)
    assert voice.calls == ["好。"], voice.calls
