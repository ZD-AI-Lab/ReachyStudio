"""Cloud recognition, its wire format, and the fallback that keeps the robot
hearing when the network does not cooperate."""

import gzip
import json

import numpy as np
import pytest

from reachy_claw.audio.asr.base import ASRProvider, Transcript
from reachy_claw.audio.asr.doubao import (
    CLIENT_AUDIO_ONLY, CLIENT_FULL_REQUEST, GZIP, HAS_SEQUENCE,
    LAST_NO_SEQUENCE, NO_SEQUENCE, SERVER_FULL_RESPONSE,
    DoubaoASR, DoubaoASRError, _pack, _unpack,
)
from reachy_claw.audio.asr.fake import FakeASR
from reachy_claw.audio.asr.fallback import FallbackASR
from reachy_claw.core.config import Config
from reachy_claw.mcp.server import build_asr


def _asr(**kw) -> DoubaoASR:
    defaults = dict(endpoint="wss://example", resource_id="res", api_key="k")
    return DoubaoASR(**{**defaults, **kw})


def test_it_satisfies_the_provider_protocol():
    assert isinstance(_asr(), ASRProvider)


def test_the_required_sequence_header_is_sent():
    """X-Api-Sequence is mandatory and always -1; without it the handshake
    is rejected."""
    assert _asr()._headers()["X-Api-Sequence"] == "-1"


def test_the_default_resource_id_is_the_2_0_tier():
    """1.0 uses volc.bigasr.*; sending that against a 2.0 subscription fails
    with a resource mismatch."""
    from reachy_claw.core.config import Config

    assert Config().audio.doubao_asr_resource_id == "volc.seedasr.sauc.duration"


def test_language_is_not_sent_to_the_streaming_endpoint():
    """Only the non-streaming endpoint accepts it."""
    import gzip as _gzip
    import json as _json

    payload = _unpack(_asr(language="zh-CN")._start_request()).payload
    request = _json.loads(payload)
    assert "language" not in request["request"]
    assert "language" not in request["audio"]
    assert request["request"]["model_name"] == "bigmodel"


def test_the_two_auth_schemes_are_exclusive():
    """Sending both makes the service validate as legacy and reject —
    the same trap already hit on the TTS side."""
    new = _asr()._headers()
    assert "X-Api-Key" in new
    assert "X-Api-App-Key" not in new

    legacy = _asr(api_key="", app_id="app", access_token="tok")._headers()
    assert {"X-Api-App-Key", "X-Api-Access-Key"} <= set(legacy)
    assert "X-Api-Key" not in legacy

    both = _asr(app_id="app", access_token="tok")._headers()
    assert "X-Api-Key" in both and "X-Api-App-Key" not in both


def test_missing_credentials_are_rejected_with_advice():
    with pytest.raises(DoubaoASRError) as exc:
        _asr(api_key="")
    assert "doubao_asr_api_key" in str(exc.value)


class TestWireFormat:
    def test_a_frame_survives_a_round_trip(self):
        payload = json.dumps({"hello": "世界"}).encode()
        frame = _unpack(_pack(CLIENT_FULL_REQUEST, NO_SEQUENCE, payload, is_json=True))
        assert frame.payload == payload
        assert frame.message_type == CLIENT_FULL_REQUEST

    def test_audio_frames_are_compressed(self):
        audio = b"\x00\x01" * 2000
        packed = _pack(CLIENT_AUDIO_ONLY, NO_SEQUENCE, audio, is_json=False)
        assert len(packed) < len(audio), "audio should be gzipped on the wire"
        assert _unpack(packed).payload == audio

    def test_the_last_audio_packet_is_flagged(self):
        packed = _pack(CLIENT_AUDIO_ONLY, LAST_NO_SEQUENCE, b"\x00\x01", is_json=False)
        assert packed[1] & 0x0F == LAST_NO_SEQUENCE

    def test_a_final_packet_carries_no_sequence_number(self):
        """The two flag bits are independent: 0b0010 marks the last packet and
        says there is no sequence number. Reading one where none exists shifts
        the payload length by four bytes and turns the frame into noise."""
        payload = b"\xaa\xbb" * 50
        packed = _pack(CLIENT_AUDIO_ONLY, LAST_NO_SEQUENCE, payload, is_json=False)
        assert _unpack(packed).payload == payload

    def test_a_frame_that_does_carry_a_sequence_is_read_past_it(self):
        import gzip as _gzip
        body = _gzip.compress(rb'{"result":{"text":"\u4f60\u597d"}}')
        frame = (
            bytes([0x11, (0b1001 << 4) | HAS_SEQUENCE, 0x11, 0x00])
            + (1).to_bytes(4, "big")            # sequence number
            + len(body).to_bytes(4, "big")
            + body
        )
        assert DoubaoASR._extract_text(_unpack(frame).payload) == "你好"

    def test_the_header_declares_gzip_and_json(self):
        packed = _pack(CLIENT_FULL_REQUEST, NO_SEQUENCE, b"{}", is_json=True)
        assert packed[2] & 0x0F == GZIP

    def test_a_truncated_frame_is_rejected(self):
        with pytest.raises(DoubaoASRError, match="truncated"):
            _unpack(b"\x11\x91")


class TestResponseParsing:
    @staticmethod
    def _text(payload: dict) -> str:
        return DoubaoASR._extract_text(json.dumps(payload).encode())

    def test_a_plain_result(self):
        assert self._text({"result": {"text": "你好"}}) == "你好"

    def test_utterances_are_joined(self):
        payload = {"result": {"utterances": [{"text": "你好"}, {"text": "世界"}]}}
        assert self._text(payload) == "你好 世界"

    def test_a_list_result(self):
        assert self._text({"result": [{"text": "一"}, {"text": "二"}]}) == "一 二"

    def test_an_empty_response_is_empty_not_an_error(self):
        assert self._text({"result": {}}) == ""

    def test_unparseable_payloads_do_not_raise(self):
        assert DoubaoASR._extract_text(b"\x00\x01\x02") == ""


class TestFallback:
    """With both ears and mouth in the cloud, bad wifi leaves the robot deaf
    and mute at once. The local engine already exists; keeping it costs
    nothing and turns an outage into degraded accuracy."""

    class Unreachable:
        name = "unreachable"
        sample_rate = 16000

        async def transcribe(self, audio, rate):
            raise ConnectionError("network is down")

        async def aclose(self):
            pass

    class HeardNothing:
        name = "quiet"
        sample_rate = 16000
        calls = 0

        async def transcribe(self, audio, rate):
            type(self).calls += 1
            return Transcript(text="", duration_s=1.0)

        async def aclose(self):
            pass

    async def test_an_unreachable_primary_falls_through(self):
        backup = FakeASR("本地听到的")
        chain = FallbackASR(self.Unreachable(), backup)

        result = await chain.transcribe(np.zeros(16000, dtype=np.float32), 16000)

        assert result.text == ""      # silence in, silence out
        assert chain.fell_back == 1

    async def test_real_audio_reaches_the_backup(self):
        backup = FakeASR("本地听到的")
        chain = FallbackASR(self.Unreachable(), backup)
        speech = (np.random.default_rng(0).normal(0, 0.2, 16000)).astype(np.float32)

        result = await chain.transcribe(speech, 16000)

        assert result.text == "本地听到的"
        assert chain.fell_back == 1

    async def test_hearing_nothing_is_not_a_reason_to_retry_elsewhere(self):
        """A recogniser that answered and heard silence has done its job."""
        primary = self.HeardNothing()
        backup = FakeASR("不应该被调用")
        chain = FallbackASR(primary, backup)

        result = await chain.transcribe(np.zeros(16000, dtype=np.float32), 16000)

        assert result.text == ""
        assert chain.fell_back == 0

    def test_mismatched_sample_rates_are_refused(self):
        class Wrong(FakeASR):
            @property
            def sample_rate(self):
                return 24000

        chain = FallbackASR(FakeASR(), Wrong())
        with pytest.raises(ValueError, match="24000"):
            _ = chain.sample_rate


class TestProviderSelection:
    def test_cloud_with_a_local_fallback(self):
        cfg = Config()
        cfg.audio.asr_provider = "doubao"
        cfg.audio.doubao_asr_api_key = "k"
        cfg.audio.asr_fallback = "whisper"
        assert "→" in build_asr(cfg).name

    def test_no_fallback_when_none_is_configured(self):
        cfg = Config()
        cfg.audio.asr_provider = "doubao"
        cfg.audio.doubao_asr_api_key = "k"
        cfg.audio.asr_fallback = ""
        assert build_asr(cfg).name == "doubao-asr"

    def test_a_provider_does_not_fall_back_to_itself(self):
        cfg = Config()
        cfg.audio.asr_provider = "whisper"
        cfg.audio.asr_fallback = "whisper"
        assert "→" not in build_asr(cfg).name

    def test_an_unusable_fallback_does_not_break_the_primary(self):
        cfg = Config()
        cfg.audio.asr_provider = "whisper"
        cfg.audio.asr_fallback = "doubao"     # no credentials configured
        assert "whisper" in build_asr(cfg).name


class TestClosureHandling:
    """The service closes the socket once it has acknowledged the final
    packet. Treating that as a failure turned a completed recognition into
    "Doubao ASR request failed: received 1000 (OK) finish last sequence"."""

    @staticmethod
    async def _run(frames, close_exc):
        import numpy as np
        import websockets.exceptions as ws_errors

        sent = []

        class _Socket:
            async def send(self, data):
                sent.append(data)

            async def recv(self):
                if frames:
                    return frames.pop(0)
                raise close_exc

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

        import contextlib

        provider = _asr()

        @contextlib.asynccontextmanager
        async def fake_connect(*_a, **_kw):
            yield _Socket()

        import websockets

        original = websockets.connect
        websockets.connect = fake_connect
        try:
            return await provider.transcribe(np.zeros(1600, np.float32), 16000)
        finally:
            websockets.connect = original

    async def test_a_normal_closure_ends_the_answer(self):
        import gzip as _gzip
        import websockets.exceptions as ws_errors
        from websockets.frames import Close

        body = _gzip.compress(json.dumps({"result": {"text": "你好"}}).encode())
        frame = (
            bytes([0x11, (SERVER_FULL_RESPONSE << 4) | 0, 0x11, 0x00])
            + len(body).to_bytes(4, "big") + body
        )
        closed = ws_errors.ConnectionClosedOK(
            Close(1000, "finish last sequence"), None
        )

        result = await self._run([b"ack", frame], closed)

        assert result.text == "你好"

    async def test_an_abnormal_closure_still_raises(self):
        import websockets.exceptions as ws_errors
        from websockets.frames import Close

        closed = ws_errors.ConnectionClosedError(Close(1006, "gone"), None)
        with pytest.raises(DoubaoASRError):
            await self._run([b"ack"], closed)


def test_the_local_fallback_picks_an_engine_the_machine_can_run(monkeypatch):
    """On the exhibition laptop the fallback would have been dead.

    "whisper" resolved to mlx-whisper, which is Apple Silicon only. On Intel
    the package cannot install, so a machine configured with a local fallback
    would have had none — leaving recognition, thinking, seeing and speaking
    every one of them dependent on a venue's network.
    """
    import builtins

    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_asr

    config = Config()
    real_import = builtins.__import__

    def no_mlx(name, *args, **kwargs):
        if name == "mlx_whisper":
            raise ImportError("no mlx on this machine")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_mlx)
    engine = _one_asr(config, "whisper")
    assert type(engine).__name__ == "FasterWhisperASR", (
        f"a machine without mlx got {type(engine).__name__}"
    )


def test_an_apple_silicon_setting_does_not_send_intel_downloading_nonsense():
    """The database travels with the bundle, and it says mlx-community/…

    faster-whisper cannot load an MLX repo. Left alone it would download one
    and fail at the stand rather than at install time.
    """
    from reachy_claw.audio.asr.whisper_faster import FasterWhisperASR

    engine = FasterWhisperASR("mlx-community/whisper-small-mlx")
    assert engine.name == "faster-whisper:small"


def test_a_model_on_disk_is_described_before_it_is_loaded(tmp_path):
    """A whisper.cpp .bin is not a CTranslate2 model however it is named, and
    finding that out from a stack trace at a stand is the wrong time."""
    from reachy_claw.audio.asr.whisper_faster import describe_model

    ggml = tmp_path / "ggml-small.bin"
    ggml.write_bytes(b"not a ctranslate2 model")
    assert "不是目录" in describe_model(str(ggml))

    good = tmp_path / "ct2-small"
    good.mkdir()
    (good / "model.bin").write_bytes(b"x")
    assert "CTranslate2 模型目录" in describe_model(str(good))

    assert "下载" in describe_model("small")
