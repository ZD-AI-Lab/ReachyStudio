"""The deployed voice must say the requested text, not its reference clip."""

import numpy as np
import pytest
import sys
import asyncio
import threading
from types import SimpleNamespace

from deploy import cosyvoice_service as service


def test_flow_workspace_follows_actual_shapes_and_reuses_capacity():
    allocations = []

    def empty(size, **kwargs):
        allocations.append(size)
        return SimpleNamespace(numel=lambda: size, data_ptr=lambda: len(allocations) * 256)

    class Context:
        frames = 0

        def set_input_shape(self, name, shape):
            if shape[-1] > 6000:
                return False
            self.frames = shape[-1]
            return True

        def update_device_memory_size_for_shapes(self):
            return self.frames * 256

        def execute_async_v3(self, stream):
            assert self.device_memory > 0
            return True

    adapter = service._FlowContext(Context(), SimpleNamespace(empty=empty, uint8="uint8"), "cuda")
    for frames in (100, 100, 50, 200):
        adapter.set_input_shape("x", (2, 80, frames))
        assert adapter.execute_async_v3(1)
    assert allocations == [25600, 51200]
    with pytest.raises(RuntimeError, match="rejected shape"):
        adapter.set_input_shape("x", (2, 80, 6001))


async def test_disconnect_keeps_model_owned_until_the_worker_finishes(monkeypatch):
    release = threading.Event()
    second_started = threading.Event()
    monkeypatch.setattr(service, "_speaking", asyncio.Lock())
    monkeypatch.setattr(service, "_workers", set())
    monkeypatch.setattr(service, "_voices", {"robot": ("", "")})

    def chunks(text, *args):
        yield b"\x00\x00"
        if text == "first":
            assert release.wait(2)
        else:
            second_started.set()

    monkeypatch.setattr(service, "_chunks", chunks)
    first = (await service.tts(service.Ask(text="first"))).body_iterator
    assert await anext(first) == b"\x00\x00"
    await first.aclose()
    second = (await service.tts(service.Ask(text="second"))).body_iterator
    waiting = asyncio.create_task(anext(second))
    try:
        await asyncio.sleep(0.02)
        assert service._speaking.locked()
        assert not waiting.done()
        release.set()
        assert await asyncio.wait_for(waiting, 1) == b"\x00\x00"
        assert [chunk async for chunk in second] == []
        assert second_started.is_set()
        assert not service._speaking.locked()
    finally:
        release.set()
        await second.aclose()
        await asyncio.gather(*service._workers)


async def test_disconnect_unblocks_a_full_delivery_queue(monkeypatch):
    reached_full = threading.Event()
    monkeypatch.setattr(service, "_speaking", asyncio.Lock())
    monkeypatch.setattr(service, "_workers", set())
    monkeypatch.setattr(service, "_voices", {"robot": ("", "")})

    def chunks(*args):
        for index in range(30):
            if index == 9:
                reached_full.set()
            yield b"\x00\x00"

    monkeypatch.setattr(service, "_chunks", chunks)
    audio = (await service.tts(service.Ask(text="long"))).body_iterator
    await anext(audio)
    assert await asyncio.to_thread(reached_full.wait, 1)
    await audio.aclose()
    await asyncio.wait_for(asyncio.gather(*service._workers), 1)
    assert not service._speaking.locked()


@pytest.mark.parametrize("failure", ["", "install", "warmup"])
async def test_acceleration_failure_restores_the_original_voice_path(monkeypatch, tmp_path, failure):
    original = object()
    decoder = SimpleNamespace(estimator=original)
    model = SimpleNamespace(sample_rate=24000)
    model.model = SimpleNamespace(flow=SimpleNamespace(decoder=decoder), llm_end_dict={})
    monkeypatch.setitem(sys.modules, "cosyvoice.cli.cosyvoice",
                        SimpleNamespace(CosyVoice3=lambda **kwargs: model))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)))
    engine = tmp_path / "flow.plan"
    engine.write_bytes(b"test engine")
    monkeypatch.setattr(service, "FLOW_ENGINE", str(engine))
    monkeypatch.setattr(service, "_model", None)
    monkeypatch.setattr(service, "_flow_backend", "torch")
    monkeypatch.setattr(service, "_flow_error", "")
    monkeypatch.setattr(service, "_register", lambda *args: None)

    def install():
        if failure == "install":
            raise RuntimeError("incompatible engine")
        decoder.estimator = "accelerated"
        return original

    attempts = []

    def chunks(*args):
        attempts.append(decoder.estimator)
        if failure == "warmup" and decoder.estimator == "accelerated":
            raise RuntimeError("invalid accelerated audio")
        yield b"\x00\x00"

    monkeypatch.setattr(service, "_install_flow_engine", install)
    monkeypatch.setattr(service, "_chunks", chunks)
    await service._load()
    if failure:
        assert decoder.estimator is original
        assert service._flow_backend == "torch"
        assert service._flow_error
        assert attempts[-1] is original
    else:
        assert service._flow_backend == "tensorrt-fp32"
        assert service._flow_error == ""
        assert attempts == ["accelerated"]


def test_plain_cloned_speech_does_not_feed_reference_transcript_to_model(monkeypatch):
    class Frontend:
        def frontend_instruct2(self, text, prompt, path, rate, speaker):
            assert path == ""
            assert speaker == "cloned"
            return {"text": text, "text_len": len(text),
                    "prompt_text": "训练时说的句子", "prompt_text_len": 99}

        def _extract_text_token(self, text):
            return text, len(text)

    class Model:
        def __init__(self):
            self.frontend = Frontend()
            self.sample_rate = 24000
            self.received = None
            self.model = self

        def tts(self, **kwargs):
            self.received = kwargs
            class Samples:
                def squeeze(self, axis):
                    return self

                def cpu(self):
                    return self

                def numpy(self):
                    return np.zeros(8, dtype=np.float32)

            yield {"tts_speech": Samples()}

        def inference_zero_shot(self, *args, **kwargs):
            raise AssertionError("reference transcript leaked into synthesis")

    model = Model()
    monkeypatch.setattr(service, "_model", model)
    monkeypatch.setattr(service, "_voices", {"cloned": ("/voice.wav", "训练时说的句子")})
    monkeypatch.setattr(service, "_told", {})

    assert len(list(service._chunks("现在要说的内容", "", "cloned", 1.0))) == 1
    assert model.received["text"] == "现在要说的内容"
    assert "训练时说的句子" not in model.received["prompt_text"]
    assert model.received["prompt_text_len"] == len(model.received["prompt_text"])
    assert service.MARKER in model.received["prompt_text"]


def test_each_sentence_starts_with_the_small_hop_even_after_a_long_sentence(monkeypatch):
    class Samples:
        def squeeze(self, axis):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.zeros(8, dtype=np.float32)

    class Model:
        token_hop_len = service.TOKEN_HOP_LEN * 4

        def tts(self, **kwargs):
            assert self.token_hop_len == service.TOKEN_HOP_LEN
            self.token_hop_len *= 4
            yield {"tts_speech": Samples()}

    model = Model()
    model.model = model
    model.frontend = type("Frontend", (), {
        "_extract_text_token": staticmethod(lambda text: (text, len(text))),
    })()
    monkeypatch.setattr(service, "_model", model)
    monkeypatch.setattr(service, "_prepared", lambda *args: {})

    for text in ("这是一段长故事。", "接着说下一句。"):
        list(service._chunks(text, "", "cloned", 1.0))
        assert model.token_hop_len == service.TOKEN_HOP_LEN


def test_registered_features_are_reused_without_reusing_reference_words(monkeypatch):
    calls = []

    class Frontend:
        def frontend_instruct2(self, text, prompt, path, rate, speaker):
            assert path == "" and speaker == "cloned"
            calls.append(speaker)
            return {"text": text, "text_len": 1, "flow_embedding": "cached",
                    "prompt_text": "不应该念出的参考文本", "prompt_text_len": 100}

        def _extract_text_token(self, text):
            return text, len(text)

    model = type("Model", (), {"frontend": Frontend(), "sample_rate": 24000})()
    monkeypatch.setattr(service, "_model", model)
    monkeypatch.setattr(service, "_told", {})
    for instruction in ("", "用开心的语气说", ""):
        prepared = service._prepared("cloned", instruction)
        assert prepared["flow_embedding"] == "cached"
        assert prepared["prompt_text"] == f"{service.SYSTEM} {instruction}{service.MARKER}"
        assert "text" not in prepared
    assert len(calls) == 2


def test_fast_reference_keeps_full_speaker_identity_and_aligned_acoustic_frames(monkeypatch):
    flow = type("Flow", (), {"input_frame_rate": 25, "token_mel_ratio": 2})()
    model = type("Model", (), {"model": type("Inner", (), {"flow": flow})()})()
    monkeypatch.setattr(service, "_model", model)
    features = {
        "flow_prompt_speech_token": np.arange(375).reshape(1, -1),
        "flow_prompt_speech_token_len": np.array([375]),
        "prompt_speech_feat": np.zeros((1, 750, 80)),
        "prompt_speech_feat_len": np.array([750]),
        "flow_embedding": object(), "llm_embedding": object(),
    }
    limited = service._limit_reference(features, 5)
    assert limited["flow_prompt_speech_token"].shape == (1, 125)
    assert limited["prompt_speech_feat"].shape == (1, 250, 80)
    assert limited["flow_prompt_speech_token_len"].tolist() == [125]
    assert limited["prompt_speech_feat_len"].tolist() == [250]
    assert limited["flow_embedding"] is features["flow_embedding"]
    assert limited["llm_embedding"] is features["llm_embedding"]
    assert features["flow_prompt_speech_token_len"].tolist() == [375]
    assert features["prompt_speech_feat_len"].tolist() == [750]
    # A reference already shorter than the limit is kept at its real length.
    shorter = service._limit_reference(limited, 8)
    assert shorter["flow_prompt_speech_token_len"].tolist() == [125]
