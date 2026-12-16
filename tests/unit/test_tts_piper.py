"""The voice for a Linux machine with no network.

Until now the fallback was macOS `say`, which meant this robot could hear and
not answer whenever the network went — measured on the DGX Spark, where every
cloud path is one Wi-Fi hiccup from silence.

What has to hold, beyond making a sound at all: the audio arrives at 16 kHz
mono, because `FallbackTTS` refuses a backup whose rate differs from the
primary's and the sink is told the rate once, before a word is synthesised.
"""

from __future__ import annotations

import numpy as np
import pytest

from reachy_claw.audio.tts.piper import SAMPLE_RATE, PiperTTS, PiperTTSError, find_voice


class _Chunk:
    def __init__(self, raw: bytes) -> None:
        self.audio_int16_bytes = raw


class _Voice:
    """A Piper voice that writes a ramp at its own rate, like the real one."""

    def __init__(self, rate: int = 22050, seconds: float = 1.0) -> None:
        self.config = type("Config", (), {"sample_rate": rate})()
        self._samples = int(rate * seconds)
        self.asked: list[str] = []

    def synthesize(self, text: str):
        self.asked.append(text)
        ramp = np.linspace(-8000, 8000, self._samples).astype("<i2")
        half = len(ramp) // 2
        yield _Chunk(ramp[:half].tobytes())
        yield _Chunk(ramp[half:].tobytes())


def _provider(tmp_path, voice: _Voice) -> PiperTTS:
    model = tmp_path / "zh_CN-test-medium.onnx"
    model.write_bytes(b"not really a model")
    provider = PiperTTS(str(model))
    provider._voice = voice              # already "loaded"
    return provider


async def _said(provider, text: str) -> bytes:
    return b"".join([chunk async for chunk in provider.stream(text)])


async def test_it_speaks_at_the_rate_the_sink_was_promised(tmp_path):
    """22.05 kHz in, 16 kHz out. A mismatch would play the fallback at the
    wrong speed at exactly the moment things are already going badly."""
    provider = _provider(tmp_path, _Voice(rate=22050, seconds=1.0))

    raw = await _said(provider, "你好")

    assert provider.sample_rate == SAMPLE_RATE
    seconds = len(raw) / 2 / SAMPLE_RATE
    assert 0.95 < seconds < 1.05, "one second in, one second out"


async def test_a_voice_already_at_16k_is_passed_through(tmp_path):
    provider = _provider(tmp_path, _Voice(rate=SAMPLE_RATE, seconds=0.5))

    raw = await _said(provider, "你好")

    assert len(raw) == 2 * int(SAMPLE_RATE * 0.5)


async def test_it_arrives_in_pieces_rather_than_one_lump(tmp_path):
    """The speaker starts before the whole utterance is converted."""
    provider = _provider(tmp_path, _Voice(seconds=2.0))

    pieces = [chunk async for chunk in provider.stream("一句比较长的话")]

    assert len(pieces) > 1
    assert all(len(p) <= 3200 for p in pieces)


async def test_direction_is_ignored_rather_than_refused(tmp_path):
    """A provider that cannot take direction speaks flatly. Refusing to speak
    is a broken robot — and this one is already the second choice."""
    voice = _Voice()
    provider = _provider(tmp_path, voice)

    raw = await _said(provider, "你好")

    assert raw
    assert voice.asked == ["你好"]


async def test_nothing_to_say_makes_no_sound(tmp_path):
    provider = _provider(tmp_path, _Voice())

    assert await _said(provider, "   ") == b""


def test_a_machine_with_no_voice_file_says_which_setting_is_empty(tmp_path):
    with pytest.raises(PiperTTSError, match="audio.piper_model"):
        PiperTTS(str(tmp_path / "nothing-here.onnx"))


def test_a_voice_is_found_without_being_named(tmp_path):
    """The setting stays empty on a machine where the voice is where it
    always is."""
    (tmp_path / "zh" / "zh_CN").mkdir(parents=True)
    model = tmp_path / "zh" / "zh_CN" / "voice.onnx"
    model.write_bytes(b"x")

    assert find_voice(tmp_path) == model


def test_no_voice_directory_is_not_an_error(tmp_path):
    assert find_voice(tmp_path / "missing") is None


def test_linux_falls_back_to_something_it_actually_has():
    """The point of the whole file: `say` does not exist here."""
    import platform

    from reachy_claw.core.config import Config

    expected = "system" if platform.system() == "Darwin" else "piper"
    assert Config().audio.tts_fallback == expected


def test_the_console_can_choose_it():
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_tts

    config = Config()
    config.audio.piper_model = "/nowhere/voice.onnx"
    with pytest.raises(PiperTTSError):
        _one_tts(config, "piper")        # reached the provider, not the tone


def test_two_threads_asking_at_once_load_the_model_once(tmp_path, monkeypatch):
    """The filler lines are prepared from two places at the same moment — the
    conversation warms its own and the controller warms the robot's — and
    synthesis runs in worker threads. Each thread finding no voice loaded its
    own copy of a 63MB model, visible in the log as two loads in one second."""
    import threading
    import time

    import piper

    loads: list[str] = []
    ready = threading.Barrier(2)

    def slow_load(path: str):
        loads.append(path)
        time.sleep(0.05)        # the real one takes 0.7s; the window is real
        return _Voice()

    monkeypatch.setattr(piper.PiperVoice, "load", staticmethod(slow_load))
    model = tmp_path / "zh_CN-test-medium.onnx"
    model.write_bytes(b"not really a model")
    provider = PiperTTS(str(model))

    def load_it():
        ready.wait(timeout=5)
        provider._load()

    threads = [threading.Thread(target=load_it) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert len(loads) == 1, f"loaded the model {len(loads)} times"
