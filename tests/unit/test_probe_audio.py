"""Silent acceptance recordings must preserve the actual playback duration."""

import importlib
from pathlib import Path
import wave

import numpy as np

from reachy_claw.audio.sink import AudioSink


async def test_recorded_audio_matches_sink_duration_on_a_stereo_device(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "probe"))
    Recorder = importlib.import_module("head_stutter_benchmark").Recorder
    backend = Recorder(capture=True)
    assert backend.audio_channels == 2
    sink = AudioSink(backend, warmup_s=0)

    async def audio():
        # A short real-time sample keeps the test fast while exercising the
        # same conversion/delivery path as the live silent probe.
        yield np.zeros(1600, dtype="<i2").tobytes()

    result = await sink.play(audio(), source_rate=16000)
    path = tmp_path / "recording.wav"
    backend.save(path)
    with wave.open(str(path), "rb") as recording:
        assert recording.getnchannels() == 1
        assert recording.getnframes() / recording.getframerate() == result.audio_seconds
    await sink.close()
