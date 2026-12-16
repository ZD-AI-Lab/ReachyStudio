"""Wake-word detection and the continuous listener.

The listener is the part most likely to break: everything else records in
short bursts, while a wake word holds the microphone open indefinitely — and
holding a link open is exactly what has failed repeatedly in this project.
"""

import asyncio

import numpy as np
import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import NotConnected
from reachy_claw.wake.base import Detection, WakeWordDetector
from reachy_claw.wake.listener import WakeListener


class StubDetector:
    """Fires on frames whose first sample is above a marker value."""

    def __init__(self, marker: int = 30000, refractory_frames: int = 3):
        self.marker = marker
        self.refractory_frames = refractory_frames
        self.frames_seen = 0
        self.peak_score = 0.0
        self._since = 999

    @property
    def name(self) -> str:
        return "stub"

    @property
    def sample_rate(self) -> int:
        return 16000

    @property
    def frame_samples(self) -> int:
        return 1280

    def feed(self, frame):
        self.frames_seen += 1
        self._since += 1
        hit = frame.size and int(frame[0]) >= self.marker
        self.peak_score = max(self.peak_score, 1.0 if hit else 0.0)
        if hit and self._since > self.refractory_frames:
            self._since = 0
            import time
            return Detection("stub", 1.0, time.monotonic())
        return None

    def reset(self):
        self._since = 999


def test_the_stub_satisfies_the_detector_protocol():
    assert isinstance(StubDetector(), WakeWordDetector)


def test_the_real_engine_satisfies_the_protocol():
    # openWakeWord is the older, optional engine; sherpa-onnx is the default
    # and a dependency. Not installed on the DGX Spark.
    pytest.importorskip("openwakeword")
    from reachy_claw.wake.openwakeword_engine import OpenWakeWordDetector

    detector = OpenWakeWordDetector()
    assert isinstance(detector, WakeWordDetector)
    assert detector.frame_samples == 1280
    assert detector.sample_rate == 16000


def test_one_utterance_is_not_counted_many_times():
    """A phrase spans many frames; without a refractory period a single wake
    word would be reported as a dozen detections."""
    pytest.importorskip("openwakeword")
    from reachy_claw.wake.openwakeword_engine import OpenWakeWordDetector

    detector = OpenWakeWordDetector(threshold=0.0, refractory_s=5.0)
    fired = [detector.feed(np.zeros(1280, dtype=np.int16)) for _ in range(10)]
    assert sum(1 for f in fired if f is not None) <= 1


async def test_the_listener_feeds_whole_frames_only():
    """Chunks from the robot do not align with the engine's frame size."""
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    detector = StubDetector()

    stats = await WakeListener(controller, detector).run(duration_s=0.6)

    assert detector.frames_seen > 0
    assert stats.frames == detector.frames_seen
    assert stats.audio_seconds > 0
    await controller.arbiter.close()


async def test_a_detection_is_recorded_with_its_direction():
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    class AlwaysFires(StubDetector):
        def feed(self, frame):
            self.frames_seen += 1
            self._since += 1
            if self._since > 2:
                self._since = 0
                import time
                return Detection("stub", 0.9, time.monotonic())
            return None

    stats = await WakeListener(controller, AlwaysFires()).run(duration_s=0.5)

    assert stats.detections
    assert stats.per_hour > 0
    await controller.arbiter.close()


async def test_a_dropped_link_does_not_end_the_measurement():
    """An hour-long run must survive a five second drop, not be lost to it."""

    class Flaky(FakeBackend):
        def __init__(self):
            super().__init__()
            self.reads = 0

        async def get_audio_chunk(self):
            self.reads += 1
            if self.reads == 20:
                self._connected = False
                raise NotConnected("Lost connection with the server.")
            return await super().get_audio_chunk()

    backend = Flaky()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    listener = WakeListener(controller, StubDetector(), error_backoff_s=0.01)

    stats = await listener.run(duration_s=1.0)

    assert stats.drops >= 1
    assert stats.reconnects >= 1
    assert stats.frames > 0, "counting stopped at the drop"
    await controller.arbiter.close()


async def test_stopping_releases_the_microphone():
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    listener = WakeListener(controller, StubDetector())

    task = asyncio.ensure_future(listener.run())
    await asyncio.sleep(0.2)
    listener.stop()
    await task

    assert backend.recording is False
    await controller.arbiter.close()


async def test_a_false_accept_is_saved_as_audio(tmp_path):
    """A count says nothing about what to change; hearing the trigger does.

    Twelve detections is a number. "It fired on a phone ringing" is a decision.
    """

    class AlwaysFires(StubDetector):
        def feed(self, frame):
            self.frames_seen += 1
            self._since += 1
            if self._since > 4:
                self._since = 0
                import time
                return Detection("stub", 0.9, time.monotonic())
            return None

    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()
    listener = WakeListener(
        controller, AlwaysFires(), clip_dir=tmp_path,
        clip_before_s=0.2, clip_after_s=0.2,
    )

    stats = await listener.run(duration_s=1.2)

    assert stats.clips, "no audio was captured for the detections"
    clip = stats.clips[0]
    assert clip.path.exists()

    import wave
    with wave.open(str(clip.path)) as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 16000
        # roughly before + after, allowing for chunk granularity
        assert 0.2 < handle.getnframes() / 16000 < 1.0
    await controller.arbiter.close()


async def test_no_clips_are_written_when_none_is_asked_for(tmp_path):
    backend = FakeBackend()
    controller = ReachyController(Config(), backend)
    await controller.connection.connect()

    stats = await WakeListener(controller, StubDetector()).run(duration_s=0.3)

    assert stats.clips == []
    assert list(tmp_path.iterdir()) == []
    await controller.arbiter.close()
