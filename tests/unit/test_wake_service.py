"""Calling the robot's name: waiting, waking, conversing, waiting again."""

import asyncio
import time
from types import SimpleNamespace

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.wake.base import Detection
from reachy_claw.wake.listener import WakeListener
from reachy_claw.wake.service import WakeService


class FiresAfter:
    """A detector that hears its name after a number of frames."""

    def __init__(self, frames: int = 5, phrase: str = "你好小智"):
        self.after, self.phrase, self.seen = frames, phrase, 0
        self.keywords = [SimpleNamespace(label=phrase)]

    name = "fires-after"
    sample_rate = 16000
    frame_samples = 320

    def feed(self, frame):
        self.seen += 1
        if self.seen == self.after:
            return Detection(self.phrase, 1.0, time.monotonic())
        return None

    def reset(self):
        self.seen = 0


class NeverFires(FiresAfter):
    def feed(self, frame):
        self.seen += 1
        return None


async def _controller():
    controller = ReachyController(Config(), FakeBackend())
    await controller.connection.connect()
    return controller


def _settings(**overrides):
    base = dict(enabled=True, keywords="n ǐ h ǎo x iǎo zh ì @你好小智",
                threshold=0.25, reply="我在")
    base.update(overrides)
    return SimpleNamespace(**base)


async def _until(predicate, seconds=3.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


async def test_the_listener_steps_aside_for_a_turn_and_comes_back():
    """Two readers on one stream each get half of every sentence and neither
    says so. A foreground listen must have the stream to itself."""
    controller = await _controller()
    listener = WakeListener(controller, NeverFires(), poll_interval_s=0.002)
    background = asyncio.ensure_future(listener.run(duration_s=4.0))
    await _until(lambda: listener.stats.frames > 3)

    began = time.monotonic()
    result = await controller.listen(1.0)
    waited = time.monotonic() - began

    assert result.ok and result.data["recorded_s"] > 0
    assert listener.stats.yields >= 1, "the wake listener kept recording through the turn"
    assert waited < 1.9, "the turn waited for the backstop timeout instead of a prompt yield"

    frames_after_turn = listener.stats.frames
    assert await _until(lambda: listener.stats.frames > frames_after_turn + 3), \
        "the wake listener never came back"
    listener.stop()
    await background
    await controller.arbiter.close()


async def test_switched_off_it_does_not_touch_the_microphone():
    controller = await _controller()
    talk = SimpleNamespace(running=False)
    built = []
    service = WakeService(controller, talk, lambda: _settings(enabled=False),
                          open_conversation=None,
                          detector_factory=lambda s: built.append(s) or NeverFires(),
                          poll_s=0.02)
    service.start()
    await asyncio.sleep(0.2)
    assert service.state == "off" and not built
    assert not controller.connection.backend.recording
    await service.stop()
    await controller.arbiter.close()


async def test_hearing_its_name_starts_a_conversation_then_it_waits_again():
    controller = await _controller()
    talk = SimpleNamespace(running=False)
    opened = []

    async def open_conversation():
        opened.append(time.monotonic())
        talk.running = True
        return None

    said = []
    original = controller.speech.say_prepared

    async def say_prepared(text):
        said.append(text)
        return await original(text)

    controller.speech.say_prepared = say_prepared
    service = WakeService(controller, talk, lambda: _settings(), open_conversation,
                          detector_factory=lambda s: FiresAfter(), poll_s=0.02)
    service.start()

    assert await _until(lambda: opened), "woken, but no conversation started"
    assert said == ["我在"]
    assert service.last.phrase == "你好小智" and service.wakes == 1
    assert await _until(lambda: service.state == "conversing")
    assert not controller.connection.backend.recording, \
        "still listening for its name during the conversation"

    talk.running = False                  # the conversation ends on its own
    assert await _until(lambda: service.state == "waiting"), "never went back to waiting"
    await service.stop()
    await controller.arbiter.close()


async def test_a_conversation_started_by_the_button_pauses_the_waiting():
    controller = await _controller()
    talk = SimpleNamespace(running=False)
    service = WakeService(controller, talk, lambda: _settings(), open_conversation=None,
                          detector_factory=lambda s: NeverFires(), poll_s=0.02)
    service.start()
    assert await _until(lambda: service.state == "waiting")

    talk.running = True
    assert await _until(lambda: service.state == "conversing")
    await service.stop()
    await controller.arbiter.close()


async def test_bad_phrases_are_an_error_on_the_page_and_the_service_keeps_going():
    """The native library would abort the process; the service must survive the
    setting and pick up the fix without a restart."""
    from reachy_claw.wake.sherpa_engine import KeywordError

    controller = await _controller()
    talk = SimpleNamespace(running=False)
    current = {"settings": _settings(keywords="x iǎo zzz @坏的")}

    def factory(settings):
        if "zzz" in settings.keywords:
            raise KeywordError("唤醒词「坏的」里有模型不认识的发音单元 ['zzz']")
        return NeverFires()

    service = WakeService(controller, talk, lambda: current["settings"],
                          open_conversation=None, detector_factory=factory, poll_s=0.02)
    service.start()
    assert await _until(lambda: service.state == "error")
    assert "zzz" in service.status()["error"]

    current["settings"] = _settings()
    assert await _until(lambda: service.state == "waiting"), "a fixed setting was not picked up"
    await service.stop()
    await controller.arbiter.close()


async def test_changing_the_phrases_rebuilds_the_detector_without_a_restart():
    controller = await _controller()
    talk = SimpleNamespace(running=False)
    current = {"settings": _settings()}
    built = []

    def factory(settings):
        built.append(settings.keywords)
        return NeverFires()

    service = WakeService(controller, talk, lambda: current["settings"],
                          open_conversation=None, detector_factory=factory, poll_s=0.02)
    service.start()
    assert await _until(lambda: service.state == "waiting")
    current["settings"] = _settings(keywords="x iǎo zh ì t óng x ué @小智同学")
    assert await _until(lambda: len(built) == 2), "kept listening with the old phrases"
    await service.stop()
    await controller.arbiter.close()


async def test_a_failed_conversation_start_is_reported_not_swallowed():
    controller = await _controller()
    talk = SimpleNamespace(running=False)

    async def open_conversation():
        return "对话模型没有配置 API Key。"

    service = WakeService(controller, talk, lambda: _settings(reply=""), open_conversation,
                          detector_factory=lambda s: FiresAfter(), poll_s=0.02)
    service.start()
    assert await _until(lambda: service.wakes >= 1)
    assert await _until(lambda: service.state == "waiting")
    # Still there after it went back to waiting — the moment the page polls.
    await asyncio.sleep(0.1)
    assert "API Key" in service.status()["wake_failure"]
    await service.stop()
    await controller.arbiter.close()
