"""Break the backend under each subsystem and check the Bridge stays honest.

Every hardware defect found across Sprints 1-4b lived on a failure path, not a
happy path: a motion reported as successful when it never ran, an animation
respawned against a dead connection, audio pushed into a cold device, a
transcript invented from room noise. This suite attacks those paths directly.
"""

import asyncio

import numpy as np
import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import NotConnected
from reachy_claw.state.manager import State


def _config() -> Config:
    cfg = Config()
    cfg.vision.first_frame_timeout_s = 0.3
    cfg.timeouts.reconnect_backoff_s = [0.01, 0.01]
    return cfg


class DyingBackend(FakeBackend):
    """Fails one named operation; everything else keeps working."""

    def __init__(self, broken: str, **kw):
        super().__init__(**kw)
        self.broken = broken

    def _maybe_fail(self, op: str) -> None:
        if op == self.broken:
            raise NotConnected("Not connected to the robot")

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5):
        self._maybe_fail("motion")
        await super().goto(head, antennas, body_yaw, duration)

    async def get_frame(self):
        self._maybe_fail("camera")
        return await super().get_frame()

    async def push_audio(self, samples):
        self._maybe_fail("speaker")
        await super().push_audio(samples)

    async def get_audio_chunk(self):
        self._maybe_fail("mic")
        return await super().get_audio_chunk()


@pytest.mark.parametrize(
    "broken,call",
    [
        ("motion", lambda c: c.play_motion("nod")),
        ("camera", lambda c: c.capture_image()),
        ("speaker", lambda c: c.speak("你好")),
        ("mic", lambda c: c.listen(1.0)),
    ],
)
async def test_a_broken_subsystem_returns_a_failure_with_a_remedy(broken, call):
    controller = ReachyController(_config(), DyingBackend(broken))
    await controller.connection.connect()
    try:
        result = await call(controller)
        envelope = result[0] if isinstance(result, tuple) else result
        assert envelope.ok is False, f"{broken} failed but reported success"
        assert envelope.error.remedy, f"{broken} failure has no remedy"
    finally:
        await controller.camera.stop()
        await controller.arbiter.close()


@pytest.mark.parametrize("broken", ["motion", "camera", "speaker", "mic"])
async def test_one_broken_subsystem_does_not_take_down_the_others(broken):
    """A dead camera must not stop the robot nodding."""
    controller = ReachyController(_config(), DyingBackend(broken))
    await controller.connection.connect()
    await controller.camera.start()
    try:
        status = await controller.status()
        assert status.ok, "status must answer even with a broken subsystem"

        if broken != "motion":
            assert (await controller.play_motion("nod")).ok
        if broken != "camera":
            envelope, _ = await controller.capture_image()
            assert envelope.ok
    finally:
        await controller.camera.stop()
        await controller.arbiter.close()


@pytest.mark.parametrize("broken", ["motion", "camera", "speaker", "mic"])
async def test_a_failure_never_strands_the_state_machine(broken):
    """A stuck THINKING or SPEAKING state leaves the robot animating forever."""
    controller = ReachyController(_config(), DyingBackend(broken))
    await controller.connection.connect()
    try:
        for call in (
            lambda: controller.play_motion("nod"),
            lambda: controller.capture_image(),
            lambda: controller.speak("你好"),
            lambda: controller.listen(1.0),
        ):
            try:
                await call()
            except Exception:
                pass
        await controller.state.to_idle()
        assert controller.state.current is State.IDLE
    finally:
        await controller.camera.stop()
        await controller.arbiter.close()


async def test_a_backend_that_dies_mid_utterance_is_reported():
    class HalfDeadSpeaker(FakeBackend):
        def __init__(self):
            super().__init__()
            self.pushes = 0

        async def push_audio(self, samples):
            self.pushes += 1
            if self.pushes > 3:
                raise NotConnected("Not connected to the robot")
            await super().push_audio(samples)

    controller = ReachyController(_config(), HalfDeadSpeaker())
    await controller.connection.connect()
    result = await controller.speak("这是一句比较长的话，用来触发多次推流")

    assert result.ok is False
    assert result.error.remedy
    await controller.arbiter.close()


async def test_a_camera_that_recovers_starts_serving_again():
    class FlakyCamera(FakeBackend):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def get_frame(self):
            self.calls += 1
            if self.calls < 5:
                raise NotConnected("Not connected to the robot")
            return await super().get_frame()

    cfg = _config()
    cfg.vision.first_frame_timeout_s = 3.0
    controller = ReachyController(cfg, FlakyCamera())
    await controller.connection.connect()
    controller.camera._error_backoff_s = 0.05
    await controller.camera.start()
    try:
        envelope, jpeg = await controller.capture_image()
        assert envelope.ok, "the camera must recover once the backend does"
        assert jpeg is not None
    finally:
        await controller.camera.stop()
        await controller.arbiter.close()


async def test_slow_backend_does_not_freeze_the_event_loop():
    """Animations must keep running while a slow call is in flight."""

    class SlowBackend(FakeBackend):
        async def get_frame(self):
            await asyncio.sleep(0.2)
            return await super().get_frame()

    controller = ReachyController(_config(), SlowBackend())
    async with controller:
        await controller.state.enter(State.THINKING)
        ticks = 0
        started = asyncio.get_running_loop().time()
        while asyncio.get_running_loop().time() - started < 0.4:
            await asyncio.sleep(0.02)
            ticks += 1
        assert ticks > 10, "the event loop stalled behind a slow backend call"


class FlakyLink(FakeBackend):
    """Drops the link once, then accepts a reconnection."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.reconnects = 0

    def drop(self) -> None:
        self._connected = False

    async def connect(self) -> None:
        if self.connect_count:
            self.reconnects += 1
        await super().connect()


async def test_a_dropped_link_recovers_without_restarting_anything():
    """The spec's requirement for the connection manager, and the behaviour
    that was missing in practice: the reconnect machinery existed but only ran
    at startup, so a drop left every call answering "not connected" until the
    process was restarted — with the robot healthy the whole time."""
    backend = FlakyLink()
    controller = ReachyController(_config(), backend)
    async with controller:
        assert (await controller.play_motion("nod")).ok

        backend.drop()
        assert controller.connection.is_connected() is False

        # An operation arriving while down reconnects rather than just failing.
        result = await controller.play_motion("nod")
        assert result.ok, f"did not recover: {result.error}"
        assert backend.reconnects >= 1


async def test_the_supervisor_reconnects_without_being_asked():
    """Recovery must not wait for someone to click a button."""
    backend = FlakyLink()
    cfg = _config()
    controller = ReachyController(cfg, backend)
    import reachy_claw.core.controller as controller_module

    original = controller_module._SUPERVISOR_INTERVAL_S
    controller_module._SUPERVISOR_INTERVAL_S = 0.05
    try:
        async with controller:
            backend.drop()
            for _ in range(40):
                await asyncio.sleep(0.05)
                if controller.connection.is_connected():
                    break
            assert controller.connection.is_connected(), "supervisor never reconnected"
    finally:
        controller_module._SUPERVISOR_INTERVAL_S = original


async def test_a_drop_is_visible_in_status():
    """"disconnected" with no reason is not an answer anyone can act on."""
    backend = FlakyLink()
    controller = ReachyController(_config(), backend)
    await controller.connection.connect()
    backend.drop()

    status = await controller.status()
    assert status.data["connected"] is False
    assert status.data["last_error"], "a drop must say something happened"
    await controller.arbiter.close()


async def test_an_unreachable_robot_fails_with_a_remedy_not_a_hang():
    from reachy_claw.core.errors import RobotUnreachable

    backend = FakeBackend(fail_on_connect=RobotUnreachable("robot is off"))
    controller = ReachyController(_config(), backend)

    result = await controller.play_motion("nod")

    assert result.ok is False
    assert result.error.remedy
    await controller.arbiter.close()


async def test_a_stale_handle_is_detected_rather_than_trusted():
    """After the daemon restarts, the client object still exists. A supervisor
    that only checks is_connected() sees health and never reconnects; the dead
    link then surfaces on the next real command, minutes later."""

    class StaleHandle(FakeBackend):
        """Reports connected, but every real call fails."""

        def __init__(self):
            super().__init__()
            self.probes = 0

        async def get_status(self):
            self.probes += 1
            raise NotConnected("Lost connection with the server.")

    backend = StaleHandle()
    controller = ReachyController(_config(), backend)
    await controller.connection.connect()
    assert controller.connection.is_connected() is True      # the handle lies

    alive = await controller.connection.check_alive()

    assert alive is False, "a dead link must not pass a liveness probe"
    assert backend.probes == 1
    assert controller.connection.is_connected() is False
    assert controller.connection.last_error
    await controller.arbiter.close()


class DiesOnce(FakeBackend):
    """The link dies while idle; the first call afterwards discovers it."""

    def __init__(self, fail_on: str, **kw):
        super().__init__(**kw)
        self.fail_on = fail_on
        self.failures = 0

    def _maybe_die(self, op: str) -> None:
        if op == self.fail_on and self.failures == 0:
            self.failures += 1
            self._connected = False
            raise NotConnected("Lost connection with the server.")

    async def goto(self, head=None, antennas=None, body_yaw=None, duration=0.5):
        self._maybe_die("motion")
        await super().goto(head, antennas, body_yaw, duration)

    async def push_audio(self, samples):
        self._maybe_die("speaker")
        await super().push_audio(samples)


@pytest.mark.parametrize(
    "fail_on,call",
    [
        ("motion", lambda c: c.play_motion("nod")),
        ("speaker", lambda c: c.speak("你好")),
    ],
)
async def test_a_link_that_died_while_idle_recovers_within_the_same_call(fail_on, call):
    """The supervisor repairs this a few seconds later anyway, so surfacing the
    failure showed an error for something already being fixed — which is what
    "it failed, then worked on the fourth try" looked like from the outside."""
    backend = DiesOnce(fail_on)
    controller = ReachyController(_config(), backend)
    await controller.connection.connect()

    result = await call(controller)

    assert result.ok, f"did not recover in-call: {result.error}"
    assert backend.failures == 1
    assert backend.connect_count >= 2, "the link should have been re-established"
    await controller.camera.stop()
    await controller.arbiter.close()


async def test_a_genuinely_unreachable_robot_still_fails_after_one_retry():
    """Recovery must not become an unbounded retry loop."""
    from reachy_claw.core.errors import RobotUnreachable

    backend = FakeBackend(fail_on_connect=RobotUnreachable("robot is off"))
    controller = ReachyController(_config(), backend)

    result = await controller.play_motion("nod")

    assert result.ok is False
    assert result.error.remedy
    await controller.arbiter.close()


async def test_disconnect_tears_down_the_media_pipelines():
    """Leaving them open made every reconnect add another WebRTC audio chain —
    four were live at once in one session, and speech became intermittent."""
    from reachy_claw.backend.reachy import ReachyBackend

    closed = []

    class _Media:
        def close(self):
            closed.append(True)

    class _Mini:
        media_manager = _Media()

        class client:
            @staticmethod
            def disconnect():
                pass

    backend = ReachyBackend("10.0.0.1")
    backend._mini = _Mini()

    await backend.disconnect()

    assert closed == [True], "the media pipelines were left open"
    assert backend.is_connected() is False
