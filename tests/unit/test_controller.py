"""The tool-facing contract: one envelope, and fast physical acknowledgement."""

import asyncio
import json

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import ErrorCode
from reachy_claw.motion.presets import AGENT_MOTIONS, REST_ANTENNAS
from reachy_claw.state.manager import State


def _controller(**backend_kw) -> ReachyController:
    return ReachyController(Config(), FakeBackend(**backend_kw))


async def test_acknowledge_reaches_the_motors_within_200ms():
    """Perceived responsiveness is decided here, not by total round-trip time."""
    controller = _controller(speed=0.0)
    async with controller:
        elapsed_ms = await controller.acknowledge(State.THINKING)
        assert elapsed_ms < 200.0, f"acknowledge took {elapsed_ms:.1f}ms"
        assert controller.state.current is State.THINKING


async def test_every_agent_motion_plays_and_returns_to_neutral():
    controller = _controller(speed=0.0)
    async with controller:
        for name in AGENT_MOTIONS:
            result = await controller.play_motion(name)
            assert result.ok, f"{name} failed: {result.error}"
            assert result.data["motion"] == name

        await controller.reset_pose()
        backend = controller.connection.backend
        assert backend.head.pitch == 0.0
        assert backend.antennas == REST_ANTENNAS


async def test_unknown_motion_returns_a_structured_error_with_a_remedy():
    controller = _controller(speed=0.0)
    async with controller:
        result = await controller.play_motion("moonwalk")

    assert result.ok is False
    assert result.error.code is ErrorCode.INVALID_ARGUMENT
    assert "nod" in result.error.remedy
    assert result.request_id.startswith("REQ-")


async def test_out_of_range_intensity_is_rejected():
    controller = _controller(speed=0.0)
    async with controller:
        result = await controller.play_motion("nod", intensity=3.0)
    assert result.ok is False
    assert result.error.code is ErrorCode.INVALID_ARGUMENT


async def test_merged_repeats_are_reported_as_success():
    """The agent asked for a nod and got a nod; that is not an error."""
    controller = _controller(speed=0.05)
    async with controller:
        results = await asyncio.gather(
            *[controller.play_motion("nod") for _ in range(4)]
        )
    assert all(r.ok for r in results)
    assert [r.data["outcome"] for r in results].count("merged") == 3


async def test_envelope_shape_is_stable():
    controller = _controller(speed=0.0)
    async with controller:
        payload = (await controller.status()).to_dict()

    assert set(payload) >= {"ok", "request_id", "state", "data"}
    assert payload["data"]["connected"] is True


async def test_system_animations_are_not_exposed_to_the_agent():
    controller = _controller(speed=0.0)
    async with controller:
        result = await controller.play_motion("thinking")
    assert result.ok is False
    assert result.error.code is ErrorCode.INVALID_ARGUMENT


async def test_dancing_stops_when_it_is_over():
    """A loop runs until preempted, so a robot still dancing after the music
    ended is exactly what this shape invites. Every path has to settle it."""
    backend = FakeBackend(speed=0.0)
    controller = ReachyController(Config(), backend)
    async with controller:
        backend.reset_calls()
        result = await controller.dance(seconds=1.0)

        assert result.ok is True
        assert result.data["outcome"] == "danced"
        assert controller.arbiter.current_motion is None, "nothing left running"
        assert backend.kinds().count("goto") > 1, "it really moved"


async def test_a_dance_settles_even_when_the_music_fails():
    """The failure path is the one that leaves a robot dancing to nothing."""
    from pathlib import Path

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        result = await controller.play_track(
            Path("/nonexistent/track.wav"), seconds=30.0, title="没有的曲子",
            dance=True,
        )
        assert result.ok is False
        assert result.error.remedy
        assert controller.arbiter.current_motion is None


async def test_a_failed_connection_does_not_abandon_the_supervisor():
    """Found in the field: start() aborted on the first failure, so a flaky
    link at startup left a console with no supervisor and no camera — and it
    ran that way for a morning, reporting the robot connected the moment
    something else reconnected it."""
    from reachy_claw.core.errors import RobotUnreachable

    controller = ReachyController(
        Config(), FakeBackend(fail_on_connect=RobotUnreachable("robot is off"))
    )
    await controller.start()
    try:
        assert controller._supervisor is not None
        assert not controller._supervisor.done(), "the thing that recovers is alive"
        assert controller.startup_problems, "and it admits what did not come up"
    finally:
        await controller.stop()


async def test_reconnecting_brings_the_camera_back_with_the_link():
    """Reconnecting used to restore only the link, so the robot came back able
    to move and unable to see."""
    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        assert controller.camera.running is True

        await controller.camera.stop()
        assert controller.camera.running is False

        result = await controller.reconnect()
        assert result.ok is True
        assert controller.camera.running is True
        assert result.data["camera"] is True


async def test_restoring_services_twice_is_harmless():
    """It runs at startup, after every reconnect, and from a button, so it has
    to cost nothing when everything is already up."""
    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        assert await controller.restore_services() == []
        assert await controller.restore_services() == []
        assert controller.camera.running is True


async def test_singing_runs_the_choreography_slower_than_dancing_does():
    """Reported after watching it: over a song the dance reads as frantic."""
    from reachy_claw.motion.presets import DANCES, PRESETS, SING_SPEED

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        async def playing():
            # The choreography is fired and not awaited, so the arbiter has
            # not been handed it yet on the line after starting it.
            for _ in range(50):
                if controller.arbiter.current_motion:
                    return controller.arbiter.current_motion
                await asyncio.sleep(0.01)
            return None

        singing = await controller._start_dance(SING_SPEED)
        name = await playing()
        assert name in DANCES, "the same choreography, not a different one"
        await controller._stop_dance(singing)

        dancing = await controller._start_dance()
        assert await playing() in DANCES
        await controller._stop_dance(dancing)

        # The slowed copy is what was submitted, and the table is untouched.
        assert PRESETS[name].nominal_duration < PRESETS[name].nominal_duration / SING_SPEED


async def test_each_singing_style_picks_from_its_own_set():
    """Three styles because which reads better over a song is a judgement
    about a robot in a room, not something the numbers settle."""
    from reachy_claw.motion.presets import DANCES, SING_MOTIONS

    async def played(style: str) -> str | None:
        config = Config()
        config.motion.sing_style = style
        controller = ReachyController(config, FakeBackend(speed=0.0))
        async with controller:
            task = await controller._start_dance(style)
            try:
                for _ in range(50):
                    if controller.arbiter.current_motion:
                        return controller.arbiter.current_motion
                    await asyncio.sleep(0.01)
                return None
            finally:
                await controller._stop_dance(task)

    assert await played("slow") in DANCES
    assert await played("dance") in DANCES
    assert await played("gentle") in SING_MOTIONS


async def test_an_unknown_style_still_moves():
    """A typo in a setting must not leave the robot standing still through a
    whole song with nothing saying why."""
    from reachy_claw.motion.presets import DANCES

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        task = await controller._start_dance("摇摆")
        try:
            for _ in range(50):
                if controller.arbiter.current_motion:
                    break
                await asyncio.sleep(0.01)
            assert controller.arbiter.current_motion in DANCES
        finally:
            await controller._stop_dance(task)


async def test_a_named_choreography_is_used_every_time():
    """Random is right for a demonstration and wrong for comparing settings."""
    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        for _ in range(6):
            task = await controller._start_dance("slow", 0.6, 1.0, "dance_sway")
            try:
                for _ in range(50):
                    if controller.arbiter.current_motion:
                        break
                    await asyncio.sleep(0.01)
                assert controller.arbiter.current_motion == "dance_sway"
            finally:
                await controller._stop_dance(task)


async def test_an_unknown_choreography_name_falls_back_to_random():
    """A stale name in a saved setting must not stop the robot moving."""
    from reachy_claw.motion.presets import DANCES

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        task = await controller._start_dance("slow", 0.6, 1.0, "moonwalk")
        try:
            for _ in range(50):
                if controller.arbiter.current_motion:
                    break
                await asyncio.sleep(0.01)
            assert controller.arbiter.current_motion in DANCES
        finally:
            await controller._stop_dance(task)


async def test_a_cancelled_dance_does_not_leave_the_robot_moving():
    """The bug that cost an afternoon: a dance orphaned by a cancelled caller.

    `dance()` stops its choreography from a `finally`. One cancellation is
    survivable — the awaits in a `finally` still run. A *second* one, which is
    what a closed browser tab followed by a stopping server looks like, lands
    while that cleanup is awaiting and ends it partway through. With the
    settle placed before the cancel, `task.cancel()` was the half that never
    ran, and the console then reported an idle robot that was visibly moving.

    The second cancellation is delivered at the one instant that matters —
    while the settle is in flight — rather than after a sleep and a hope.
    Two earlier versions of this test raced for that instant, missed it, and
    passed against the broken ordering, which made them worse than nothing.
    """
    config = Config()
    backend = FakeBackend(speed=0.01)
    controller = ReachyController(config, backend)
    await controller.start()

    settling = asyncio.Event()

    async def slow_settle(*_args: object, **_kwargs: object) -> None:
        settling.set()
        await asyncio.sleep(0.5)

    controller.motion.reset_pose = slow_settle  # type: ignore[method-assign]

    try:
        dancing = asyncio.ensure_future(controller.dance(30.0))
        await asyncio.sleep(0.2)
        assert controller.background_jobs, "the dance should be running"

        dancing.cancel()                     # the tab closes
        try:
            await asyncio.wait_for(settling.wait(), 2.0)
        except asyncio.TimeoutError:
            pass                             # the fixed order settles later
        dancing.cancel()                     # and the server stops
        try:
            await dancing
        except asyncio.CancelledError:
            pass

        await asyncio.sleep(0.2)             # give any orphan its turn
        assert controller.background_jobs == [], (
            f"a cancelled dance left {controller.background_jobs} running"
        )
    finally:
        await controller.stop()


async def test_stop_everything_reports_what_it_stopped():
    """The button for a robot that is moving with nothing on the page to say why."""
    config = Config()
    backend = FakeBackend(speed=0.01)
    controller = ReachyController(config, backend)
    await controller.start()
    try:
        asyncio.ensure_future(controller.dance(30.0))
        await asyncio.sleep(0.2)
        assert any(j.startswith("dance:") for j in controller.background_jobs)

        result = await controller.stop_everything()
        assert result.ok
        assert any(j.startswith("dance:") for j in result.data["stopped"])
        assert controller.background_jobs == []
    finally:
        await controller.stop()


async def test_the_volume_is_clamped_to_what_the_mixer_accepts(monkeypatch):
    """A slider that sends 140 sets nothing, and fails silently at the far end."""
    from reachy_claw.core import controller as mod

    sent: list[tuple[str, dict | None]] = []

    class _Opener:
        @staticmethod
        def open(request, timeout=0):
            body = request.data.decode() if request.data else None
            sent.append((request.full_url, json.loads(body) if body else None))

            class _R:
                @staticmethod
                def read():
                    return b'{"volume": 100, "device": "Reachy Mini Audio"}'
            return _R()

    import urllib.request
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_a: _Opener())

    c = ReachyController(Config(), FakeBackend())
    result = await c.volume(speaker=140, microphone=-5)
    assert result.ok

    posted = {url: body for url, body in sent if body}
    assert any(b == {"volume": 100} for b in posted.values()), posted
    assert any(b == {"volume": 0} for b in posted.values()), posted
