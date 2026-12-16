"""Layered expression: the daemon's wobble, and turning towards a voice.

Both come from watching what the official conversation app does differently:
it blends a speech-reactive overlay on top of queued moves, where this project
had one owner of the head and a fixed animation loop. The daemon computes the
wobble from the actual waveform, which a loop cannot, and the microphone array
already knows which direction a voice came from.
"""

import math

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.motion.arbiter import MotionArbiter
from reachy_claw.state.manager import State, StateManager


def _config(**motion) -> Config:
    cfg = Config()
    for key, value in motion.items():
        setattr(cfg.motion, key, value)
    return cfg


class TestSpeechWobble:
    async def test_speaking_switches_the_daemon_wobble_on_and_off(self):
        backend = FakeBackend(speed=0.0)
        controller = ReachyController(_config(speech_wobble=True), backend)
        await controller.connection.connect()

        await controller.state.enter(State.SPEAKING)
        assert backend.wobbling is True

        await controller.state.to_idle()
        assert backend.wobbling is False
        await controller.arbiter.close()

    async def test_it_replaces_our_own_speaking_loop(self):
        """Two overlapping movements is one too many, and the daemon's follows
        the actual audio."""
        backend = FakeBackend(speed=0.01)
        controller = ReachyController(_config(speech_wobble=True), backend)
        await controller.connection.connect()

        await controller.state.enter(State.SPEAKING)
        assert controller.arbiter.current_motion is None
        await controller.arbiter.close()

    async def test_our_loop_still_plays_when_the_wobble_is_off(self):
        import asyncio

        backend = FakeBackend(speed=0.01)
        controller = ReachyController(_config(speech_wobble=False), backend)
        await controller.connection.connect()

        await controller.state.enter(State.SPEAKING)
        await asyncio.sleep(0.02)
        assert controller.arbiter.current_motion == "speaking"
        assert backend.wobble_calls == []
        await controller.state.close()
        await controller.arbiter.close()

    async def test_other_states_keep_their_animations(self):
        import asyncio

        backend = FakeBackend(speed=0.01)
        controller = ReachyController(_config(speech_wobble=True), backend)
        await controller.connection.connect()

        await controller.state.enter(State.THINKING)
        await asyncio.sleep(0.02)
        assert controller.arbiter.current_motion == "thinking"
        assert backend.wobbling is False
        await controller.state.close()
        await controller.arbiter.close()

    async def test_shutdown_leaves_the_wobble_off(self):
        backend = FakeBackend(speed=0.0)
        controller = ReachyController(_config(speech_wobble=True), backend)
        async with controller:
            await controller.state.enter(State.SPEAKING)
        assert backend.wobbling is False

    async def test_a_wobble_failure_does_not_stop_the_robot_speaking(self):
        class NoWobble(FakeBackend):
            async def set_wobbling(self, enabled):
                raise RuntimeError("daemon said no")

        backend = NoWobble()
        controller = ReachyController(_config(speech_wobble=True), backend)
        await controller.connection.connect()

        await controller.state.enter(State.SPEAKING)      # must not raise
        assert controller.state.current is State.SPEAKING
        await controller.arbiter.close()


class TestLookAtSpeaker:
    @pytest.mark.parametrize(
        "angle,expected_sign",
        [(0.2, 1), (math.pi - 0.2, -1)],      # near-left -> +yaw, near-right -> -yaw
    )
    async def test_it_turns_towards_the_voice(self, angle, expected_sign):
        backend = FakeBackend(speed=0.0)
        backend.doa_angle = angle
        controller = ReachyController(_config(), backend)
        await controller.connection.connect()

        returned = await controller.look_at_speaker()

        assert returned == angle
        assert backend.head.yaw * expected_sign > 0
        await controller.arbiter.close()

    async def test_a_voice_straight_ahead_does_not_move_the_head(self):
        """Turning a couple of degrees reads as fidgeting, not attention."""
        backend = FakeBackend(speed=0.0)
        backend.doa_angle = math.pi / 2
        controller = ReachyController(_config(), backend)
        await controller.connection.connect()

        await controller.look_at_speaker()

        assert backend.calls == []
        await controller.arbiter.close()

    async def test_the_turn_is_clamped_to_the_head_range(self):
        backend = FakeBackend(speed=0.0)
        backend.doa_angle = 0.0                # hard left
        controller = ReachyController(_config(), backend)
        await controller.connection.connect()

        await controller.look_at_speaker()

        assert abs(backend.head.yaw) <= 28.0
        await controller.arbiter.close()

    async def test_no_direction_available_is_not_an_error(self):
        backend = FakeBackend(speed=0.0)
        backend.doa_angle = None
        controller = ReachyController(_config(), backend)
        await controller.connection.connect()

        assert await controller.look_at_speaker() is None
        assert backend.calls == []
        await controller.arbiter.close()

    async def test_silence_does_not_make_the_robot_swing_its_head(self):
        """Reacting to every burst of room noise reads as twitchy."""
        import numpy as np

        class SilentMic(FakeBackend):
            async def get_audio_chunk(self):
                import asyncio
                if not self.recording:
                    return None
                await asyncio.sleep(0.02)
                return np.zeros(320, dtype=np.float32)

        backend = SilentMic()
        backend.doa_angle = 0.3
        controller = ReachyController(_config(), backend)
        await controller.connection.connect()

        turned = []
        original = controller.look_at_speaker

        async def _spy():
            turned.append(True)
            return await original()

        controller.look_at_speaker = _spy
        result = await controller.listen(1.0)

        assert result.ok and result.data["transcript"] == ""
        assert result.data["heard_from_rad"] is None
        assert turned == [], "the head turned for nothing but noise"
        await controller.state.close()
        await controller.arbiter.close()


def test_every_agent_motion_fits_inside_the_motion_time_budget():
    """A preset longer than motion_max_s is killed mid-move and reset.

    It fails as a timeout, which reads as a broken robot rather than as a
    preset written too long — so catch it here instead.
    """
    from reachy_claw.core.config import Config
    from reachy_claw.motion.presets import AGENT_MOTIONS, PRESETS

    budget = Config().timeouts.motion_max_s
    too_long = {
        name: PRESETS[name].nominal_duration
        for name in AGENT_MOTIONS
        if PRESETS[name].nominal_duration > budget * 0.9
    }
    assert not too_long, f"presets too long for the {budget}s budget: {too_long}"


def test_expressions_return_to_neutral():
    """One that leaves the head tilted makes the next demo start crooked."""
    from reachy_claw.backend.base import NEUTRAL
    from reachy_claw.motion.presets import (
        AGENT_MOTIONS, PRESETS, REST_ANTENNAS, Category,
    )

    for name in AGENT_MOTIONS:
        preset = PRESETS[name]
        if preset.category is not Category.EXPRESSION:
            continue
        last = preset.keyframes[-1]
        assert last.head == NEUTRAL, f"{name} ends with the head off-centre"
        # Not zero: the left antenna hunts forever when parked there, so
        # rest is a measured angle rather than the obvious one.
        assert last.antennas == REST_ANTENNAS, (
            f"{name} does not return the antennas to rest"
        )


def test_the_gentle_sway_really_is_gentler():
    """Kept as an alternative to slowing a dance down, so the two can be
    watched side by side. Which reads better over a song is a judgement about
    a robot in a room."""
    from reachy_claw.motion.presets import DANCES, PRESETS, SING_MOTIONS

    def extent(name):
        preset = PRESETS[name]
        angles = [
            max(abs(k.head.yaw), abs(k.head.pitch), abs(k.head.roll))
            for k in preset.keyframes if k.head is not None
        ]
        antennas = [
            max(abs(a) for a in k.antennas)
            for k in preset.keyframes if k.antennas is not None
        ]
        body = [abs(k.body_yaw) for k in preset.keyframes if k.body_yaw is not None]
        return max(angles or [0]), max(antennas or [0]), max(body or [0])

    for name in SING_MOTIONS:
        angle, antenna, body = extent(name)
        assert angle <= 8, f"{name} moves the head {angle}°"
        assert antenna <= 0.2, f"{name} throws the antennas {antenna}"
        assert body == 0, f"{name} turns the body, which is a dance move"

    assert max(extent(n)[0] for n in DANCES) > max(extent(n)[0] for n in SING_MOTIONS)


def test_every_singing_style_names_a_preset_that_exists():
    """The setting is a string on a web page; a typo there must not be
    discovered by a robot that stands still through a whole song."""
    from reachy_claw.motion.presets import DANCES, PRESETS, SING_MOTIONS

    for name in SING_MOTIONS + DANCES:
        assert name in PRESETS
        assert PRESETS[name].loop is True
        assert PRESETS[name].interruptible is True


def test_singing_runs_the_same_dances_slower():
    """Watched on the robot: over a song the dances are the right size and the
    wrong tempo — frantic rather than too big. Smaller presets were written
    first and thrown away; they solved a problem that was not there."""
    from reachy_claw.motion.presets import DANCES, PRESETS, SING_SPEED, slower

    assert 0 < SING_SPEED < 1
    for name in DANCES:
        original = PRESETS[name]
        slowed = slower(original, SING_SPEED)
        assert slowed.nominal_duration > original.nominal_duration
        assert slowed.keyframes[0].head == original.keyframes[0].head, "same shape"


def test_slowing_a_preset_leaves_the_original_alone():
    """Presets are shared, frozen and read from several places. A motion that
    changed speed because something else played it would be a bad afternoon."""
    from reachy_claw.motion.presets import PRESETS, slower

    original = PRESETS["dance_bob"]
    before = [k.duration for k in original.keyframes]
    slower(original, 0.5)
    assert [k.duration for k in PRESETS["dance_bob"].keyframes] == before


def test_full_speed_hands_back_the_preset_itself():
    from reachy_claw.motion.presets import PRESETS, slower

    assert slower(PRESETS["dance_bob"], 1.0) is PRESETS["dance_bob"]


def test_a_speed_of_zero_is_rejected_rather_than_stopping_time():
    import pytest as _pytest

    from reachy_claw.motion.presets import PRESETS, slower

    with _pytest.raises(ValueError):
        slower(PRESETS["dance_bob"], 0.0)


def test_dances_loop_and_are_kept_away_from_the_agent():
    """A loop is the one thing the arbiter does not time-box, so it runs until
    someone stops it. That is not something to hand an agent as one call."""
    from reachy_claw.motion.presets import AGENT_MOTIONS, DANCES, PRESETS, Priority

    assert DANCES, "there is at least one"
    for name in DANCES:
        preset = PRESETS[name]
        assert preset.loop is True, f"{name} must last as long as the music"
        assert preset.interruptible is True, f"{name} must give way to a stop"
        assert preset.priority is Priority.EXPLICIT
        assert 0.8 < preset.nominal_duration < 3.0, f"{name}'s cycle reads as a beat"
    assert not set(DANCES) & set(AGENT_MOTIONS)


def test_the_singing_choreography_can_be_scaled():
    """Reported: the amplitude slider did nothing. It could not — every
    choreography was scalable=False, so intensity was thrown away."""
    from reachy_claw.motion.presets import DANCES, PRESETS, SING_MOTIONS

    for name in DANCES + SING_MOTIONS:
        assert PRESETS[name].scalable is True, name


def test_the_system_animations_stay_unscalable():
    """They are meant to be subtle whatever the agent asked for."""
    from reachy_claw.motion.presets import PRESETS, SYSTEM_ANIMATIONS

    for name in SYSTEM_ANIMATIONS:
        assert PRESETS[name].scalable is False, name
