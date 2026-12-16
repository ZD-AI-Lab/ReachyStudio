"""Motion Arbiter contention rules — the core of Sprint 1."""

import asyncio

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.motion.arbiter import MotionArbiter, Outcome
from reachy_claw.motion.presets import (
    PRESETS, REST_ANTENNAS, Category, Keyframe, MotionPreset, Priority,
)
from reachy_claw.backend.base import HeadPose


async def test_repeats_merge_and_never_error():
    """An agent spamming nod gets one nod and five successes.

    Returning a rate-limit error here would make the model retry, which is
    exactly the failure mode we are avoiding.
    """
    backend = FakeBackend(speed=0.05)
    arbiter = MotionArbiter(backend)
    outcomes = await asyncio.gather(*[arbiter.submit(PRESETS["nod"]) for _ in range(5)])

    assert outcomes[0] is Outcome.PLAYED
    assert outcomes.count(Outcome.MERGED) == 4
    assert len(backend.calls) == len(PRESETS["nod"].keyframes)
    await arbiter.close()


async def test_explicit_action_preempts_ambient_then_it_resumes():
    backend = FakeBackend(speed=0.02)
    arbiter = MotionArbiter(backend)
    await arbiter.play_ambient(PRESETS["thinking"])
    await asyncio.sleep(0.1)
    assert arbiter.current_motion == "thinking"

    assert await arbiter.submit(PRESETS["nod"]) is Outcome.PLAYED

    await asyncio.sleep(0.1)
    assert arbiter.current_motion == "thinking"
    await arbiter.close()


async def test_different_action_at_same_priority_overrides():
    backend = FakeBackend(speed=0.3)
    arbiter = MotionArbiter(backend)
    first = asyncio.ensure_future(arbiter.submit(PRESETS["look_left"]))
    await asyncio.sleep(0.02)
    second = await arbiter.submit(PRESETS["look_right"])

    assert await first is Outcome.SUPERSEDED
    assert second is Outcome.PLAYED
    assert backend.head.yaw < 0  # ended up looking right
    await arbiter.close()


async def test_safety_preempts_explicit_action():
    backend = FakeBackend(speed=0.3)
    arbiter = MotionArbiter(backend)
    action = asyncio.ensure_future(arbiter.submit(PRESETS["shake_head"]))
    await asyncio.sleep(0.02)
    assert PRESETS["neutral"].priority is Priority.SAFETY

    assert await arbiter.submit(PRESETS["neutral"]) is Outcome.PLAYED
    assert await action is Outcome.PREEMPTED
    await arbiter.close()


async def test_ambient_does_not_queue_behind_an_action():
    """An animation arriving mid-action is dropped, not queued."""
    backend = FakeBackend(speed=0.3)
    arbiter = MotionArbiter(backend)
    action = asyncio.ensure_future(arbiter.submit(PRESETS["nod"]))
    await asyncio.sleep(0.02)

    assert await arbiter.submit(PRESETS["thinking"]) is Outcome.SUPERSEDED
    await action
    await arbiter.close()


async def test_overrunning_motion_times_out_and_returns_to_neutral():
    slow = MotionPreset(
        "slow", (Keyframe(head=HeadPose(pitch=10.0), duration=5.0),),
        category=Category.ACTION,
    )
    backend = FakeBackend(speed=1.0)
    # Connected on purpose: the arbiter skips the safety reset on a
    # disconnected backend, so without this the assertions below read the
    # fake's starting pose and would hold whether or not a reset ever ran.
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=0.15)

    assert await arbiter.submit(slow) is Outcome.TIMEOUT
    # last command is the safety reset back to neutral
    assert backend.head == HeadPose()
    assert backend.antennas == REST_ANTENNAS
    await arbiter.close()


async def test_looping_animation_is_paced_by_the_arbiter():
    """A backend that returns instantly must not turn a loop into a busy-wait."""
    backend = FakeBackend(speed=0.0)
    arbiter = MotionArbiter(backend)
    await arbiter.play_ambient(PRESETS["speaking"])
    await asyncio.sleep(0.2)
    issued = len(backend.calls)
    assert issued < 10, f"loop spun: {issued} commands in 0.2s"
    await arbiter.close()


async def test_an_arbiter_dropped_without_closing_does_not_resume_onto_nothing():
    """Reached from a job's teardown, which can happen as the loop goes away.

    An arbiter dropped without close() left an animation trying to resume onto
    an event loop that no longer existed — during interpreter shutdown that is
    a segfault rather than an exception, which is how it surfaced: as a crash
    dump swallowing the test results.
    """
    backend = FakeBackend(speed=0.01)
    arbiter = MotionArbiter(backend)
    await arbiter.play_ambient(PRESETS["thinking"])
    await asyncio.sleep(0.05)

    await arbiter.close()
    await arbiter._maybe_resume_ambient()      # must be a no-op, not a crash

    assert arbiter.current_motion is None


@pytest.mark.asyncio
async def test_intensity_scales_the_body_turn_with_everything_else():
    """Scaling the head while the base keeps its full sweep looks like two
    different motions happening at once."""
    from reachy_claw.backend.base import HeadPose
    from reachy_claw.motion.arbiter import MotionArbiter
    from reachy_claw.motion.presets import Category, Keyframe, MotionPreset, Priority

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=5.0)

    turning = MotionPreset("turning", (
        Keyframe(head=HeadPose(yaw=20.0), antennas=(0.5, -0.5),
                 body_yaw=0.4, duration=0.05),
    ), category=Category.ACTION, priority=Priority.EXPLICIT)

    await arbiter.submit(turning, intensity=0.5)
    await arbiter.close()

    call = next(c for c in backend.calls if c.kind == "goto")
    assert call.head.yaw == pytest.approx(10.0)
    assert call.antennas == pytest.approx((0.25, -0.25))
    assert call.body_yaw == pytest.approx(0.2), "the base scaled too"


@pytest.mark.asyncio
async def test_an_animation_stopped_before_it_starts_does_not_start():
    """Reached a person: an animation stopped in the moment between being
    scheduled and being run was not yet current, so nothing was cancelled and
    the loop started afterwards and never stopped. Ending a conversation
    looked exactly like that."""
    from reachy_claw.motion.arbiter import MotionArbiter
    from reachy_claw.motion.presets import PRESETS

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=5.0)

    await arbiter.play_ambient(PRESETS["thinking"])
    await arbiter.stop_ambient()          # before the task has had a turn
    await asyncio.sleep(0.05)

    assert arbiter.current_motion is None
    await arbiter.close()


@pytest.mark.asyncio
async def test_an_animation_left_alone_does_start():
    """The guard must not swallow the ordinary case."""
    from reachy_claw.motion.arbiter import MotionArbiter
    from reachy_claw.motion.presets import PRESETS

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=5.0)

    await arbiter.play_ambient(PRESETS["thinking"])
    for _ in range(50):
        if arbiter.current_motion:
            break
        await asyncio.sleep(0.01)
    assert arbiter.current_motion == "thinking"
    await arbiter.close()


@pytest.mark.asyncio
async def test_an_ambient_cannot_be_started_twice_and_orphan_the_first():
    """The bug that moved the robot with every reading saying idle.

    Two paths start an ambient — play_ambient, and the resume at the end of
    every job — and a conversation's rapid state changes let both fire for the
    same job. Both ran `_run`, both assigned `job.task`, and the second
    assignment discarded the first task's only handle. Stopping the ambient
    afterwards cancelled the task it could see; the other one kept driving the
    robot for as long as the process lived, invisible to `current_motion`, to
    `stop_ambient`, and to the controller's registry.
    """
    from reachy_claw.motion.presets import PRESETS

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend)

    await arbiter.play_ambient(PRESETS["listening"])
    await asyncio.sleep(0.05)
    first = arbiter._ambient_task
    assert first is not None and not first.done()

    # Both starting paths, for the same animation, back to back. Whichever
    # order they interleave in, only one task may survive: the loser of the
    # race used to keep the robot moving with nothing able to name it.
    arbiter._start_ambient(arbiter._ambient)
    await asyncio.sleep(0.05)
    second = arbiter._ambient_task
    assert second is not first, "the second start should own a new task"
    assert first.done(), "the first task was left running"
    assert not second.done()
    assert arbiter.ambient_motion, "and the survivor has to be nameable"
    first = second

    await arbiter.stop_ambient()
    await asyncio.sleep(0.05)
    assert arbiter.ambient_motion is None
    for t in (first, arbiter._ambient_task):
        assert t is None or t.done(), "stop_ambient left a task running"
    await arbiter.close()


@pytest.mark.asyncio
async def test_running_one_job_twice_is_refused():
    """`job.task` is the only handle to the task playing it, so a second run
    would replace it and strand the first — which is how the orphan above was
    made."""
    from reachy_claw.motion.presets import PRESETS

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend)

    job = _JobFor(arbiter, PRESETS["listening"])
    running = asyncio.ensure_future(arbiter._run(job))
    await asyncio.sleep(0.05)
    playing = job.task
    assert playing is not None and not playing.done()

    assert await arbiter._run(job) is Outcome.SUPERSEDED
    assert job.task is playing, "the second run replaced the first task's handle"

    running.cancel()
    try:
        await running
    except (asyncio.CancelledError, Exception):
        pass
    await arbiter.close()


def _JobFor(arbiter, preset):
    """A job shaped exactly as submit() makes one."""
    from reachy_claw.motion.arbiter import _Job

    loop = asyncio.get_event_loop()
    return _Job(preset=preset, intensity=1.0, request_id="t",
                future=loop.create_future(), submitted_at=loop.time())


def test_no_preset_asks_the_body_past_its_stop():
    """The base joint runs to +-160deg (2.7925 rad in the robot's own model,
    and the IK clamps to 2.8). Nothing here should come near that, but a typo
    that turned 0.14 into 1.4 would look like an ordinary edit and would send
    the robot's body most of the way round while it sang."""
    import math

    from reachy_claw.motion.presets import PRESETS

    #: Far below the mechanical stop on purpose: this is a desk companion, and
    #: any preset wanting more than a quarter turn is a mistake, not a design.
    SANE_RAD = math.radians(45)
    #: Named rather than raising the threshold, because a threshold loose
    #: enough for the demo is loose enough for the typo it exists to catch:
    #: 0.14 mistyped as 1.4 is 80deg, which any limit that admits 100 would
    #: wave through. A deliberate big turn is a decision, and decisions get
    #: written down.
    DELIBERATE = {"body_turn": math.radians(105)}
    for name, preset in PRESETS.items():
        for index, frame in enumerate(preset.keyframes):
            if frame.body_yaw is None:
                continue
            assert abs(frame.body_yaw) <= DELIBERATE.get(name, SANE_RAD), (
                f"{name} keyframe {index} turns the body "
                f"{math.degrees(frame.body_yaw):.0f}deg"
            )


def test_the_head_stays_within_reach_of_the_body_it_sits_on():
    """The SDK's IK keeps head-to-body yaw inside 65deg and quietly moves the
    body to do it. A preset that commands both and exceeds that gets a body
    turn nobody wrote, on top of the one they did."""
    import math

    from reachy_claw.motion.presets import PRESETS

    for name, preset in PRESETS.items():
        for index, frame in enumerate(preset.keyframes):
            if frame.body_yaw is None or frame.head is None:
                continue
            relative = abs(frame.head.yaw - math.degrees(frame.body_yaw))
            assert relative < 65.0, (
                f"{name} keyframe {index} puts the head {relative:.0f}deg "
                f"from the body; the IK will turn the body to fix it"
            )


@pytest.mark.asyncio
async def test_a_demonstration_may_ask_for_a_longer_box_than_a_gesture():
    """The 5s default is a good watchdog for a gesture and the wrong one for a
    demonstration. body_turn takes 13s at a speed that does not look like a
    malfunction, and without this the arbiter cut it off two thirds of the way
    through and hauled the robot back to neutral — a demo that breaks itself,
    every time.

    speed=1.0 rather than 0.0: with instant moves the whole preset finishes in
    microseconds and no time box is ever reached, which is how the first
    version of this test passed against the code that had no fix in it.
    """
    from reachy_claw.backend.base import HeadPose
    from reachy_claw.motion.arbiter import MotionArbiter, Outcome
    from reachy_claw.motion.presets import Category, Keyframe, MotionPreset, Priority

    backend = FakeBackend(speed=1.0)
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=0.15)

    frames = tuple(Keyframe(head=HeadPose(yaw=10.0), duration=0.08)
                   for _ in range(5))            # 0.4s of motion
    def preset(**kw):
        return MotionPreset("long_one", frames, category=Category.SYSTEM,
                            priority=Priority.EXPLICIT, scalable=False, **kw)

    # Without asking, the default box cuts it off.
    assert await arbiter.submit(preset()) is Outcome.TIMEOUT
    # Asking for enough lets it finish.
    assert await arbiter.submit(preset(max_seconds=2.0)) is Outcome.PLAYED
    await arbiter.close()


@pytest.mark.asyncio
async def test_a_preset_cannot_shrink_the_safety_box():
    """The default is a watchdog. A preset that could shorten it could hide a
    motion that hangs behind a deadline it chose for itself."""
    import asyncio

    from reachy_claw.backend.base import HeadPose
    from reachy_claw.motion.arbiter import MotionArbiter, Outcome
    from reachy_claw.motion.presets import Category, Keyframe, MotionPreset, Priority

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    arbiter = MotionArbiter(backend, motion_max_s=1.0)

    real_goto = backend.goto

    async def hang(head=None, **kw):
        # Only the stuck pose hangs. The recovery to neutral has to work, or
        # the arbiter waits forever on it and the test hangs instead of
        # failing — which is what the first version of this did.
        if head is not None and head.yaw == 5.0:
            await asyncio.Event().wait()
        await real_goto(head=head, **kw)

    backend.goto = hang
    stuck = MotionPreset("stuck", (Keyframe(head=HeadPose(yaw=5.0), duration=9.0),),
                         category=Category.SYSTEM, priority=Priority.EXPLICIT,
                         scalable=False,       # or yaw arrives as 3.0, not 5.0
                         max_seconds=0.05)     # asks for less; must not get it

    began = asyncio.get_running_loop().time()
    assert await arbiter.submit(stuck) is Outcome.TIMEOUT
    assert asyncio.get_running_loop().time() - began >= 0.9, (
        "the preset talked the watchdog down"
    )
    await arbiter.close()


def test_the_body_demo_stays_inside_what_the_robot_can_do():
    """100deg of base and 100deg of head is a relative angle of zero, which is
    the only way past the IK's 65deg limit. Getting that pairing wrong means
    the IK quietly moves the body somewhere nobody asked for."""
    import math

    from reachy_claw.motion.presets import PRESETS

    frames = PRESETS["body_turn"].keyframes
    assert PRESETS["body_turn"].max_seconds is not None, "the arbiter will cut it off"
    assert sum(k.duration for k in frames) < PRESETS["body_turn"].max_seconds

    turns = [math.degrees(k.body_yaw) for k in frames]
    assert max(turns) > 90 and min(turns) < -90, "it never shows the full turn"
    assert max(abs(t) for t in turns) < 160, "past the base's own stop"
    # It ends facing forward. A demo that leaves the robot twisted is a demo
    # that breaks the next one.
    assert turns[-1] == 0 and frames[-1].head.yaw == 0
