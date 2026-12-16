"""Motion presets, data-driven.

One table, not one file per motion: with a fixed set of semantic motions a
dict is easier to read, diff and test than nine modules.  Custom motion
classes can arrive later without disturbing this.

Expressions (happy / confused) live here as ordinary presets.  The
State / Expression / Explicit-action distinction is preserved as a *concept*
in the domain, but physically they are all just motions competing for the same
motors, so they share one arbiter and one table.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum

from ..backend.base import NEUTRAL, HeadPose


class Priority(IntEnum):
    """Lower wins. A single arbiter owns the motors; this decides who gets them."""

    SAFETY = 0     # reset_pose, emergency stop — never preempted
    EXPLICIT = 1   # nod, shake_head, look_* — what the agent asked for
    AMBIENT = 2    # listening / thinking / speaking animations


class Category(StrEnum):
    ACTION = "action"
    EXPRESSION = "expression"
    SYSTEM = "system"


@dataclass(frozen=True, slots=True)
class Keyframe:
    head: HeadPose | None = None
    antennas: tuple[float, float] | None = None
    body_yaw: float | None = None
    duration: float = 0.35


@dataclass(frozen=True, slots=True)
class MotionPreset:
    name: str
    keyframes: tuple[Keyframe, ...]
    category: Category = Category.ACTION
    priority: Priority = Priority.EXPLICIT
    loop: bool = False
    interruptible: bool = True
    # Rotations scale with intensity; ambient loops stay subtle regardless.
    scalable: bool = True
    #: Seconds this preset may run before the arbiter cuts it off, when the
    #: default box is too small. None means use motion_max_s.
    #:
    #: The default of 5s is a good watchdog for a gesture and the wrong one
    #: for a demonstration: body_turn takes about 13s at a speed that does not
    #: look like a malfunction, and without this the arbiter would stop it
    #: mid-turn and haul the robot back to neutral — a demo that breaks itself
    #: two thirds of the way through, every time.
    max_seconds: float | None = None

    @property
    def nominal_duration(self) -> float:
        return sum(k.duration for k in self.keyframes)


def _kf(duration: float = 0.35, **pose: float) -> Keyframe:
    antennas = pose.pop("antennas", None)
    body_yaw = pose.pop("body_yaw", None)
    head = HeadPose(**pose) if pose else NEUTRAL
    return Keyframe(head=head, antennas=antennas, body_yaw=body_yaw, duration=duration)


#: Where the antennas come to rest.
#:
#: Zero, which this was until an afternoon of watching the left antenna
#: tremble, is a worse resting place than a raised angle — but the evidence
#: is weaker than it first looked and the comment should not claim more than
#: it has. Measured: parked at 0 rad the left antenna hunted 0.97 degrees in
#: all eight of eight five-second buckets over 40 seconds, while at 0.25 rad
#: it was bit-identical for 40 seconds. Measured an hour later: parked at 0
#: rad it was bit-identical for 20 seconds. So the angle is not the whole
#: story, and the likelier variable is the servo itself — it had been driven
#: continuously for hours by a runaway loop, and hot servos hunt.
#:
#: What is solid: the robot tracks every commanded angle to within 0.2
#: degrees, so nothing in the linkage is loose or worn, and a raised rest
#: angle has never been observed hunting. It is kept because it costs
#: nothing, not because it is proven.
#:
#: It lives here rather than in one preset because eleven non-looping presets
#: ended at (0, 0), so the robot parked on the same angle after every
#: expression it played.
REST_ANTENNAS = (0.25, 0.25)


PRESETS: dict[str, MotionPreset] = {
    "neutral": MotionPreset(
        "neutral",
        (Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, body_yaw=0.0, duration=0.6),),
        priority=Priority.SAFETY,
        interruptible=False,
        scalable=False,
    ),
    #: Occupy the motors and command nothing, so the camera gets a sharp
    #: frame. Higher priority than an animation, so it preempts the idle sway
    #: — and because the arbiter remembers an animation it preempted, the
    #: robot goes back to moving on its own afterwards.
    "still": MotionPreset(
        "still",
        (Keyframe(duration=0.6),),
        category=Category.SYSTEM,
        priority=Priority.EXPLICIT,
        scalable=False,
    ),
    "wake": MotionPreset(
        "wake",
        (Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, body_yaw=0.0, duration=1.5),),
        category=Category.SYSTEM,
        priority=Priority.SAFETY,
        interruptible=False,
        scalable=False,
    ),
    "nod": MotionPreset("nod", (
        _kf(0.28, pitch=14.0),
        _kf(0.28, pitch=-7.0),
        _kf(0.24, pitch=10.0),
        _kf(0.30),
    )),
    "shake_head": MotionPreset("shake_head", (
        _kf(0.26, yaw=20.0),
        _kf(0.30, yaw=-20.0),
        _kf(0.26, yaw=12.0),
        _kf(0.30),
    )),
    "look_left": MotionPreset("look_left", (_kf(0.45, yaw=28.0),)),
    "look_right": MotionPreset("look_right", (_kf(0.45, yaw=-28.0),)),
    "look_up": MotionPreset("look_up", (_kf(0.45, pitch=-18.0),)),
    "look_down": MotionPreset("look_down", (_kf(0.45, pitch=20.0),)),
    "look_center": MotionPreset("look_center", (_kf(0.40),)),
    "antenna_wiggle": MotionPreset("antenna_wiggle", (
        Keyframe(antennas=(0.45, -0.45), duration=0.22),
        Keyframe(antennas=(-0.45, 0.45), duration=0.22),
        Keyframe(antennas=(0.30, -0.30), duration=0.20),
        Keyframe(antennas=REST_ANTENNAS, duration=0.25),
    )),

    # -- expressions ----------------------------------------------------
    "happy": MotionPreset("happy", (
        Keyframe(head=HeadPose(pitch=-8.0), antennas=(0.5, -0.5), duration=0.25),
        Keyframe(head=HeadPose(pitch=4.0), antennas=(-0.2, 0.2), duration=0.25),
        Keyframe(head=HeadPose(pitch=-5.0), antennas=(0.4, -0.4), duration=0.22),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.30),
    ), category=Category.EXPRESSION),
    "confused": MotionPreset("confused", (
        Keyframe(head=HeadPose(roll=16.0, yaw=8.0), antennas=(0.25, -0.05), duration=0.40),
        Keyframe(head=HeadPose(roll=10.0, yaw=-4.0), duration=0.35),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.35),
    ), category=Category.EXPRESSION),

    "excited": MotionPreset("excited", (
        Keyframe(head=HeadPose(pitch=-10.0), antennas=(0.6, -0.6), duration=0.18),
        Keyframe(head=HeadPose(pitch=6.0), antennas=(-0.6, 0.6), duration=0.18),
        Keyframe(head=HeadPose(pitch=-8.0, yaw=6.0), antennas=(0.55, -0.55), duration=0.18),
        Keyframe(head=HeadPose(pitch=5.0, yaw=-6.0), antennas=(-0.5, 0.5), duration=0.18),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.28),
    ), category=Category.EXPRESSION),
    "curious": MotionPreset("curious", (
        Keyframe(head=HeadPose(roll=18.0, pitch=-6.0), antennas=(0.40, -0.10), duration=0.45),
        Keyframe(head=HeadPose(roll=18.0, pitch=-6.0, yaw=12.0), duration=0.50),
        Keyframe(head=HeadPose(roll=12.0, pitch=-4.0, yaw=-8.0), duration=0.50),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.40),
    ), category=Category.EXPRESSION),
    "sad": MotionPreset("sad", (
        # Slow and asymmetric. Sadness reads as a lack of energy, so the
        # antennas fall further than the head and take longer to come back.
        Keyframe(head=HeadPose(pitch=18.0, roll=-6.0), antennas=(-0.5, -0.5), duration=0.85),
        Keyframe(head=HeadPose(pitch=20.0, roll=4.0), antennas=(-0.55, -0.45), duration=0.80),
        Keyframe(head=HeadPose(pitch=10.0), antennas=(-0.25, -0.25), duration=0.75),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.60),
    ), category=Category.EXPRESSION),
    "surprised": MotionPreset("surprised", (
        # The recoil has to be faster than anything else in the table, then
        # hold: it is the pause that makes it read as surprise, not a twitch.
        Keyframe(head=HeadPose(pitch=-16.0), antennas=(0.7, -0.7), duration=0.16),
        Keyframe(head=HeadPose(pitch=-14.0), antennas=(0.65, -0.65), duration=0.55),
        Keyframe(head=HeadPose(pitch=-4.0), antennas=(0.2, -0.2), duration=0.40),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.35),
    ), category=Category.EXPRESSION),
    "greet": MotionPreset("greet", (
        # The body turn is what makes it look aimed at someone rather than
        # performed at the room. body_yaw is in radians; 0.30 is about 17deg.
        Keyframe(head=HeadPose(pitch=-8.0, yaw=10.0), antennas=(0.5, -0.5),
                 body_yaw=0.30, duration=0.45),
        Keyframe(head=HeadPose(pitch=8.0, yaw=10.0), antennas=(-0.35, 0.35),
                 body_yaw=0.30, duration=0.35),
        Keyframe(head=HeadPose(pitch=-6.0, yaw=-10.0), antennas=(0.5, -0.5),
                 body_yaw=-0.30, duration=0.50),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, body_yaw=0.0, duration=0.50),
    ), category=Category.EXPRESSION),
    "sleepy": MotionPreset("sleepy", (
        Keyframe(head=HeadPose(pitch=16.0, roll=8.0), antennas=(-0.4, -0.4), duration=0.90),
        Keyframe(head=HeadPose(pitch=6.0, roll=8.0), antennas=(-0.2, -0.3), duration=0.35),
        Keyframe(head=HeadPose(pitch=20.0, roll=-6.0), antennas=(-0.5, -0.5), duration=0.95),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, duration=0.60),
    ), category=Category.EXPRESSION),

    # -- dances ----------------------------------------------------------
    # Loops, deliberately. A dance has to last as long as the music does, and
    # a fixed sequence would either end early or need a length nobody knows in
    # advance. Loops are also the only presets the arbiter does not time-box —
    # so whoever starts one is responsible for stopping it, which is why these
    # are not in AGENT_MOTIONS and are reachable only through controller.dance.
    "dance_bob": MotionPreset("dance_bob", (
        Keyframe(head=HeadPose(pitch=-9.0), antennas=(0.45, -0.45), duration=0.30),
        Keyframe(head=HeadPose(pitch=7.0), antennas=(-0.45, 0.45), duration=0.30),
        Keyframe(head=HeadPose(pitch=-7.0, roll=6.0), antennas=(0.35, -0.35), duration=0.30),
        Keyframe(head=HeadPose(pitch=6.0, roll=-6.0), antennas=(-0.35, 0.35), duration=0.30),
    ), priority=Priority.EXPLICIT, loop=True),
    "dance_sway": MotionPreset("dance_sway", (
        Keyframe(head=HeadPose(roll=12.0, yaw=8.0), antennas=(0.3, 0.0),
                 body_yaw=0.28, duration=0.40),
        Keyframe(head=HeadPose(roll=0.0, pitch=-5.0), antennas=(0.15, 0.15),
                 body_yaw=0.0, duration=0.35),
        Keyframe(head=HeadPose(roll=-12.0, yaw=-8.0), antennas=(0.0, 0.3),
                 body_yaw=-0.28, duration=0.40),
        Keyframe(head=HeadPose(roll=0.0, pitch=-5.0), antennas=(0.15, 0.15),
                 body_yaw=0.0, duration=0.35),
    ), priority=Priority.EXPLICIT, loop=True),
    "dance_step": MotionPreset("dance_step", (
        Keyframe(head=HeadPose(yaw=16.0, pitch=-6.0), antennas=(0.5, -0.2),
                 body_yaw=0.20, duration=0.25),
        Keyframe(head=HeadPose(yaw=16.0, pitch=4.0), antennas=(-0.2, 0.5),
                 body_yaw=0.20, duration=0.25),
        Keyframe(head=HeadPose(yaw=-16.0, pitch=-6.0), antennas=(0.5, -0.2),
                 body_yaw=-0.20, duration=0.25),
        Keyframe(head=HeadPose(yaw=-16.0, pitch=4.0), antennas=(-0.2, 0.5),
                 body_yaw=-0.20, duration=0.25),
        Keyframe(head=HeadPose(pitch=-8.0), antennas=(0.4, 0.4),
                 body_yaw=0.0, duration=0.30),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS, body_yaw=0.0, duration=0.30),
    ), priority=Priority.EXPLICIT, loop=True),

    #: The one motion that shows the base off, for the quick-demo page.
    #:
    #: Two halves, because they demonstrate different things. First the body
    #: turns away while the head stays on the person — the IK holds head and
    #: body within 65deg of each other, so 55 is as far as that can go, and it
    #: is the half that reads as alive rather than mechanical. Then head and
    #: body go round together to 100deg, where the relative angle is zero and
    #: the only limit is the base's own +-160.
    #:
    #: Slow on purpose. The base carries the whole upper body — 782g against
    #: the 62g foot that stays put — and a fast quarter-turn of that reads as
    #: a machine malfunctioning rather than a robot looking at something.
    #:
    #: Not in AGENT_MOTIONS: a full turn is a thing to show somebody, not a
    #: gesture to drop into a sentence.
    "body_turn": MotionPreset("body_turn", (
        # Away to the left, eyes still on you.
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.2, 0.0),
                 body_yaw=0.96, duration=1.6),
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.2, 0.0),
                 body_yaw=0.96, duration=0.5),
        # And to the right.
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.0, 0.2),
                 body_yaw=-0.96, duration=2.2),
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.0, 0.2),
                 body_yaw=-0.96, duration=0.5),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS,
                 body_yaw=0.0, duration=1.4),
        # Then the whole robot, head and all, as far as it goes for a demo.
        Keyframe(head=HeadPose(yaw=100.0), antennas=(0.35, 0.35),
                 body_yaw=1.75, duration=2.0),
        Keyframe(head=HeadPose(yaw=-100.0), antennas=(0.35, 0.35),
                 body_yaw=-1.75, duration=3.0),
        Keyframe(head=NEUTRAL, antennas=REST_ANTENNAS,
                 body_yaw=0.0, duration=1.8),
    ), category=Category.SYSTEM, priority=Priority.EXPLICIT, scalable=False,
       max_seconds=20.0),

    # An alternative to slowing a dance down: a smaller motion at its own
    # tempo. Kept so the two can be watched side by side — which reads better
    # over a song is a judgement about a robot in a room, not something the
    # amplitudes settle.
    "sway_soft": MotionPreset("sway_soft", (
        Keyframe(head=HeadPose(yaw=6.0, roll=2.0), antennas=(0.12, -0.08), duration=0.75),
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.05, 0.05), duration=0.55),
        Keyframe(head=HeadPose(yaw=-6.0, roll=-2.0), antennas=(-0.08, 0.12), duration=0.75),
        Keyframe(head=HeadPose(yaw=0.0), antennas=(0.05, 0.05), duration=0.55),
    ), priority=Priority.EXPLICIT, loop=True),
    "sway_softer": MotionPreset("sway_softer", (
        Keyframe(head=HeadPose(yaw=4.0), antennas=(0.10, 0.0), duration=0.90),
        Keyframe(head=HeadPose(yaw=-4.0), antennas=(0.0, 0.10), duration=0.90),
    ), priority=Priority.EXPLICIT, loop=True),

    # -- system animations ----------------------------------------------
    # These loop until the state changes. They are AMBIENT: any explicit
    # action preempts them, and they resume afterwards if the state still holds.
    "listening": MotionPreset("listening", (
        Keyframe(head=HeadPose(pitch=-4.0, yaw=3.0), antennas=(0.18, -0.12), duration=0.9),
        Keyframe(head=HeadPose(pitch=-3.0, yaw=-2.0), antennas=(0.12, -0.18), duration=0.9),
    ), category=Category.SYSTEM, priority=Priority.AMBIENT, loop=True, scalable=False),
    "thinking": MotionPreset("thinking", (
        Keyframe(head=HeadPose(pitch=-2.0, roll=5.0, yaw=6.0), antennas=(0.22, 0.05), duration=0.7),
        Keyframe(head=HeadPose(pitch=1.0, roll=-3.0, yaw=-5.0), antennas=(0.05, 0.22), duration=0.8),
        Keyframe(head=HeadPose(pitch=-1.0, roll=2.0, yaw=2.0), antennas=(0.15, 0.15), duration=0.6),
    ), category=Category.SYSTEM, priority=Priority.AMBIENT, loop=True, scalable=False),
    "speaking": MotionPreset("speaking", (
        Keyframe(head=HeadPose(pitch=-3.0), antennas=(0.10, -0.10), duration=0.35),
        Keyframe(head=HeadPose(pitch=2.0), antennas=(-0.05, 0.05), duration=0.35),
    ), category=Category.SYSTEM, priority=Priority.AMBIENT, loop=True, scalable=False),
}

#: Motions the MCP layer is allowed to expose to the agent in V0.1.
AGENT_MOTIONS: tuple[str, ...] = (
    "nod", "shake_head",
    "look_left", "look_right", "look_up", "look_down", "look_center",
    "antenna_wiggle", "neutral",
    "happy", "confused", "excited", "curious", "sad", "surprised",
    "greet", "sleepy",
)

SYSTEM_ANIMATIONS: tuple[str, ...] = ("listening", "thinking", "speaking")

#: Looping choreographies. Kept out of AGENT_MOTIONS on purpose: a motion the
#: arbiter does not time-box is not something to hand an agent as one call.
DANCES: tuple[str, ...] = ("dance_bob", "dance_sway", "dance_step")

#: The small-amplitude alternative: a body keeping time rather than a
#: performance. Selected by motion.sing_style.
SING_MOTIONS: tuple[str, ...] = ("sway_soft", "sway_softer")

#: How fast the choreography runs while singing. Watched on the robot, the
#: dances are the right size over a song and the wrong tempo — they read as
#: frantic rather than as too big, so the fix is the clock and not the
#: amplitude. Smaller presets were written first and thrown away: they solved
#: a problem that was not there.
SING_SPEED = 0.6


def slower(preset: MotionPreset, factor: float) -> MotionPreset:
    """The same choreography at a different tempo.

    A copy rather than a mutation: presets are shared, frozen and read from
    several places, and a motion that changed speed because something else
    played it would be a bad afternoon.
    """
    if factor <= 0:
        raise ValueError(f"speed must be positive, got {factor}")
    if factor == 1.0:
        return preset
    return replace(preset, keyframes=tuple(
        replace(kf, duration=kf.duration / factor) for kf in preset.keyframes
    ))


def get(name: str) -> MotionPreset:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(
            f"unknown motion {name!r}; known: {', '.join(sorted(PRESETS))}"
        ) from None
