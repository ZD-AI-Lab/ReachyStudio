"""ReachyController — the Bridge's single entry point.

Everything above (the MCP tool layer in Sprint 2, the CLI today) talks to this
object, and every motion it issues goes through one Motion Arbiter.  That
single-entry invariant is deliberate: it is the seam where a faster reflex path
could later be added as just another caller, with no restructuring.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time

from ..audio.asr.base import ASRProvider
from ..audio.asr.fake import FakeASR
from ..audio.listen import ListenService
from ..audio.sink import AudioSink
from ..audio.source import AudioSource
from ..audio.speech import SpeechService
from ..audio.tts.base import TTSProvider
from ..audio.tts.fake import FakeTTS
from ..backend.base import RobotBackend
from ..motion.arbiter import MotionArbiter, Outcome
from ..motion.engine import MotionEngine
from ..motion.presets import PRESETS
from ..obs.trace import current_request_id, new_request_id, request_context
from ..state.manager import State, StateManager
from ..vision.camera import CameraService
from .config import Config
from .connection import ConnectionManager
from .errors import BridgeError, ErrorCode, Result

logger = logging.getLogger("reachy_claw.controller")

#: Every failure the agent sees must say what to try next, even the ones we
#: could not classify. An error with no next step just stalls the conversation.
_DEFAULT_REMEDY = (
    "Call reachy_status to check whether the robot is reachable, then retry."
)

async def _quietly(work) -> None:
    """Await something whose failure must not take a caller down with it.

    Used for the tidying that happens when a provider is swapped out: the old
    one failing to close, or the new one failing to warm, is worth a line in
    the log and nothing more — the conversation about to start does not depend
    on either.
    """
    try:
        await work
    except Exception as exc:
        logger.warning("background work failed: %s", exc)


#: How long a motors-enabled reading stays good. Checking costs a round trip,
#: and the motors do not switch themselves off mid-conversation.
_MOTOR_CHECK_TTL_S = 5.0

#: The wake move eases back to neutral instead of snapping there, which would
#: be violent with the head off-centre. Its duration lives in the preset table.

#: How often the supervisor checks a dropped link. The spec's requirement is
#: that a brief network drop must not require restarting anything, so recovery
#: cannot wait for someone to click a button.
_SUPERVISOR_INTERVAL_S = 3.0

#: The head's comfortable yaw range, and the angle below which turning would
#: read as fidgeting rather than attention.
_LOOK_LIMIT_DEG = 28.0
_LOOK_DEADZONE_DEG = 6.0
_FOLLOW_SAMPLE_S = 0.35

#: Said while the vision model is still working. Measured, the model's first
#: characters arrive at about 1s and the whole answer at about 2s, and neither
#: fits in the time a person waits before deciding the robot has crashed. So
#: the gap is covered rather than optimised away: these are synthesised once
#: at startup, so saying one costs no synthesis at all.
#:
#: Several, chosen at random, because a demonstration is given many times in a
#: row and the same line every time is what makes it sound like a recording.
FILLER_LINES: tuple[str, ...] = (
    "我瞅瞅啊",
    "让我看看",
    "嗯，我看看",
)

#: Said before a song starts. This line is most of what separates "it is
#: singing" from "something is playing": a music player does not announce
#: itself. The voice has to be the same one it speaks with for the rest to
#: hold together, which is a matter of using one cloned timbre for both.
SING_INTROS: tuple[str, ...] = (
    "我给你唱一个",
    "那我唱一段吧",
    "听我唱一句",
)


def _facing(yaw_deg: float):
    """A one-off preset that turns the head to a specific yaw."""
    from ..backend.base import HeadPose
    from ..motion.presets import Category, Keyframe, MotionPreset

    return MotionPreset(
        "face_speaker",
        (Keyframe(head=HeadPose(yaw=yaw_deg), duration=0.45),),
        category=Category.ACTION,
        scalable=False,
    )


def _pct(value: int) -> int:
    """Clamp to the mixer's range. A slider that sends 140 sets nothing, and
    the failure is silent at the far end."""
    return max(0, min(100, int(value)))


class ReachyController:
    def __init__(
        self,
        config: Config,
        backend: RobotBackend,
        tts: TTSProvider | None = None,
        asr: ASRProvider | None = None,
    ) -> None:
        self.config = config
        self.connection = ConnectionManager(backend, config)
        from .media_path import MediaPathMeter

        #: Where the camera and microphone actually arrive. The round trip
        #: and drop count below describe the control link, and they stayed
        #: perfect through an afternoon of the media going over Wi-Fi.
        self.media_path = MediaPathMeter(config.robot.host)
        from .microphone import MicrophoneGate

        #: One capture stream, two kinds of listener. See core/microphone.py.
        self.microphone = MicrophoneGate()
        self.arbiter = MotionArbiter(
            backend,
            min_interval_s=config.motion.min_interval_s,
            motion_max_s=config.timeouts.motion_max_s,
        )
        self.motion = MotionEngine(
            self.arbiter, default_intensity=config.motion.default_intensity
        )
        self.camera = CameraService(
            backend,
            poll_interval_s=config.vision.poll_interval_s,
            max_width=config.vision.max_width,
            jpeg_quality=config.vision.jpeg_quality,
            stale_after_s=config.vision.stale_after_s,
            first_frame_timeout_s=config.vision.first_frame_timeout_s,
        )
        self.state = StateManager(
            self.arbiter,
            thinking_watchdog_s=config.state.thinking_watchdog_s,
            speaking_watchdog_s=config.state.speaking_watchdog_s,
            backend=backend,
            speech_wobble=config.motion.speech_wobble,
        )
        self.speech = SpeechService(
            AudioSink(
                backend,
                lead_s=config.audio.lead_s,
                max_seconds=config.audio.max_utterance_s,
            ),
            tts or FakeTTS(),
            self.state,
            max_chars=config.audio.max_text_chars,
            max_answer_s=config.audio.max_answer_s,
        )
        asr_provider = asr or FakeASR()
        self._motors_ok_until = 0.0
        self._supervisor: asyncio.Task | None = None
        #: Every background task this controller starts, so that none of them
        #: can outlive the thing that wanted it without being visible.
        #:
        #: An afternoon was lost to one that did. A console left running had
        #: something driving the robot for hours: the head wandered 0.13 rad
        #: and the antennas 0.39 rad, and the robot's own 50 Hz control loop
        #: was starved to 14 Hz with 412 ms gaps. Every place we might have
        #: looked said nothing was happening — `current_motion` was null, the
        #: demo stage was clear, no conversation was running, the daemon's app
        #: lock was free. Killing the process stopped it dead.
        #:
        #: The specific orphan was never identified, and that is the point:
        #: a fire-and-forget task that nothing can enumerate is not debuggable
        #: after the fact. So they are all enumerable now, reported in status,
        #: and stoppable in one call.
        self._jobs: set[asyncio.Task] = set()
        #: What did not come up. Empty is the healthy case; the console shows
        #: it, because a service that quietly never started is the failure
        #: this list exists to prevent.
        self.startup_problems: list[str] = []
        from ..audio.music import MusicPlayer

        self.music = MusicPlayer(self.speech._sink, backend)
        self.listening = ListenService(
            AudioSource(backend, target_rate=asr_provider.sample_rate),
            asr_provider,
            self.state,
        )

    # -- lifecycle ------------------------------------------------------
    async def start(self) -> None:
        """Bring everything up, and keep going when a stage fails.

        This used to abort on the first failure, which on a flaky link meant
        connecting and then throwing before the camera was started — leaving a
        console that reported the robot connected, could move it, and could
        never take a photograph, with nothing anywhere saying so. It ran that
        way for a morning.

        So the supervisor is started first, because it is the thing that
        recovers everything else, and each remaining stage is attempted on its
        own. What did not come up is recorded rather than raised: a Bridge
        three quarters alive is more use than one that refused to start, as
        long as it admits which quarter is missing.
        """
        self._supervisor = asyncio.ensure_future(self._supervise())
        self.startup_problems = []
        try:
            await self.connection.ensure_connected()
        except Exception as exc:
            self.startup_problems = [f"connect: {exc}"]
            logger.warning("could not connect at startup: %s", exc)
            logger.info("the supervisor will keep trying")
            return
        await self.ensure_can_move()
        problems = await self.restore_services()
        logger.info(
            "controller started%s",
            "" if not problems else f" with {len(problems)} problem(s)",
        )

    async def restore_services(self) -> list[str]:
        """Start (or restart) everything that hangs off a live connection.

        Called at startup, after every reconnect, and by the console's button.
        Each service is idempotent, so calling this when everything is already
        up costs nothing — which is what lets one path serve all three.

        Reconnecting used to bring back only the link. The camera task, the
        speaker handle and the microphone format were left as the dropped
        connection had abandoned them, so the robot came back able to move and
        unable to see.
        """
        problems: list[str] = []
        # Create each coroutine only when its turn arrives. A cancellation
        # during reconnect must not abandon later, unawaited media coroutines.
        for name, prepare in (
            ("camera", self.camera.start),
            ("speaker", self.speech.prepare),
            ("microphone", self.listening.prepare),
        ):
            try:
                await prepare()
            except Exception as exc:
                problems.append(f"{name}: {exc}")
                logger.warning("could not restore the %s: %s", name, exc)
        # In the background: three cloud round trips would otherwise be added
        # to every startup, and nothing needs them until someone presses a
        # button.
        self._prewarm_speech()
        try:
            await self.state.enter(State.IDLE)
        except Exception as exc:
            problems.append(f"state: {exc}")
        self.startup_problems = problems
        return problems

    def use_voice(self, tts: TTSProvider) -> None:
        """Swap the synthesiser, and prepare the filler lines in the new voice.

        Nothing happens when it is the same object, so this is safe to call at
        the start of every conversation — which is the point. The provider used
        to be built once, at startup, from whatever the database said then; a
        person who picked a different voice in the console heard the old one
        until somebody restarted the process, and had no way to know that.
        """
        if tts is getattr(self.speech, "_tts", None):
            return
        old = self.speech.use(tts)
        self._spawn("close-voice", _quietly(old.aclose()))
        self._prewarm_speech()

    def _prewarm_speech(self) -> None:
        """Only one background warmup may compete with the live voice."""
        for task in tuple(self._jobs):
            if task.get_name() == "prewarm-speech":
                task.cancel()
        self._spawn("prewarm-speech", self.speech.prewarm(FILLER_LINES + SING_INTROS))

    def use_ear(self, asr: ASRProvider) -> None:
        """Swap the recogniser, and warm it in the background.

        Loading the local models takes a couple of seconds, so it happens off
        the path the way startup does it: the first listen waits, the person
        pressing "开始对话" does not.
        """
        if asr is getattr(self.listening, "_asr", None):
            return
        old = self.listening.use(asr)
        self._spawn("close-ear", _quietly(old.aclose()))
        self._spawn("warm-ear", _quietly(self.listening.prepare()))

    async def reconnect(self) -> Result:
        """Drop the link and build it back, services and all.

        The button behind this exists because automatic recovery reports its
        failures to a log nobody is reading. Pressing it forces an attempt now
        and hands back what actually happened.
        """
        with request_context() as rid:
            await self.connection.disconnect()
            self.speech._sink._device_open = False
            self._motors_ok_until = 0.0
            try:
                await self.connection.ensure_connected()
            except BridgeError as exc:
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    str(exc).strip() or type(exc).__name__, remedy=_DEFAULT_REMEDY,
                )
            can_move = await self.ensure_can_move()
            problems = await self.restore_services()
            return Result.success(
                rid, str(self.state.current),
                connected=True, can_move=can_move,
                camera=self.camera.running, problems=problems,
            )

    def _spawn(self, name: str, coro) -> asyncio.Task:
        """Start a background task that can be found again.

        The supervisor is deliberately not one of these: it is the thing that
        repairs a dropped link, so "stop everything" must not stop it.
        """
        task = asyncio.ensure_future(coro)
        task.set_name(name)
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)
        return task

    @property
    def background_jobs(self) -> list[str]:
        """What is running behind the request that is being served.

        The arbiter's looping animation belongs in this list even though the
        arbiter, not this class, owns it: an orphaned one moved the robot for
        minutes while `current_motion`, this list and the demo stage all
        reported nothing at all.
        """
        names = sorted(t.get_name() for t in self._jobs if not t.done())
        ambient = self.arbiter.ambient_motion
        if ambient:
            names.append(f"ambient:{ambient}")
        return names

    async def volume(self, speaker: int | None = None,
                     microphone: int | None = None) -> Result:
        """Read the robot's volumes, and set either of them.

        Not a Bridge setting: this is the robot's own mixer, and it survives
        a power cycle and every restart of this process. Storing our own copy
        would be a second source of truth that silently disagrees with the
        hardware — so this reads through to the daemon every time.
        """
        import urllib.request

        base = self.config.robot.base_url

        def _call(path: str, body: dict | None = None) -> dict:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            data = json.dumps(body).encode() if body is not None else None
            request = urllib.request.Request(
                base + path, data=data,
                headers={"Content-Type": "application/json"} if data else {},
            )
            return json.loads(opener.open(request, timeout=6).read())

        with request_context() as rid:
            try:
                if speaker is not None:
                    await asyncio.to_thread(
                        _call, "/api/volume/set", {"volume": _pct(speaker)})
                if microphone is not None:
                    await asyncio.to_thread(
                        _call, "/api/volume/microphone/set",
                        {"volume": _pct(microphone)})
                out = await asyncio.to_thread(_call, "/api/volume/current")
                mic = await asyncio.to_thread(_call, "/api/volume/microphone/current")
            except Exception as exc:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    f"Could not reach the robot's mixer: "
                    f"{str(exc).strip() or type(exc).__name__}",
                    remedy="确认机器人在线，然后重试。",
                )
            return Result.success(
                rid, str(self.state.current),
                speaker=out.get("volume"), microphone=mic.get("volume"),
                device=out.get("device"),
            )

    async def power_off(self) -> Result:
        """Shut the robot down properly, so nobody has to pull the power.

        Over SSH because the daemon has no endpoint for it: it can restart and
        stop itself, but it cannot power off the machine it runs on. Nothing
        here handles a password — the key and the sudo rule are set up once by
        a person, and until they are this says exactly what to run.
        """
        import asyncio.subprocess as sp

        user = self.config.robot.ssh_user
        host = self.config.robot.host
        setup = (
            f"先做一次性设置：ssh-copy-id {user}@{host}，然后在机器人上执行 "
            f"echo '{user} ALL=(ALL) NOPASSWD: /sbin/poweroff' | "
            f"sudo tee /etc/sudoers.d/reachy-poweroff"
        )
        with request_context() as rid:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                    f"{user}@{host}", "sudo -n /sbin/poweroff",
                    stdout=sp.PIPE, stderr=sp.PIPE,
                )
                _out, err = await asyncio.wait_for(proc.communicate(), 20)
            except asyncio.TimeoutError:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "关机命令超时了。", remedy=setup,
                )
            except Exception as exc:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    str(exc).strip() or type(exc).__name__, remedy=setup,
                )

            # `poweroff` kills the connection under itself, so a non-zero exit
            # with an empty stderr is the machine going down, not a failure.
            message = err.decode(errors="replace").strip()
            refused = any(
                hint in message
                for hint in ("Permission denied", "password", "sudo:", "Host key")
            )
            if refused:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    f"机器人拒绝了关机命令：{message[:200]}", remedy=setup,
                )
            logger.info("robot shutting down (%s@%s)", user, host)
            return Result.success(
                rid, str(self.state.current),
                outcome="poweroff", detail=message[:200],
            )

    async def voice_speed(self, value: float | None = None) -> Result:
        """Read the speaking rate, and set it on the live provider.

        Applied to the provider that is already running rather than saved and
        left for the next start: rate is judged by ear, one utterance at a
        time, and a setting you cannot hear until you restart cannot be judged
        at all.
        """
        with request_context() as rid:
            provider = getattr(self.speech, "_tts", None)
            if provider is None or not hasattr(provider, "speed"):
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INVALID_ARGUMENT,
                    "The configured voice does not have a speaking rate.",
                    remedy="豆包语音才有语速；先在配置里选好服务商。",
                )
            if value is not None:
                try:
                    provider.speed = float(value)
                except (TypeError, ValueError):
                    return Result.failure(
                        rid, str(self.state.current), ErrorCode.INVALID_ARGUMENT,
                        f"{value!r} is not a speaking rate.",
                        remedy="用 0.5 到 2.0 之间的数字。",
                    )
            return Result.success(
                rid, str(self.state.current), speed=round(float(provider.speed), 2),
            )

    async def stop_everything(self) -> Result:
        """Cancel every background task, stop the music, settle the robot.

        The button behind this exists for the case the console cannot see:
        the robot is moving, nothing on the page says why, and there is nobody
        at that machine who can read a log.
        """
        with request_context() as rid:
            stopped = self.background_jobs
            for task in list(self._jobs):
                if not task.done():
                    task.cancel()
            for task in list(self._jobs):
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            music = False
            try:
                music = bool(await self.music.stop())
            except Exception as exc:
                logger.warning("could not stop the music: %s", exc)
            try:
                await self.arbiter.stop_ambient()
            except Exception as exc:
                logger.warning("could not stop the ambient motion: %s", exc)
            settled = True
            try:
                await self.motion.reset_pose(request_id=rid)
            except Exception as exc:
                settled = False
                logger.warning("could not settle the robot: %s", exc)
            logger.info(
                "stopped everything: %d task(s) %s, music=%s, settled=%s",
                len(stopped), stopped or "-", music, settled,
            )
            return Result.success(
                rid, str(self.state.current),
                stopped=stopped, music_stopped=music, settled=settled,
            )

    async def stop(self) -> None:
        for task in list(self._jobs):
            if not task.done():
                task.cancel()
        if self._supervisor is not None and not self._supervisor.done():
            self._supervisor.cancel()
            self._supervisor = None
        await self.state.close()
        await self.camera.stop()
        await self.speech.aclose()
        await self.listening.aclose()
        await self.arbiter.close()
        await self.connection.disconnect()
        logger.info("controller stopped")

    async def __aenter__(self) -> ReachyController:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- staying connected ----------------------------------------------
    async def _supervise(self) -> None:
        """Reconnect on its own after the link drops.

        The reconnect machinery has existed since Sprint 1 but was only ever
        called at startup, so a dropped link left the Bridge answering
        "not connected" to everything until the process was restarted — while
        the robot itself was healthy the whole time.
        """
        while True:
            try:
                await asyncio.sleep(_SUPERVISOR_INTERVAL_S)
                # Probe, do not assume: a stale handle looks connected.
                if await self.connection.check_alive():
                    continue

                logger.info("link is down; reconnecting")
                await self.connection.ensure_connected()
                logger.info("reconnected")

                # The speaker handle died with the connection, and the motor
                # reading is meaningless now.
                self.speech._sink._device_open = False
                self._motors_ok_until = 0.0
                await self.ensure_can_move()
                # And so did the camera task. Bringing back only the link left
                # the robot able to move and unable to see.
                await self.restore_services()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning("reconnect attempt failed: %s", exc)

    async def ensure_live(self) -> bool:
        """Cheap check used before an operation touches the robot."""
        if self.connection.is_connected():
            return True
        await self.connection.disconnect()      # drop a stale handle first
        logger.info("operation arrived while disconnected; trying to reconnect")
        try:
            await self.connection.connect()
            self.speech._sink._device_open = False
            self._motors_ok_until = 0.0
            # The services that hang off the link have to come back with it,
            # or an operation succeeds into a robot that still cannot see.
            await self.restore_services()
            return True
        except Exception as exc:
            logger.warning("immediate reconnect failed: %s", exc)
            return False

    # -- motors ---------------------------------------------------------
    async def ensure_can_move(self) -> bool:
        """Wake the robot if its motors are off. Returns False if it stayed off.

        Testing found the robot accepting a nod and reporting it played while
        the motors were disabled and nothing moved — the agent then tells the
        user it nodded. Every motion therefore passes through here first.
        """
        loop = asyncio.get_running_loop()
        if loop.time() < self._motors_ok_until:
            return True
        try:
            if await self.connection.backend.motors_enabled():
                self._motors_ok_until = loop.time() + _MOTOR_CHECK_TTL_S
                return True
        except Exception as exc:
            # Unknown is not the same as disabled. Blocking the motion here
            # would strand the robot whenever the check itself has a bad day.
            logger.warning(
                "could not read the motor state (%s); attempting the move anyway", exc
            )
            return True

        logger.info("motors were disabled; waking the robot")
        try:
            await self.connection.backend.enable_motors()
            # Through the arbiter, not straight at the backend: the wake move
            # has to serialise with everything else. Issuing it directly left
            # the daemon still executing it when the next motion arrived, and
            # that motion then failed to be acknowledged in time.
            await self.arbiter.submit(PRESETS["wake"], intensity=1.0)
        except Exception as exc:
            logger.warning("waking the robot failed: %s", exc)
            return False

        awake = await self.connection.backend.motors_enabled()
        if awake:
            self._motors_ok_until = loop.time() + _MOTOR_CHECK_TTL_S
            logger.info("robot awake")
        return awake

    async def _with_recovery(self, operation, what: str):
        """Run an operation, reconnecting once if the link turns out to be dead.

        A link can die while idle, and the first call afterwards is what
        discovers it. The supervisor repairs that within a few seconds, so
        surfacing the failure means the user sees an error for something the
        Bridge fixes on its own moments later — which is what "it failed, then
        worked on the fourth try" looked like from the outside.
        """
        try:
            return await operation()
        except BridgeError as exc:
            if exc.code not in (ErrorCode.NOT_CONNECTED, ErrorCode.ROBOT_UNREACHABLE):
                raise
            logger.info("%s hit a dead link; reconnecting and retrying once", what)
        except Exception:
            raise

        await self.connection.disconnect()
        await self.connection.connect()
        self.speech._sink._device_open = False
        self._motors_ok_until = 0.0
        return await operation()

    async def _with_recovery(self, operation, what: str):
        """Run an operation, reconnecting once if the link turns out to be dead.

        A link can die while idle, and the first call afterwards is what
        discovers it. The supervisor repairs that within a few seconds, so
        surfacing the failure shows the user an error for something the Bridge
        fixes on its own moments later — which from the outside looked like
        "it failed, then worked on the fourth try".
        """
        try:
            return await operation()
        except BridgeError as exc:
            if exc.code not in (ErrorCode.NOT_CONNECTED, ErrorCode.ROBOT_UNREACHABLE):
                raise
            logger.info("%s hit a dead link; reconnecting and retrying once", what)

        await self.connection.disconnect()
        await self.connection.connect()
        self.speech._sink._device_open = False
        self._motors_ok_until = 0.0
        return await operation()

    # -- operations -----------------------------------------------------
    async def play_motion(self, name: str, intensity: float | None = None) -> Result:
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            if not await self.ensure_can_move():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    "The robot's motors are disabled, so it cannot move. "
                    "Waking it did not take effect.",
                    remedy="Check the robot is powered and awake, then retry.",
                )
            try:
                await self.state.touch()
                outcome = await self._with_recovery(
                    lambda: self.motion.play(name, intensity=intensity, request_id=rid),
                    f"motion {name}",
                )
            except BridgeError as exc:
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                logger.error("motion %s failed: %s", name, exc)
                try:
                    await self.state.fail(str(exc))
                except Exception:
                    logger.exception("recovery after motion failure also failed")
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            if outcome in (Outcome.TIMEOUT, Outcome.FAILED):
                # The robot did not do what was asked; saying otherwise would
                # let the agent build on a movement that never happened.
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.MOTION_TIMEOUT,
                    f"{name} did not complete (outcome={outcome})",
                    remedy="Retry, or call reachy_reset_pose to recover.",
                )
            # merged / superseded are successes: the robot did what the agent
            # meant, and an error here would only make a model retry.
            return Result.success(
                rid, str(self.state.current), motion=name, outcome=str(outcome)
            )

    async def reset_pose(self) -> Result:
        with request_context() as rid:
            if not await self.ensure_live() or not await self.ensure_can_move():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    "The robot's motors are disabled, so it cannot move.",
                    remedy="Check the robot is powered and awake, then retry.",
                )
            try:
                outcome = await self.motion.reset_pose(request_id=rid)
            except Exception as exc:
                logger.error("reset_pose failed: %s", exc)
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            return Result.success(rid, str(self.state.current), outcome=str(outcome))

    async def status(self) -> Result:
        with request_context() as rid:
            probe = time.perf_counter()
            try:
                st = await self.connection.get_status()
            except Exception as exc:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            # Surfaced at the top level rather than leaving the agent to infer
            # it from control_mode: "can it move" is the thing that matters.
            can_move = st.connected and st.control_mode == "enabled"
            return Result.success(
                rid,
                str(self.state.current),
                connected=st.connected,
                can_move=can_move,
                daemon_version=st.daemon_version,
                robot_name=st.robot_name,
                wireless=st.wireless,
                control_mode=st.control_mode,
                antennas=list(st.antennas) if st.antennas else None,
                # Which way the body is pointing. It only moves during a
                # dance, a greeting or a song, so a non-zero reading while
                # nothing is playing means something left it turned.
                body_yaw_deg=(
                    round(math.degrees(st.body_yaw), 1)
                    if st.body_yaw is not None else None
                ),
                current_motion=self.arbiter.current_motion,
                # Named, because an unnamed background task is how the
                # robot came to be moving for an afternoon with every
                # other field here saying it was idle.
                jobs=self.background_jobs,
                camera=(camera := self.camera.stats()),
                media_path=self._media_path_reading(camera),
                # "Connected" is not the same as "working". A link that drops
                # every few minutes answers every status request in between
                # and loses the audio pushed across it, which reaches a person
                # as a robot that reported success and did nothing. So the
                # page gets the round trip and the drop count, not just a dot.
                link={
                    "round_trip_ms": round((time.perf_counter() - probe) * 1000),
                    "drops": self.connection.drops,
                    "seconds_since_drop": (
                        round(time.time() - self.connection.last_drop_at)
                        if self.connection.last_drop_at else None
                    ),
                },
                # What did not come up at startup or after a reconnect. A
                # service that quietly never started is what this reports:
                # the console showed a connected robot that could move and
                # could not see, and nothing said which was true.
                problems=list(self.startup_problems),
                # Music does not go through the state machine — a track can run
                # far past the speaking watchdog — so the status says so
                # directly rather than reporting idle while the robot sings.
                music_playing=self.music.playing,
                last_error=self.connection.last_error,
            )

    def _media_path_reading(self, camera: dict) -> dict:
        """Never raises: a status page that cannot say which cable is in use
        should still say everything else."""
        try:
            return self.media_path.read(camera.get("age_ms")).to_dict()
        except Exception as exc:
            return {"interface": None, "rx_kbps": None, "verdict": "unknown",
                    "detail": f"读不到网卡流量：{exc}"}

    async def _hold_still(self) -> asyncio.Task | None:
        """Stop the robot moving for as long as a photograph takes.

        Returns the task holding the motors, or None when nothing was moving
        and there is nothing to stop — which is the usual case for the demo
        button, and it should stay as quick as it is.
        """
        moving = self.arbiter.current_motion or self.arbiter.ambient_motion
        if not moving or not self.connection.is_connected():
            return None
        from ..motion.presets import PRESETS

        logger.info("holding still for the camera (was playing %s)", moving)
        task = self._spawn("camera:hold-still", self.arbiter.submit(
            PRESETS["still"], request_id=current_request_id()))
        # Long enough for the head to actually stop before a frame is taken.
        await asyncio.sleep(0.25)
        return task

    async def capture_image(self, *, steady: bool = True) -> tuple[Result, bytes | None]:
        """Newest camera frame, served from the background cache.

        Returns the envelope and the JPEG separately so the MCP layer can put
        the image in its own content block.

        `steady` holds the robot still first, and waits for a frame taken
        after it stopped. Without it a photo taken during a conversation is
        blurred: the robot sways while it listens and thinks, and the vision
        model then reports that it cannot make out what it is looking at.
        The quick-demo photo has always been sharp for the accidental reason
        that the robot happens to be idle when somebody presses the button.
        """
        with request_context() as rid:
            holding = await self._hold_still() if steady else None
            try:
                await self.state.touch()
                frame = (
                    await self.camera.capture_new() if holding is not None
                    else await self.camera.capture()
                )
            except BridgeError as exc:
                return (
                    Result.failure(
                        rid, str(self.state.current), exc.code, exc.message,
                        exc.remedy or _DEFAULT_REMEDY,
                    ),
                    None,
                )
            except Exception as exc:
                logger.error("capture_image failed: %s", exc)
                return (
                    Result.failure(
                        rid, str(self.state.current), ErrorCode.CAMERA_UNAVAILABLE,
                        str(exc), remedy=_DEFAULT_REMEDY,
                    ),
                    None,
                )
            return (
                Result.success(
                    rid, str(self.state.current),
                    width=frame.width, height=frame.height,
                    age_ms=round(frame.age_s() * 1000),
                    size_kb=frame.size_kb,
                    brightness=frame.brightness,
                    too_dark=frame.too_dark,
                ),
                frame.jpeg,
            )

    async def speak(self, text: str, emotion: str | None = None) -> Result:
        """Say something, optionally with a feeling in the body and the voice.

        Doing emotion in the body alone is the uncanny half-measure: the head
        moves while the sentence is read like a station announcement, and a
        person notices the mismatch without being able to name it. So the
        expression and the vocal direction come from one word, and both start
        at once — the movement is not awaited, because the arbiter owns its
        timing and speech must not queue behind it.
        """
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            from ..audio.emotion import colour

            voice = colour(emotion)
            if emotion and emotion in PRESETS and await self.ensure_can_move():
                self._spawn(f"emotion:{emotion}", self.play_motion(emotion))
            try:
                await self.state.touch()
                result = await self._with_recovery(
                    lambda: self.speech.say(text, voice.instruction, voice.pitch),
                    "speech",
                )
            except BridgeError as exc:
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                logger.error("speak failed: %s", exc)
                try:
                    await self.state.to_idle()
                except Exception:
                    logger.exception("recovery after speak failure also failed")
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            stats = result.stats
            return Result.success(
                rid, str(self.state.current),
                outcome=str(result.outcome),
                emotion=emotion or "neutral",
                characters=len(text),
                first_audio_ms=(
                    round(stats.first_audio_ms) if stats.first_audio_ms else None
                ),
                speech_seconds=round(stats.audio_seconds, 2),
            )

    async def speak_sentences(self, sentences, emotion: str | None = None,
                              progress=None) -> Result:
        """`speak`, for an answer still being written. See SpeechService.say_sentences.

        No retry through `_with_recovery`: the sentences are a stream, and a
        stream half consumed cannot be said again from the start.
        """
        with request_context() as rid:
            if not await self.ensure_live():
                closing = getattr(sentences, "aclose", None)
                if closing is not None:
                    await closing()
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            from ..audio.emotion import colour

            voice = colour(emotion)
            if emotion and emotion in PRESETS and await self.ensure_can_move():
                self._spawn(f"emotion:{emotion}", self.play_motion(emotion))
            try:
                await self.state.touch()
                result = await self.speech.say_sentences(
                    sentences, voice.instruction, voice.pitch, progress=progress,
                )
            except Exception as exc:
                logger.error("speaking a stream failed: %s", exc)
                try:
                    await self.state.to_idle()
                except Exception:
                    logger.exception("recovery after speak failure also failed")
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            stats = result.stats
            return Result.success(
                rid, str(self.state.current),
                outcome=str(result.outcome),
                emotion=emotion or "neutral",
                first_audio_ms=(
                    round(stats.first_audio_ms) if stats.first_audio_ms else None
                ),
                speech_seconds=round(stats.audio_seconds, 2),
            )

    def _endpoint(self, window: float, *, until_done: bool = False):
        """Voice-activity settings, or None to keep the fixed window.

        The caller's `window` becomes the longest the speech may run, not a
        duration to fill. A caller asking for five seconds means "give them
        about five seconds", and ending when they stop is a better reading of
        that than recording silence to the end of it — but ignoring the number
        entirely would be answering a different question than the one asked.
        """
        audio = self.config.audio
        if not audio.vad_enabled:
            return None
        from ..audio.vad import Settings

        return Settings(
            threshold=audio.vad_threshold,
            floor_rms=audio.vad_floor_rms,
            ceiling_rms=audio.vad_ceiling_rms,
            start_ms=audio.vad_start_ms,
            silence_ms=audio.vad_silence_ms,
            max_wait_s=audio.vad_max_wait_s,
            # A conversation takes the whole sentence. Reported on the robot:
            # a long answer came back as its first few words, because the
            # turn's five-second listening window had become the longest a
            # sentence could run — cut at exactly 5.00 s, and the rest said
            # into a robot that had already stopped listening. The window
            # still bounds a one-off listen, where a caller asked for "about
            # five seconds".
            max_speech_s=(audio.vad_max_speech_s if until_done
                          else min(window, audio.vad_max_speech_s)),
        )

    async def listen(self, seconds: float | None = None, *, seed=None,
                     floor: float | None = None, until_done: bool = False) -> Result:
        """Record and transcribe one utterance.

        `seed` continues a recording that is already open — see
        ConversationLoop and agent/barge_in.py — with the audio already heard.
        """
        window = self.config.audio.default_listen_s if seconds is None else seconds
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            try:
                # The wake listener steps aside for the length of this call.
                async with self.microphone.foreground():
                    result = await self._with_recovery(
                        lambda: self.listening.listen(
                            window, endpoint=self._endpoint(window, until_done=until_done),
                            seed=seed, floor=floor,
                        ),
                        "listen",
                    )
            except BridgeError as exc:
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                logger.error("listen failed: %s", exc)
                try:
                    await self.state.to_idle()
                except Exception:
                    logger.exception("recovery after listen failure also failed")
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            transcript, recording = result.transcript, result.recording
            # Turn towards the person only when something was actually heard;
            # swinging the head at every burst of room noise reads as twitchy.
            heard_from = None
            if self.config.motion.look_at_speaker and transcript.text:
                try:
                    heard_from = await self.look_at_speaker()
                except Exception as exc:
                    logger.warning("could not turn towards the speaker: %s", exc)
            return Result.success(
                rid, str(self.state.current),
                transcript=transcript.text,
                heard_speech=bool(transcript.text),
                language=transcript.language,
                recorded_s=recording.captured_s,
                requested_s=recording.requested_s,
                level=recording.rms,
                truncated=recording.truncated,
                heard_from_rad=heard_from,
                asr_latency_ms=round(transcript.latency_ms),
                # Endpointing's own numbers, when it was used. Tuning it from
                # another room is guesswork without them: what the room
                # measured, what a voice had to beat, and how loud the loudest
                # thing was. The first hardware run set the bar five times
                # under the room and started recording before anybody spoke.
                room_rms=recording.room_rms,
                threshold=recording.threshold,
                peak_rms=recording.peak_rms,
                voice_detected=recording.heard_speech,
                ended_by=recording.ended_by,
            )

    async def look_at_speaker(self) -> float | None:
        """Turn towards whoever just spoke.

        The microphone array already reports a direction; using it costs one
        REST read and makes the robot look at the person rather than past
        them. Returns the angle it turned towards, or None.
        """
        angle = await self.connection.backend.sound_direction()
        if angle is None:
            return None
        # The array reports 0 = left, pi/2 = front, pi = right; the head takes
        # degrees with positive to the left.
        yaw = math.degrees(math.pi / 2 - angle)
        limit = _LOOK_LIMIT_DEG
        yaw = max(-limit, min(limit, yaw))
        if abs(yaw) < _LOOK_DEADZONE_DEG:
            return angle          # already facing them; moving would be fidgeting
        await self.arbiter.submit(
            _facing(yaw), intensity=1.0, request_id=current_request_id()
        )
        return angle

    async def follow_speaker(self, seconds: float = 8.0) -> Result:
        """Track whoever is talking for a few seconds. For demonstrating it.

        look_at_speaker() is one glance, taken at a moment the caller already
        knows someone spoke. Showing the behaviour to a person standing there
        needs the opposite: keep watching, and turn only when someone is
        actually talking — which is the daemon's speech detector's job, not a
        threshold of ours.
        """
        seconds = max(1.0, min(float(seconds), 30.0))
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            if not await self.ensure_can_move():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    "The robot's motors are disabled, so it cannot move.",
                    remedy="Check the robot is powered and awake, then retry.",
                )

            deadline = time.perf_counter() + seconds
            samples = heard = moved = 0
            last_angle: float | None = None
            while time.perf_counter() < deadline:
                await self.state.touch()
                samples += 1
                # None means nobody is speaking; the backend applies the gate.
                angle = await self.look_at_speaker()
                if angle is not None:
                    heard += 1
                    last_angle = math.degrees(math.pi / 2 - angle)
                    # look_at_speaker returns the angle whether or not it acted
                    # on it: inside the deadzone it deliberately stays still.
                    # Counting those as turns would report movement that a
                    # person watching the robot never saw.
                    if abs(last_angle) >= _LOOK_DEADZONE_DEG:
                        moved += 1
                await asyncio.sleep(_FOLLOW_SAMPLE_S)

            return Result.success(
                rid, str(self.state.current),
                seconds=round(seconds, 1),
                samples=samples,
                heard=heard,
                moved=moved,
                last_angle_deg=round(last_angle, 1) if last_angle is not None else None,
            )

    async def look_and_describe(
        self, provider, prompt: str, *, speak: bool = True,
    ) -> Result:
        """Look at what is in front of the robot and say what it is.

        `speak=False` returns the description without saying it, for a caller
        that is going to answer in its own words. The conversation's brain is
        one: it asks to look, and reported back that the robot answered twice
        — once with the vision model's raw description, then again with the
        sentence it built from it, and only the second appeared in the
        transcript. Handing the brain this method handed it the robot's mouth
        along with its eyes.

        The ordering is the whole design. The frame is already in hand, so the
        model call starts first and runs while the robot reacts — a look and a
        filler line that costs no synthesis. By the time those finish, the
        answer is usually there. Waiting for the model before moving would be
        two seconds of a robot doing nothing, which reads as broken rather
        than as thinking.

        The provider is passed in rather than held: the console rebuilds it
        from the settings on every press, so a changed model takes effect
        without a restart.
        """
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )

            started = time.perf_counter()
            envelope, jpeg = await self.capture_image()
            if jpeg is None:
                return envelope

            looking = self._spawn("vision:describe", provider.describe(jpeg, prompt))
            try:
                filler = random.choice(FILLER_LINES) if speak else ""
                # The motion is fire-and-forget: it must not be able to hold
                # up the answer, and the arbiter already owns its timing. It
                # is kept even when silent — a robot that visibly looks before
                # answering is the point, and it makes no sound.
                if await self.ensure_can_move():
                    self._spawn("emotion:curious", self.play_motion("curious"))
                if filler:
                    # Only when this call owns the reply. The conversation
                    # loop covers its own silence, and two cover lines in a
                    # row is one robot interrupting itself.
                    await self.speech.say_prepared(filler)
                covered_ms = (time.perf_counter() - started) * 1000

                described = await looking
            except BridgeError as exc:
                looking.cancel()
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                logger.warning("look_and_describe failed: %s", exc)
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL,
                    str(exc).strip() or type(exc).__name__,
                    remedy="检查「视觉模型」卡里的 Key、模型 ID 与「网络」。",
                )

            say_began = time.perf_counter()
            spoken = await self.speech.say(described.text) if speak else None

            return Result.success(
                rid, str(self.state.current),
                text=described.text,
                model=described.model,
                filler=filler,
                model_ms=round(described.latency_ms),
                first_token_ms=(
                    round(described.first_token_ms)
                    if described.first_token_ms is not None else None
                ),
                # The number a person actually feels: pressed, until the robot
                # starts saying the answer. A total that includes reading the
                # answer out loud measures the sentence's length, not the wait.
                answer_ms=round(
                    (say_began - started) * 1000
                    + (spoken.stats.first_audio_ms or 0.0)
                ) if spoken is not None else None,
                #: How much of that wait the robot spent visibly doing something.
                covered_ms=round(covered_ms),
                total_ms=round((time.perf_counter() - started) * 1000),
                speech_seconds=(
                    round(spoken.stats.audio_seconds, 2)
                    if spoken is not None else None
                ),
                spoken=spoken is not None,
            )

    # -- dancing ---------------------------------------------------------
    async def _start_dance(self, style: str = "dance", speed: float | None = None,
                           intensity: float = 1.0,
                           choice: str = "") -> asyncio.Task | None:
        """Begin a looping choreography. The caller must stop it.

        Three styles, because which one reads better over a song is a
        judgement about a robot in a room rather than something the numbers
        settle: the dances at full speed, the same dances slower, or a smaller
        sway. Watched once, the dances were the right size and the wrong
        tempo — hence "slow" being the default for singing — but both
        alternatives are kept so they can be compared again.

        Loops are the one thing the arbiter does not time-box, which is what
        lets a dance last as long as the music. The price is that nothing
        stops it on its own, so every caller pairs this with _stop_dance in a
        finally — a robot left dancing after the music ends is the failure
        this shape invites.
        """
        from ..motion.presets import DANCES, SING_MOTIONS, slower

        if not await self.ensure_can_move():
            return None
        # Both the speed and the size arrive from the caller, which resolves
        # them per press. Read from the config held since startup, they were
        # settings the page could save and the robot would ignore.
        if speed is None:
            speed = self.config.motion.sing_speed
        # Random is right for a demonstration and wrong for comparing
        # settings: the three dances have different natural tempos, so the
        # same speed looks different depending which one came up.
        pool = SING_MOTIONS if style == "gentle" else DANCES
        name = choice if choice in pool else random.choice(pool)
        preset = PRESETS[name]
        if style == "slow":
            preset = slower(preset, speed)
        rid = current_request_id()

        async def _forever() -> None:
            try:
                await self.arbiter.submit(preset, intensity=intensity, request_id=rid)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("dance %s stopped: %s", name, exc)

        logger.info(
            "dancing: %s (%s, %.0f%% speed, %.0f%% size)",
            name, style, (speed if style == "slow" else 1.0) * 100, intensity * 100,
        )
        return self._spawn(f"dance:{name}", _forever())

    async def _stop_dance(self, task: asyncio.Task | None) -> None:
        """Stop the choreography, then settle, in that order.

        The order is not cosmetic. This runs from a `finally`, and the caller
        it runs for is often being cancelled — a browser tab closed, a request
        timed out. Surviving one cancellation is fine: the awaits in a
        `finally` still run. Surviving a *second* one is not, and a closed tab
        followed by a stopping server is exactly two. The second cancellation
        lands while this is awaiting and ends it partway through, so with the
        settle first the `task.cancel()` was the half that never ran and the
        dance loop was left going with nothing holding a reference to it.
        Measured, both orderings, two cancellations: old orphans it, new does
        not.

        The settle is shielded for the same reason: a robot that has been told
        to stop dancing and is left mid-pose is the outcome this exists to
        prevent.
        """
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        # Neutral is SAFETY priority, so it preempts the loop rather than
        # queueing behind something that never ends.
        try:
            await asyncio.shield(
                self.motion.reset_pose(request_id=current_request_id())
            )
        except asyncio.CancelledError:
            logger.warning("cancelled while settling after dancing")
        except Exception as exc:
            logger.warning("could not settle after dancing: %s", exc)

    async def dance(self, seconds: float = 8.0) -> Result:
        """Dance for a while with no music. Used to show the motion alone."""
        seconds = max(1.0, min(float(seconds), 60.0))
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            task = await self._start_dance()
            if task is None:
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    "The robot's motors are disabled, so it cannot move.",
                    remedy="Check the robot is powered and awake, then retry.",
                )
            started = time.perf_counter()
            try:
                await asyncio.sleep(seconds)
            finally:
                await self._stop_dance(task)
            return Result.success(
                rid, str(self.state.current), outcome="danced",
                seconds=round(time.perf_counter() - started, 1),
            )

    async def body_turn(self) -> Result:
        """Show the base off: the one motion that turns the whole robot.

        Its own method rather than a name passed to play_motion, for the same
        reason `dance` is: play_motion only accepts AGENT_MOTIONS, and this
        does not belong there. A full turn is a thing to show somebody, not a
        gesture to drop into a sentence — and the console is a person pressing
        a button, which is a different question from what a model may ask for.
        """
        from ..motion.presets import PRESETS

        with request_context() as rid:
            if not await self.ensure_live() or not await self.ensure_can_move():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_NOT_READY,
                    "The robot cannot move right now.",
                    remedy="Check it is powered and awake, then retry.",
                )
            started = time.perf_counter()
            try:
                outcome = await self.arbiter.submit(
                    PRESETS["body_turn"], intensity=1.0, request_id=rid,
                )
            except Exception as exc:
                logger.error("body_turn failed: %s", exc)
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL, str(exc),
                    remedy=_DEFAULT_REMEDY,
                )
            return Result.success(
                rid, str(self.state.current), outcome=str(outcome),
                seconds=round(time.perf_counter() - started, 1),
            )

    async def sing(self, path, *, seconds: float, title: str,
                   style: str | None = None, speed: float | None = None,
                   intensity: float | None = None, choice: str | None = None) -> Result:
        """Announce, then play. The announcement is the whole difference.

        A speaker plays music; it does not say it is about to. Together with
        the sound coming from the robot's own body, the head moving in time,
        and nothing else in the room making noise, that is most of what makes
        an audience hear singing rather than playback — more, I think, than
        the timbre does, though the timbre has to match the speaking voice or
        the first second gives it away.
        """
        # Claimed before a word is said: during the announcement the robot is
        # committed to singing, so a stop pressed then has to be able to stop
        # it. Without this it found nothing to stop and the music started
        # anyway, unstoppable for the rest of the track.
        token = self.music.arm()
        intro = random.choice(SING_INTROS)
        await self.speech.say_prepared(intro)
        result = await self.play_track(
            path, seconds=seconds, title=title, token=token, dance=True,
            # Passed in rather than read from the config held since startup:
            # this is a setting somebody changes on the page in order to watch
            # the difference, and "saved, but restart to see it" is the trap
            # the whole settings store exists to avoid.
            style=style or self.config.motion.sing_style,
            speed=speed if speed is not None else self.config.motion.sing_speed,
            intensity=(
                intensity if intensity is not None
                else self.config.motion.sing_intensity
            ),
            choice=choice if choice is not None else self.config.motion.sing_dance,
        )
        if result.ok:
            result.data["intro"] = intro
        return result

    async def play_track(self, path, *, seconds: float, title: str,
                         token: int | None = None, dance: bool = False,
                         style: str = "dance", speed: float | None = None,
                         intensity: float = 1.0, choice: str = "") -> Result:
        """Play a track, optionally dancing to it.

        Three layers end up on the head at once and none of them know about
        each other: the choreography the arbiter is playing, the daemon's
        audio-reactive wobble added on top of it, and the track itself. That
        is why the wobble was built as an offset rather than a second
        controller — it can be switched on over anything.
        """
        with request_context() as rid:
            if not await self.ensure_live():
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.ROBOT_UNREACHABLE,
                    "Lost the connection to the robot; reconnecting.",
                    remedy="Retry in a moment, or check reachy_status.",
                )
            dancing = (
                await self._start_dance(style, speed, intensity, choice)
                if dance else None
            )
            try:
                await self.state.touch()
                played = await self.music.play(
                    path,
                    max_seconds=self.config.music.max_seconds,
                    wobble=self.config.motion.speech_wobble,
                    token=token,
                    lead_s=self.config.music.lead_s,
                )
            except BridgeError as exc:
                return Result.failure(
                    rid, str(self.state.current), exc.code, exc.message,
                    exc.remedy or _DEFAULT_REMEDY,
                )
            except Exception as exc:
                logger.warning("could not play %s: %s", title, exc)
                return Result.failure(
                    rid, str(self.state.current), ErrorCode.INTERNAL,
                    str(exc).strip() or type(exc).__name__, remedy=_DEFAULT_REMEDY,
                )
            finally:
                # A choreography that ended on its own did not finish — it was
                # cut short, almost always by the link dropping. Reporting the
                # song as danced would be describing a performance nobody saw.
                cut_short = dancing is not None and dancing.done()
                # Always, on every path: a robot still dancing after the music
                # stopped is what this shape invites.
                await self._stop_dance(dancing)
            return Result.success(
                rid, str(self.state.current), title=title,
                # Started *and* got as far as playing. A dance that existed for
                # the moment between a stop and the music not starting is not
                # something anybody saw.
                danced=(
                    dancing is not None and played.stats.audio_seconds > 0
                    and not cut_short
                ),
                #: The dance stopped before the music did.
                interrupted=cut_short,
                style=style if dancing is not None else None,
                speed=speed if dancing is not None else None,
                intensity=intensity if dancing is not None else None,
                outcome="stopped" if played.stopped else "played",
                track_seconds=round(seconds, 1),
                played_seconds=round(played.stats.audio_seconds, 1),
            )

    # -- the acknowledge path -------------------------------------------
    async def acknowledge(self, next_state: State = State.THINKING) -> float:
        """Give the user physical feedback immediately, before any model call.

        Sprint 1 acceptance requires this to reach the first motor command
        within 200ms of the ASR result, because that — not total round-trip
        time — is what decides whether the robot feels responsive.
        """
        t0 = time.perf_counter()
        await self.state.enter(next_state)
        # Yield until the arbiter has actually issued its first command.
        for _ in range(200):
            if self.arbiter.current_motion is not None:
                break
            await asyncio.sleep(0.001)
        return (time.perf_counter() - t0) * 1000
