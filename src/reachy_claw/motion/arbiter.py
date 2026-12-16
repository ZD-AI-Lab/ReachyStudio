"""The Motion Arbiter: the single owner of the motors.

Everything that moves the robot goes through here — explicit tool calls,
system animations, safety resets.  That is the invariant that lets a faster
path (a reflex layer, a local model) be added later as just another caller,
without restructuring anything.

Contention rules
----------------
* **Priority preempts.**  SAFETY > EXPLICIT > AMBIENT.  A nod interrupts the
  thinking animation; the animation resumes when the nod finishes.
* **Repeats merge, they do not error.**  An agent that calls ``nod`` five times
  in a row gets one nod and five successful results.  Returning a rate-limit
  error would just make the model retry, amplifying the problem.
* **A different action at the same priority overrides.**  ``look_left``
  immediately followed by ``look_right`` should end up looking right, not
  queue two moves.
* **Every motion is time-boxed.**  A move that overruns is cancelled and the
  robot returns to neutral.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import StrEnum

from ..backend.base import RobotBackend
from ..obs.trace import current_request_id
from .presets import MotionPreset, Priority

logger = logging.getLogger("reachy_claw.motion.arbiter")


class _ArbiterTimeout(Exception):
    """Raised only by the arbiter's own time-box.

    Python 3.11 merged asyncio.TimeoutError into the builtin TimeoutError, and
    the Reachy SDK raises a plain TimeoutError of its own ("Task did not
    complete in time.") when the daemon does not acknowledge a move. Catching
    TimeoutError directly therefore misreports a backend failure as our own
    time-box expiring — which on hardware surfaced as a motion that reported
    success while the robot had not moved.
    """



class Outcome(StrEnum):
    PLAYED = "played"          # ran to completion
    MERGED = "merged"          # collapsed into an identical in-flight request
    SUPERSEDED = "superseded"  # a newer request at the same priority replaced it
    PREEMPTED = "preempted"    # a higher-priority request took the motors
    TIMEOUT = "timeout"        # exceeded motion_max_s, robot returned to neutral
    FAILED = "failed"          # the backend rejected it; the caller gets the error


@dataclass(slots=True)
class _Job:
    preset: MotionPreset
    intensity: float
    request_id: str
    future: asyncio.Future[Outcome]
    submitted_at: float
    task: asyncio.Task | None = field(default=None)
    error: BaseException | None = field(default=None)

    @property
    def key(self) -> str:
        return self.preset.name

    @property
    def priority(self) -> Priority:
        return self.preset.priority

    def settle(self, outcome: Outcome) -> None:
        if not self.future.done():
            self.future.set_result(outcome)


class MotionArbiter:
    """Serialises access to the motors."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        min_interval_s: float = 0.08,
        motion_max_s: float = 5.0,
    ) -> None:
        self._backend = backend
        self._min_interval_s = min_interval_s
        self._motion_max_s = motion_max_s

        self._current: _Job | None = None
        self._ambient: _Job | None = None   # animation to resume after preemption
        #: The task running it, owned here so there can only ever be one.
        #:
        #: There used to be none, and `loop.create_task(self._run_ambient(...))`
        #: put the only reference on the event loop's own bookkeeping. Two
        #: paths start an ambient — play_ambient, and the resume at the end of
        #: every job — and a conversation's rapid state changes let both fire
        #: for the same job. Both then ran `_run`, both assigned `job.task`,
        #: and the second assignment discarded the first task's only handle.
        #: Stopping the ambient afterwards cancelled the task it could see and
        #: left the other one looping for as long as the process lived,
        #: invisible to `current_motion`, to `stop_ambient` and to the
        #: controller's task registry alike.
        self._ambient_task: asyncio.Task | None = None
        self._last_started: dict[str, float] = {}
        self._closed = False

    # -- public API -----------------------------------------------------
    async def submit(
        self,
        preset: MotionPreset,
        *,
        intensity: float = 0.6,
        request_id: str | None = None,
    ) -> Outcome:
        """Submit a motion and wait for its outcome. Never raises on contention."""
        if self._closed:
            raise RuntimeError("arbiter is closed")

        loop = asyncio.get_running_loop()
        now = loop.time()
        job = _Job(
            preset=preset,
            intensity=intensity,
            request_id=request_id or current_request_id(),
            future=loop.create_future(),
            submitted_at=now,
        )

        current = self._current
        if current is not None and not current.future.done():
            # Identical motion still running within the merge window -> collapse.
            if (
                current.key == job.key
                and now - self._last_started.get(job.key, -1e9) <= self._merge_window(preset)
            ):
                logger.info("motion merged: %s", job.key, extra={"motion": job.key})
                return Outcome.MERGED

            if job.priority < current.priority:
                # Higher priority wins the motors. Remember an ambient loop
                # so it can resume once the urgent work is done.
                if current.priority is Priority.AMBIENT and current.preset.loop:
                    self._ambient = current
                self._cancel_current(Outcome.PREEMPTED)
            elif job.priority == current.priority:
                if current.preset.interruptible:
                    self._cancel_current(Outcome.SUPERSEDED)
                else:
                    # A non-interruptible move (safety reset) must finish first.
                    await current.future
            else:
                # Lower priority than what is running (an animation arriving
                # while an explicit action plays): drop it rather than queue,
                # so animations never pile up behind actions.
                logger.debug("motion dropped (lower priority): %s", job.key)
                return Outcome.SUPERSEDED

        return await self._run(job)

    async def play_ambient(
        self, preset: MotionPreset, *, request_id: str | None = None
    ) -> None:
        """Start a looping system animation in the background."""
        await self.stop_ambient()
        loop = asyncio.get_running_loop()
        job = _Job(
            preset=preset,
            intensity=1.0,
            request_id=request_id or current_request_id(),
            future=loop.create_future(),
            submitted_at=loop.time(),
        )
        self._ambient = job
        if self._current is None or self._current.future.done():
            self._start_ambient(job)
        # else: an explicit action holds the motors; it resumes us on completion.

    def _start_ambient(self, job: _Job) -> None:
        """Start the ambient animation, replacing whatever was running.

        Every path that starts one goes through here, so "at most one" is a
        property of the code rather than of the interleaving.
        """
        previous = self._ambient_task
        if previous is not None and not previous.done():
            previous.cancel()
        self._ambient_task = asyncio.ensure_future(self._run_ambient(job))

    async def _run_ambient(self, job: _Job) -> None:
        """Background ambient playback: failures stop the loop, they never raise.

        The check below closes a race that reached a person: an animation
        stopped in the moment between being scheduled and being run was not
        yet `_current`, so stop_ambient found nothing to cancel and the loop
        started immediately afterwards and never stopped. Ending a
        conversation looked exactly like that — the page said it was over and
        the robot kept moving.
        """
        if self._ambient is not job:
            logger.info("ambient %s was stopped before it started", job.key)
            job.settle(Outcome.SUPERSEDED)
            return
        try:
            await self._run(job)
        except Exception as exc:
            logger.warning("ambient animation %s stopped: %s", job.key, exc)
            self._ambient = None

    async def stop_ambient(self) -> None:
        self._ambient = None
        task, self._ambient_task = self._ambient_task, None
        if task is not None and not task.done():
            task.cancel()
        cur = self._current
        if cur is not None and cur.priority is Priority.AMBIENT and not cur.future.done():
            self._cancel_current(Outcome.SUPERSEDED)
            await asyncio.sleep(0)

    async def close(self) -> None:
        self._closed = True
        self._ambient = None
        if self._ambient_task is not None and not self._ambient_task.done():
            self._ambient_task.cancel()
        self._ambient_task = None
        self._cancel_current(Outcome.SUPERSEDED)
        await asyncio.sleep(0)

    @property
    def ambient_motion(self) -> str | None:
        """The looping animation, if one is playing.

        Reported separately from `current_motion` because an ambient that has
        been preempted is still owed a resume, and because an ambient nobody
        can name is how one came to be moving the robot with every other
        reading saying idle.
        """
        task = self._ambient_task
        if task is None or task.done():
            return None
        job = self._ambient
        return job.key if job is not None else "?"

    @property
    def current_motion(self) -> str | None:
        cur = self._current
        return cur.key if cur is not None and not cur.future.done() else None

    # -- internals ------------------------------------------------------
    def _merge_window(self, preset: MotionPreset) -> float:
        """Repeats collapse while the motion is still visibly playing."""
        return max(self._min_interval_s, preset.nominal_duration)

    def _cancel_current(self, outcome: Outcome) -> None:
        cur = self._current
        if cur is None:
            return
        if cur.task is not None and not cur.task.done():
            cur.task.cancel()
        cur.settle(outcome)
        self._current = None

    async def _run(self, job: _Job) -> Outcome:
        # A job carries the only handle to the task playing it, so running one
        # twice replaces that handle and strands the first task: it keeps
        # moving the robot and nothing can reach it to stop it.
        if job.task is not None and not job.task.done():
            logger.warning(
                "motion %s is already playing; refusing to start it twice",
                job.key, extra={"motion": job.key},
            )
            return Outcome.SUPERSEDED
        loop = asyncio.get_running_loop()
        self._current = job
        self._last_started[job.key] = loop.time()
        job.task = asyncio.ensure_future(self._play(job))
        try:
            await job.task
            job.settle(Outcome.PLAYED)
        except asyncio.CancelledError:
            # Settled by whoever cancelled us (PREEMPTED / SUPERSEDED).
            job.settle(Outcome.SUPERSEDED)
        except _ArbiterTimeout:
            logger.warning(
                "motion %s exceeded %.1fs; returning to neutral",
                job.key, self._motion_max_s, extra={"motion": job.key},
            )
            await self._safe_neutral()
            job.settle(Outcome.TIMEOUT)
        except Exception as exc:
            # A failed motion must never be reported as success: the agent
            # would believe the robot moved when it did not.
            logger.warning("motion %s failed: %s", job.key, exc)
            job.error = exc
            await self._safe_neutral()
            job.settle(Outcome.FAILED)
        finally:
            if self._current is job:
                self._current = None
            if job.error is not None:
                # Do not respawn an animation against a broken backend; that
                # turns one failure into a hot loop of failures.
                self._ambient = None
            await self._maybe_resume_ambient()
        outcome = await job.future
        if job.error is not None:
            raise job.error
        return outcome

    async def _play(self, job: _Job) -> None:
        preset = job.preset
        factor = job.intensity if preset.scalable else 1.0

        loop = asyncio.get_running_loop()

        async def _frames() -> None:
            # Backend contract: goto() returns when the move has completed, so
            # the backend normally sets the pace.  Looping animations must not
            # depend on that: a backend that returns instantly would turn the
            # loop into a busy-wait and starve the event loop.  So loops are
            # paced here, and every frame yields regardless.
            while True:
                for kf in preset.keyframes:
                    head = kf.head.scaled(factor) if kf.head is not None else None
                    antennas = kf.antennas
                    body_yaw = kf.body_yaw
                    if preset.scalable:
                        if antennas is not None:
                            antennas = (antennas[0] * factor, antennas[1] * factor)
                        # The body turns with everything else. Scaling the head
                        # while the base keeps its full sweep looks like two
                        # different motions happening at once.
                        if body_yaw is not None:
                            body_yaw = body_yaw * factor
                    started = loop.time()
                    if head is None and antennas is None and body_yaw is None:
                        # A keyframe that commands nothing is a deliberate
                        # hold: it owns the motors for its duration so that
                        # nothing else moves the robot, and sending a goto
                        # with three Nones would be asking the daemon to
                        # interpret an empty instruction.
                        await asyncio.sleep(kf.duration)
                        await asyncio.sleep(0)
                        continue
                    await self._backend.goto(
                        head=head,
                        antennas=antennas,
                        body_yaw=body_yaw,
                        duration=kf.duration,
                    )
                    if preset.loop:
                        remaining = kf.duration - (loop.time() - started)
                        if remaining > 0:
                            await asyncio.sleep(remaining)
                    await asyncio.sleep(0)
                if not preset.loop:
                    return

        if preset.loop:
            await _frames()          # runs until cancelled
            return
        started = loop.time()
        # A preset may ask for a longer box, never a shorter one: the default
        # is a watchdog, and a preset that could shrink it could hide a motion
        # that hangs. body_turn is the one that needs it — thirteen seconds at
        # a speed that does not look like a malfunction.
        box = max(self._motion_max_s, preset.max_seconds or 0.0)
        try:
            await asyncio.wait_for(_frames(), box)
        except TimeoutError as exc:
            # Distinguish our own time-box from a TimeoutError raised by the
            # backend: only ours can fire at (or after) the deadline.
            if loop.time() - started >= box * 0.95:
                raise _ArbiterTimeout(preset.name) from exc
            raise

    async def _safe_neutral(self) -> None:
        from .presets import PRESETS

        if not self._backend.is_connected():
            logger.warning("skipping safety reset: backend is not connected")
            return
        try:
            kf = PRESETS["neutral"].keyframes[0]
            await self._backend.goto(
                head=kf.head, antennas=kf.antennas,
                body_yaw=kf.body_yaw, duration=kf.duration,
            )
        except Exception as exc:
            logger.warning("safety reset to neutral failed: %s", exc)

    async def _maybe_resume_ambient(self) -> None:
        """Restart the paused animation — unless there is nothing left to run on.

        This is reached from a job's teardown, which can happen as the loop is
        being torn down: an arbiter dropped without close() leaves an animation
        that tries to resume onto an event loop that no longer exists. During
        interpreter shutdown that is a segfault, not an exception.
        """
        ambient = self._ambient
        if ambient is None or self._current is not None or self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.debug("no running loop; not resuming %s", ambient.key)
            self._ambient = None
            return
        if ambient.future.done():
            ambient = _Job(
                preset=ambient.preset, intensity=ambient.intensity,
                request_id=ambient.request_id, future=loop.create_future(),
                submitted_at=loop.time(),
            )
            self._ambient = ambient
        logger.debug("resuming ambient animation: %s", ambient.key)
        self._start_ambient(ambient)
