"""Camera service: always hold the newest frame.

Probe C measured the WebRTC video stream on this robot:

    first frame        1.32s .. 8.80s   (highly variable)
    steady-state gap   p50 34.6ms, p95 144ms
    stalls             3 per 30s, longest 4.1s

So a tool that grabs a frame on demand would routinely make the agent — and
the person in front of the robot — wait several seconds. Instead a background
task keeps pulling frames, and ``reachy_see`` answers from that cache
immediately, reporting how old the frame is so the agent can judge it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

from ..backend.base import RobotBackend
from ..core.errors import CameraUnavailable

logger = logging.getLogger("reachy_claw.vision")


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    jpeg: bytes
    width: int
    height: int
    captured_at: float
    #: Mean pixel value, 0-255. A near-black frame is worth flagging: a VLM
    #: handed one will happily invent a scene rather than say it cannot see.
    brightness: float = 0.0

    @property
    def too_dark(self) -> bool:
        return self.brightness < 12.0

    def age_s(self, now: float | None = None) -> float:
        return (now if now is not None else time.monotonic()) - self.captured_at

    @property
    def size_kb(self) -> float:
        return round(len(self.jpeg) / 1024, 1)


class CameraService:
    """Polls the backend for frames and keeps the most recent one encoded."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        poll_interval_s: float = 0.03,
        max_width: int = 1024,
        jpeg_quality: int = 75,
        stale_after_s: float = 5.0,
        first_frame_timeout_s: float = 10.0,
        error_backoff_s: float = 1.0,
    ) -> None:
        self._backend = backend
        self._poll_interval_s = poll_interval_s
        self._max_width = max_width
        self._jpeg_quality = jpeg_quality
        self._stale_after_s = stale_after_s
        self._first_frame_timeout_s = first_frame_timeout_s
        self._error_backoff_s = error_backoff_s

        self._latest: CapturedFrame | None = None
        self._task: asyncio.Task | None = None
        self._first_frame = asyncio.Event()
        self._frames_seen = 0
        self._last_error: str | None = None

    # -- lifecycle ------------------------------------------------------
    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._first_frame = asyncio.Event()
        self._task = asyncio.ensure_future(self._poll_loop())
        logger.info("camera service started")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        logger.info("camera service stopped (%d frames seen)", self._frames_seen)

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    # -- reading --------------------------------------------------------
    async def capture(self) -> CapturedFrame:
        """Return the newest frame. Waits only when none has arrived yet."""
        if self._latest is None:
            try:
                await asyncio.wait_for(
                    self._first_frame.wait(), self._first_frame_timeout_s
                )
            except (asyncio.TimeoutError, TimeoutError):
                raise CameraUnavailable(
                    f"No camera frame arrived within {self._first_frame_timeout_s:.0f}s"
                    + (f" (last error: {self._last_error})" if self._last_error else ""),
                    remedy="Call reachy_status to check the robot, then retry.",
                ) from None

        frame = self._latest
        assert frame is not None
        age = frame.age_s()
        if age > self._stale_after_s:
            raise CameraUnavailable(
                f"The newest camera frame is {age:.1f}s old; the video stream "
                f"has stalled"
                + (f" (last error: {self._last_error})" if self._last_error else ""),
                remedy="Retry in a moment, or call reachy_status.",
            )
        return frame

    async def capture_new(self, timeout_s: float = 1.2) -> CapturedFrame:
        """A frame that arrived after this call, not the one already cached.

        The cache holds whatever came last, which after the robot stops moving
        is still a frame taken while it moved — and a blurred one is exactly
        what the vision model cannot read. Falls back to the cached frame
        rather than failing: a late picture beats no picture.
        """
        seen = self._frames_seen
        deadline = asyncio.get_running_loop().time() + timeout_s
        while self._frames_seen <= seen:
            if asyncio.get_running_loop().time() >= deadline:
                logger.info("no new frame within %.1fs; using the cached one", timeout_s)
                break
            await asyncio.sleep(0.01)
        return await self.capture()

    def stats(self) -> dict[str, object]:
        frame = self._latest
        return {
            "running": self.running,
            "frames_seen": self._frames_seen,
            "age_ms": round(frame.age_s() * 1000) if frame else None,
            "last_error": self._last_error,
        }

    # -- internals ------------------------------------------------------
    async def _poll_loop(self) -> None:
        while True:
            try:
                raw = await self._backend.get_frame()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Never spin on a broken backend: one Sprint 1 defect turned a
                # dropped connection into 139k log lines in 35 seconds.
                if str(exc) != self._last_error:
                    logger.warning("camera poll failed: %s", exc)
                self._last_error = str(exc)
                await asyncio.sleep(self._error_backoff_s)
                continue

            if raw is None:
                await asyncio.sleep(self._poll_interval_s)
                continue

            try:
                self._latest = self._encode(raw)
            except Exception as exc:
                logger.warning("frame encode failed: %s", exc)
                self._last_error = str(exc)
                await asyncio.sleep(self._error_backoff_s)
                continue

            self._frames_seen += 1
            self._last_error = None
            if not self._first_frame.is_set():
                logger.info(
                    "first frame after %.2fs (%dx%d, %.1fkB)",
                    0.0, self._latest.width, self._latest.height, self._latest.size_kb,
                )
                self._first_frame.set()
            await asyncio.sleep(self._poll_interval_s)

    def _encode(self, raw) -> CapturedFrame:
        import cv2

        height, width = raw.shape[:2]
        if width > self._max_width:
            scale = self._max_width / width
            raw = cv2.resize(
                raw, (self._max_width, int(height * scale)), interpolation=cv2.INTER_AREA
            )
            height, width = raw.shape[:2]

        ok, buffer = cv2.imencode(
            ".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        return CapturedFrame(
            jpeg=buffer.tobytes(),
            width=width,
            height=height,
            captured_at=time.monotonic(),
            brightness=round(float(raw.mean()), 1),
        )
