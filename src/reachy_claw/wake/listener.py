"""Continuous microphone capture for wake-word detection.

This is the part of the system most likely to break. Everything else records
in short bursts; a wake word means holding the microphone open indefinitely,
and holding a link open is precisely what has failed repeatedly here — links
die while idle, and reconnects used to stack WebRTC audio chains.

So the loop is written to survive rather than to be elegant: it backs off on
error, reconnects through the controller's own machinery, and keeps counting
across the interruption so an hour-long measurement is not lost to a five
second drop.
"""

from __future__ import annotations

import asyncio
import logging
import time
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..core.controller import ReachyController
from .base import Detection, WakeWordDetector

logger = logging.getLogger("reachy_claw.wake.listener")


@dataclass(slots=True)
class Clip:
    """Audio around a detection, so a count becomes a diagnosis.

    Knowing a wake word fired twelve times says nothing about what to change.
    Hearing that it fired on a phone ringing, or on someone across the room
    saying a near-homophone, says exactly what to change.
    """

    path: Path
    detection: "Detection"


@dataclass(slots=True)
class ListenerStats:
    started_at: float = 0.0
    frames: int = 0
    detections: list[Detection] = field(default_factory=list)
    drops: int = 0
    reconnects: int = 0
    #: Times it stepped aside for a foreground listener.
    yields: int = 0
    silent_seconds: float = 0.0
    audio_seconds: float = 0.0
    clips: list[Clip] = field(default_factory=list)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def per_hour(self) -> float:
        hours = self.elapsed_s / 3600
        return len(self.detections) / hours if hours > 0 else 0.0


class WakeListener:
    """Streams the robot's microphone into a detector, indefinitely."""

    def __init__(
        self,
        controller: ReachyController,
        detector: WakeWordDetector,
        *,
        poll_interval_s: float = 0.004,
        error_backoff_s: float = 1.0,
        on_detection=None,
        clip_dir: str | Path | None = None,
        clip_before_s: float = 3.0,
        clip_after_s: float = 2.0,
    ) -> None:
        self._controller = controller
        self._detector = detector
        self._poll_interval_s = poll_interval_s
        self._error_backoff_s = error_backoff_s
        self._on_detection = on_detection
        self._clip_dir = Path(clip_dir) if clip_dir else None
        self._clip_before_s = clip_before_s
        self._clip_after_s = clip_after_s
        self._history: deque = deque()
        self._history_samples = 0
        self._pending_clip: dict | None = None
        self.stats = ListenerStats()
        self._running = False

    async def run(self, duration_s: float | None = None) -> ListenerStats:
        backend = self._controller.connection.backend
        rate, channels = await backend.audio_input_format()
        want = self._detector.frame_samples
        logger.info(
            "listening for %s (mic %dHz x%d)", self._detector.name, rate, channels
        )

        self.stats = ListenerStats(started_at=time.monotonic())
        self._running = True
        pending = np.zeros(0, dtype=np.float32)
        recording = False

        try:
            while self._running:
                if duration_s is not None and self.stats.elapsed_s >= duration_s:
                    break

                if not self._controller.connection.is_connected():
                    self.stats.drops += 1
                    recording = False
                    microphone = getattr(self._controller, "microphone", None)
                    if microphone is not None:
                        microphone.released()
                    if await self._recover():
                        self.stats.reconnects += 1
                    continue

                gate = getattr(self._controller, "microphone", None)
                if gate is not None and gate.wanted:
                    # Someone needs every sample for a moment. Step aside,
                    # say so, and come back when they are done — with a
                    # fresh buffer, or the detector hears their sentence
                    # arrive late.
                    if recording:
                        try:
                            await backend.stop_recording()
                        except Exception:
                            logger.debug("stop_recording while yielding", exc_info=True)
                        recording = False
                    gate.released()
                    pending = np.zeros(0, dtype=np.float32)
                    self.stats.yields += 1
                    await gate.wait_until_free()
                    continue

                try:
                    if not recording:
                        # Claimed before the first await, so a foreground
                        # user arriving during start_recording waits for us
                        # to notice rather than recording alongside.
                        if gate is not None:
                            gate.recording()
                        await backend.clear_input_buffer()
                        await backend.start_recording()
                        recording = True
                    chunk = await backend.get_audio_chunk()
                except Exception as exc:
                    logger.warning("capture failed: %s", exc)
                    recording = False
                    if gate is not None:
                        gate.released()     # or a foreground user waits for nothing
                    await asyncio.sleep(self._error_backoff_s)
                    continue

                if chunk is None:
                    await asyncio.sleep(self._poll_interval_s)
                    continue

                mono = self._to_mono(np.asarray(chunk, dtype=np.float32), channels)
                pending = np.concatenate([pending, mono])
                self.stats.audio_seconds += mono.size / rate
                self._remember(mono, rate)

                while pending.size >= want:
                    frame, pending = pending[:want], pending[want:]
                    self.stats.frames += 1
                    detection = self._detector.feed(
                        np.clip(frame * 32767, -32768, 32767).astype(np.int16)
                    )
                    if detection is not None:
                        await self._record(detection)
                        self._start_clip(detection, rate)
        finally:
            self._running = False
            gate = getattr(self._controller, "microphone", None)
            if gate is not None:
                gate.released()
            if self._pending_clip is not None:
                self._write_clip(rate)      # a detection near the end still counts
            try:
                await backend.stop_recording()
            except Exception:
                logger.debug("stop_recording during shutdown", exc_info=True)
        return self.stats

    def stop(self) -> None:
        self._running = False

    # -- clips ----------------------------------------------------------
    def _remember(self, mono: np.ndarray, rate: int) -> None:
        """Keep a rolling window, and finish any clip that is still filling."""
        if self._clip_dir is None:
            return
        self._history.append(mono)
        self._history_samples += mono.size
        keep = int(self._clip_before_s * rate)
        while self._history_samples - self._history[0].size > keep:
            self._history_samples -= self._history.popleft().size

        if self._pending_clip is not None:
            self._pending_clip["after"].append(mono)
            self._pending_clip["remaining"] -= mono.size
            if self._pending_clip["remaining"] <= 0:
                self._write_clip(rate)

    def _start_clip(self, detection: Detection, rate: int) -> None:
        if self._clip_dir is None or self._pending_clip is not None:
            return
        self._pending_clip = {
            "detection": detection,
            "before": list(self._history),
            "after": [],
            "remaining": int(self._clip_after_s * rate),
        }

    def _write_clip(self, rate: int) -> None:
        clip, self._pending_clip = self._pending_clip, None
        if clip is None or self._clip_dir is None:
            return
        audio = np.concatenate(clip["before"] + clip["after"])
        self._clip_dir.mkdir(parents=True, exist_ok=True)
        detection = clip["detection"]
        name = (
            f"{time.strftime('%H%M%S')}-{detection.phrase}"
            f"-{detection.score:.2f}.wav"
        )
        path = self._clip_dir / name
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(
                np.clip(audio * 32767, -32768, 32767).astype(np.int16).tobytes()
            )
        self.stats.clips.append(Clip(path=path, detection=detection))
        logger.info("saved %s", path)

    # -- internals ------------------------------------------------------
    async def _record(self, detection: Detection) -> None:
        angle = await self._angle()
        detection = Detection(
            detection.phrase, detection.score, detection.at, angle
        )
        self.stats.detections.append(detection)
        logger.info(
            "wake score %.2f angle %s",
            detection.score,
            f"{angle:.2f}" if angle is not None else "?",
        )
        if self._on_detection is not None:
            result = self._on_detection(detection)
            if asyncio.iscoroutine(result):
                await result

    async def _angle(self) -> float | None:
        """Direction of arrival, used to tell "spoken to me" from "spoken near me"."""
        backend = self._controller.connection.backend
        rest = getattr(backend, "_rest", None)
        host = getattr(backend, "host", None)
        if rest is None or host is None:
            return None
        try:
            def _get():
                response = rest().get(
                    f"http://{host}:{backend.port}/api/state/doa", timeout=2
                )
                return response.json().get("angle")
            return await asyncio.to_thread(_get)
        except Exception:
            return None

    async def _recover(self) -> bool:
        try:
            await self._controller.connection.disconnect()
            await self._controller.connection.connect()
            logger.info("microphone stream reconnected")
            return True
        except Exception as exc:
            logger.warning("reconnect failed: %s", exc)
            await asyncio.sleep(self._error_backoff_s)
            return False

    @staticmethod
    def _to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
        if channels <= 1 or samples.size == 0:
            return samples
        usable = (samples.size // channels) * channels
        return samples[:usable].reshape(-1, channels).mean(axis=1)
