"""openWakeWord: open source, offline, no account.

Its pretrained phrases are English, which is fine for the job it is first
needed for — measuring how often *any* wake word fires by accident in a noisy
room. A room that trips "hey jarvis" twenty times an hour will trip a Chinese
phrase too, and that number decides whether this approach is viable at all
before anyone invests in a custom model.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .base import Detection

logger = logging.getLogger("reachy_claw.wake.oww")

SAMPLE_RATE = 16000
#: openWakeWord consumes 80ms frames.
FRAME_SAMPLES = 1280


class OpenWakeWordDetector:
    def __init__(
        self,
        phrase: str = "hey_jarvis",
        *,
        threshold: float = 0.5,
        refractory_s: float = 2.0,
    ) -> None:
        from openwakeword.model import Model

        self._phrase = phrase
        self._threshold = threshold
        self._refractory_s = refractory_s
        self._model = Model(wakeword_models=[phrase], inference_framework="onnx")
        self._last_fired = 0.0
        self.frames_seen = 0
        self.peak_score = 0.0

    @property
    def name(self) -> str:
        return f"openwakeword:{self._phrase}"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def frame_samples(self) -> int:
        return FRAME_SAMPLES

    def feed(self, frame: np.ndarray) -> Detection | None:
        self.frames_seen += 1
        scores = self._model.predict(frame)
        score = max(scores.values()) if scores else 0.0
        self.peak_score = max(self.peak_score, score)
        if score < self._threshold:
            return None

        now = time.monotonic()
        if now - self._last_fired < self._refractory_s:
            # One utterance spans many frames; without this a single "hey
            # jarvis" would be counted as a dozen detections.
            return None
        self._last_fired = now
        return Detection(phrase=self._phrase, score=float(score), at=now)

    def reset(self) -> None:
        self._model.reset()
        self._last_fired = 0.0
