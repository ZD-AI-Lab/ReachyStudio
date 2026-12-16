"""Whisper via MLX — local, Apple-Silicon accelerated, Chinese-capable.

Chosen for V0.1 because it needs no API key and no network, which keeps the
listening path independent of whichever cloud vendor is picked for speech out.
Transcription runs on a thread: it is CPU/GPU-bound and would otherwise stall
the event loop, freezing the robot's animations mid-utterance.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np

from .base import Transcript

logger = logging.getLogger("reachy_claw.audio.asr.whisper")

#: Whisper is trained on 16 kHz audio; anything else must be resampled first.
WHISPER_RATE = 16000

#: MLX is not safe to call from several threads at once — concurrent inference
#: segfaults the interpreter rather than raising. Two paths can overlap without
#: anyone intending it: a background warm-up still running when a transcription
#: arrives, or a second provider built for a connectivity test while the
#: controller's own is warming. The lock is module-level because the hazard is
#: the library, not any one instance of this class.
_MLX_LOCK = threading.Lock()

#: Above this, Whisper itself believes the segment contains no speech.
NO_SPEECH_THRESHOLD = 0.6

#: Subtitle credits leaked from Whisper's training data. It emits these on
#: near-silent audio, and one turned up in Sprint 4b acceptance on nothing but
#: room noise. An agent handed one of these believes the user said it.
_TRAINING_ARTEFACTS = (
    "字幕by", "字幕組", "字幕组", "由字幕", "請不吝點贊", "请不吝点赞",
    "訂閱轉發", "订阅转发", "明鏡與點點欄目", "明镜与点点栏目",
    "Amara.org", "amara.org", "Subtitles by",
)


class MLXWhisperASR:
    def __init__(
        self,
        model: str = "mlx-community/whisper-small-mlx",
        *,
        language: str | None = "zh",
        initial_prompt: str | None = None,
    ) -> None:
        self._model = model
        self._language = language
        self._initial_prompt = initial_prompt
        self._warm = False

    @property
    def name(self) -> str:
        return f"mlx-whisper:{self._model.rsplit('/', 1)[-1]}"

    @property
    def sample_rate(self) -> int:
        return WHISPER_RATE

    async def warmup(self) -> None:
        """Load the model once, up front, on a thread that cannot delay exit.

        The first transcription otherwise pays model download and load, which
        would land on the user's first sentence. It runs on a daemon thread
        rather than through asyncio.to_thread because the executor's threads
        are joined at interpreter shutdown: cancelling the await does not stop
        the work, so a server killed mid-warm-up would linger for the whole
        load before exiting.
        """
        if self._warm:
            return
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()
        started = time.perf_counter()

        def _work() -> None:
            try:
                self._run(np.zeros(WHISPER_RATE // 2, dtype=np.float32))
            except Exception as exc:
                logger.warning("whisper warm-up failed: %s", exc)
            finally:
                try:
                    loop.call_soon_threadsafe(finished.set)
                except RuntimeError:
                    pass      # the server shut down while the model was loading

        threading.Thread(target=_work, daemon=True, name="whisper-warmup").start()
        await finished.wait()
        self._warm = True
        logger.info("whisper warm (%s) in %.1fs", self.name, time.perf_counter() - started)

    def _run(self, audio: np.ndarray) -> dict:
        import mlx_whisper

        with _MLX_LOCK:
            return mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self._model,
                language=self._language,
                initial_prompt=self._initial_prompt,
                fp16=True,
            )

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != WHISPER_RATE:
            raise ValueError(
                f"whisper expects {WHISPER_RATE}Hz, got {sample_rate}Hz; "
                f"resample before calling"
            )
        started = time.perf_counter()
        result = await asyncio.to_thread(self._run, audio.astype(np.float32))
        text = self._reject_if_not_speech(
            (result.get("text") or "").strip(), result.get("segments") or []
        )
        return Transcript(
            text=text,
            language=result.get("language"),
            duration_s=audio.size / WHISPER_RATE,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _reject_if_not_speech(text: str, segments: list) -> str:
        """Return "" when the transcript is an artefact rather than speech.

        Reporting nothing heard is always recoverable — the agent asks again.
        Reporting words nobody said is not: the agent answers a question that
        was never asked.
        """
        if not text:
            return ""

        probabilities = [
            s.get("no_speech_prob") for s in segments
            if s.get("no_speech_prob") is not None
        ]
        if probabilities:
            mean = sum(probabilities) / len(probabilities)
            if mean > NO_SPEECH_THRESHOLD:
                logger.info(
                    "discarding transcript (%d characters): whisper reports no speech "
                    "(no_speech_prob %.2f)", len(text), mean,
                )
                return ""

        for artefact in _TRAINING_ARTEFACTS:
            if artefact in text:
                logger.info(
                    "discarding transcript (%d characters): training-data artefact", len(text)
                )
                return ""
        return text

    async def aclose(self) -> None:
        return None
