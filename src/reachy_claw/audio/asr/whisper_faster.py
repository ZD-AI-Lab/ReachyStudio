"""Whisper via faster-whisper — local, CPU, and the only one Intel can run.

mlx-whisper is Apple Silicon only, so the exhibition laptop would have had no
local fallback at all: recognition, thinking, seeing and speaking would every
one of them depend on a venue's network. faster-whisper runs on CTranslate2,
which does ship an x86_64 macOS wheel, so the ears at least stay local.

The rejection rules are the same ones mlx-whisper needed, for the same
reason: reporting nothing heard is recoverable because the agent asks again,
and reporting words nobody said is not.

`model` accepts a size name (``small``), a Hugging Face repo id, or **a path
to a directory** — which is how to point this at a model already on the
machine instead of downloading another copy. See `describe_model`.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path

import numpy as np

from .base import Transcript
from .whisper_mlx import (
    NO_SPEECH_THRESHOLD,
    WHISPER_RATE,
    _TRAINING_ARTEFACTS,
)

logger = logging.getLogger("reachy_claw.audio.asr.whisper")

#: CTranslate2 releases the GIL and is thread-safe, unlike MLX — but two
#: models loaded at once is still two copies of the weights in a laptop's RAM,
#: and a warm-up overlapping a real turn is the case that happens.
_LOAD_LOCK = threading.Lock()


def describe_model(model: str) -> str:
    """What this string will actually load, in words, before anything loads.

    A model already on the machine is only usable if it is in CTranslate2
    form. A whisper.cpp `ggml-*.bin` or an OpenAI `.pt` checkpoint is not,
    however whisper-shaped its filename looks, and finding that out from a
    stack trace at a stand is the wrong time.
    """
    path = Path(model).expanduser()
    if not path.exists():
        return f"{model!r}: 会从 Hugging Face 下载（第一次要联网）"
    if path.is_file():
        return (
            f"{path}: 是一个文件，不是目录。faster-whisper 要的是 CTranslate2 "
            f"格式的模型目录；whisper.cpp 的 ggml-*.bin 和 OpenAI 的 .pt 都不能直接用"
        )
    have = {p.name for p in path.iterdir()}
    if "model.bin" in have:
        return f"{path}: CTranslate2 模型目录 ✅"
    return (
        f"{path}: 是个目录，但里面没有 model.bin —— 不像 CTranslate2 模型。"
        f"里面有：{', '.join(sorted(have)[:6])}"
    )


class FasterWhisperASR:
    def __init__(
        self,
        model: str = "small",
        *,
        language: str | None = "zh",
        initial_prompt: str | None = None,
        compute_type: str = "int8",
    ) -> None:
        # An mlx-community repo id is meaningless here and would send it
        # downloading something it cannot load. Fall back to the size name
        # rather than failing on a setting copied from an Apple Silicon
        # machine — which is exactly how this laptop will be configured.
        if model.startswith("mlx-community/"):
            size = model.rsplit("/", 1)[-1].replace("whisper-", "").replace("-mlx", "")
            logger.info("mlx model %r is not loadable here; using %r", model, size)
            model = size or "small"
        self._model = model
        self._language = language
        self._initial_prompt = initial_prompt
        self._compute_type = compute_type
        self._engine = None
        self._warm = False

    @property
    def name(self) -> str:
        return f"faster-whisper:{Path(self._model).name}"

    @property
    def sample_rate(self) -> int:
        return WHISPER_RATE

    def _load(self):
        if self._engine is None:
            from faster_whisper import WhisperModel

            with _LOAD_LOCK:
                if self._engine is None:
                    logger.info("loading %s", describe_model(self._model))
                    self._engine = WhisperModel(
                        self._model, device="cpu", compute_type=self._compute_type,
                    )
        return self._engine

    async def warmup(self) -> None:
        """Load the model up front, on a thread that cannot delay exit.

        The first transcription otherwise pays the download and the load, and
        that lands on the first thing somebody says.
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

    def _run(self, audio: np.ndarray) -> tuple[str, list, str | None]:
        segments, info = self._load().transcribe(
            audio,
            language=self._language,
            initial_prompt=self._initial_prompt,
            vad_filter=False,      # the Bridge has already endpointed this
        )
        found = list(segments)
        text = "".join(s.text for s in found).strip()
        return text, found, getattr(info, "language", None)

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != WHISPER_RATE:
            raise ValueError(
                f"whisper expects {WHISPER_RATE}Hz, got {sample_rate}Hz; "
                f"resample before calling"
            )
        started = time.perf_counter()
        text, segments, language = await asyncio.to_thread(
            self._run, audio.astype(np.float32)
        )
        return Transcript(
            text=self._reject_if_not_speech(text, segments),
            language=language,
            duration_s=audio.size / WHISPER_RATE,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    @staticmethod
    def _reject_if_not_speech(text: str, segments: list) -> str:
        """Return "" when the transcript is an artefact rather than speech."""
        if not text:
            return ""

        probabilities = [
            getattr(s, "no_speech_prob", None) for s in segments
            if getattr(s, "no_speech_prob", None) is not None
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
        self._engine = None
