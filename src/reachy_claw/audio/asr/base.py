"""The ASR boundary.

Recognition started out whole-recording only: push-to-talk, a fixed window,
then one request. With endpointing and barge-in in place that became the
slowest part of every turn — measured on 2026-09-14, 1.0-1.6 s after the
person stopped talking, almost all of it the service decoding a recording it
received in one burst. Streamed while they talk, the same sentences came back
115-135 ms after they stopped. Hence the optional streaming session below.

Providers receive float32 mono PCM and the rate it was sampled at.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@dataclass(slots=True)
class Transcript:
    text: str
    language: str | None = None
    duration_s: float = 0.0
    #: Wall time the provider took, so latency is attributable per layer.
    latency_ms: float = 0.0


@runtime_checkable
class TranscriptionStream(Protocol):
    """Audio fed while somebody is still talking, text when they stop.

    Optional: a provider that has `open_stream` offers it, and the listener
    falls back to transcribing the whole recording if the stream fails —
    the recording is kept locally either way.
    """

    def feed(self, audio: "np.ndarray") -> None:
        """16 kHz mono float32. Never blocks; delivery happens behind it."""
        ...

    async def finish(self) -> Transcript:
        """No more audio. Returns the final text; latency_ms counts from here."""
        ...

    async def abort(self) -> None: ...

    # Optional, read with getattr: `text`, what has been recognised so far,
    # and `changed_at`, the perf_counter of its last change. A stream that
    # offers them lets the listener tell a voice from noise — see
    # audio/listen.py, _WordsJudge.


@runtime_checkable
class ASRProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int:
        """Rate this provider expects; AudioSource resamples to match."""
        ...

    async def transcribe(self, audio: "np.ndarray", sample_rate: int) -> Transcript: ...

    async def aclose(self) -> None: ...
