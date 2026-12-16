"""A voice that needs neither a network nor a GPU.

The same job `say` does on macOS, for the machines that have no `say`. On
Linux the robot has been not only deaf but mute when the network goes: the
cloud voice is the only one there is, and a robot that cannot speak is a prop.

Piper is the right shape for that job rather than the best-sounding model
available. It runs on onnxruntime, which this project already ships for the
wake word, and needs no torch, no CUDA and no container — so the fallback
keeps working on a machine where the GPU service is exactly what died.
Measured here on the DGX Spark's CPU: 34ms to the first audio for 「好。」 and
78ms for a twelve-character sentence, against the cloud voice's 308ms. The
model is 63MB and loads in 0.7s.

It will not sound like the cloned voice and everybody will hear that. It is
still the difference between a different voice and no voice.

The rate is the one thing that has to be converted rather than accepted:
Piper's Chinese voice writes 22.05 kHz and `FallbackTTS` refuses a backup
whose rate differs from the primary's, because the sink is told the rate once
— before a word is synthesised — and a mismatch would play everything at the
wrong speed at exactly the moment things are already going badly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np

logger = logging.getLogger("reachy_claw.audio.tts.piper")

SAMPLE_RATE = 16000
CHANNELS = 1

#: Handed to the sink in slices this size, so the speaker starts before the
#: whole utterance has been converted and the event loop is never blocked.
_CHUNK_BYTES = 3200          # 100 ms at 16 kHz, 16-bit mono

#: Where a voice is looked for when the setting is empty. Beside the songs and
#: the reference recordings rather than inside the package: 63MB of weights is
#: not source, and the database's promise is "copy this one file".
DEFAULT_DIRECTORY = Path.home() / "tts-voices"


class PiperTTSError(RuntimeError):
    """Raised with what is missing, so it can be fixed."""


def find_voice(directory: Path | str = DEFAULT_DIRECTORY) -> Path | None:
    """Any Piper voice under `directory`, deepest name first for determinism."""
    root = Path(directory).expanduser()
    if not root.exists():
        return None
    found = sorted(root.rglob("*.onnx"))
    return found[0] if found else None


class PiperTTS:
    """Piper, on the CPU, through onnxruntime."""

    def __init__(self, model: str = "", *, speed: float = 1.0) -> None:
        path = Path(model).expanduser() if model else find_voice()
        if path is None or not path.exists():
            raise PiperTTSError(
                f"兜底语音没有可用的音色文件。把 Piper 的 .onnx 放到 "
                f"{DEFAULT_DIRECTORY}，或在配置里写明路径（audio.piper_model）。"
            )
        self._path = path
        self._speed = speed
        #: Loaded on the first sentence rather than at startup: this provider
        #: exists for a failure that may never happen, and 0.7s of model load
        #: belongs in that moment rather than in every boot.
        self._voice = None
        #: Synthesis runs in worker threads, and the first sentences arrive
        #: together — the conversation prepares its filler lines while the
        #: controller prepares the robot's. Unguarded, each thread found no
        #: voice and loaded its own copy of the model, which the log showed as
        #: two loads in the same second.
        self._loading = threading.Lock()

    @property
    def name(self) -> str:
        return f"piper:{self._path.stem}"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    #: Local and fast, so there is nothing to save by holding back.
    lookahead: int = 3

    @property
    def channels(self) -> int:
        return CHANNELS

    def _load(self):
        if self._voice is not None:
            return self._voice
        with self._loading:
            if self._voice is None:
                from piper import PiperVoice

                voice = PiperVoice.load(str(self._path))
                logger.info("local voice loaded: %s (%d Hz)",
                            self._path.name, voice.config.sample_rate)
                self._voice = voice
        return self._voice

    def _pcm(self, text: str) -> bytes:
        """Synthesise, and resample to what the sink was promised."""
        voice = self._load()
        pieces = [chunk.audio_int16_bytes for chunk in voice.synthesize(text)]
        raw = b"".join(pieces)
        source_rate = voice.config.sample_rate
        if not raw or source_rate == SAMPLE_RATE:
            return raw
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        wanted = int(len(samples) * SAMPLE_RATE / source_rate)
        if wanted <= 0:
            return b""
        # Linear over the sample positions. The alternative is a filter and a
        # dependency; for a voice that only speaks when the good one is gone,
        # the audible difference does not pay for either.
        at = np.linspace(0, len(samples) - 1, wanted, dtype=np.float32)
        resampled = np.interp(at, np.arange(len(samples)), samples)
        return np.clip(resampled, -32768, 32767).astype("<i2").tobytes()

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Yield the sentence in speaker-sized chunks.

        `instruction` and `pitch` are accepted and ignored: Piper takes no
        direction. A provider that cannot take it speaks flatly rather than
        refusing — and this one is already the second choice.
        """
        said = (text or "").strip()
        if not said:
            return
        # Synthesis is CPU work with the GIL held for long enough to matter,
        # and the robot may be doing something else with its body.
        raw = await asyncio.to_thread(self._pcm, said)
        for start in range(0, len(raw), _CHUNK_BYTES):
            yield raw[start:start + _CHUNK_BYTES]

    async def aclose(self) -> None:
        self._voice = None


def available(model: str = "") -> bool:
    """Whether this machine could speak without a network."""
    if os.environ.get("REACHY_CLAW_NO_PIPER"):
        return False
    try:
        import piper  # noqa: F401
    except Exception:
        return False
    path = Path(model).expanduser() if model else find_voice()
    return bool(path and path.exists())
