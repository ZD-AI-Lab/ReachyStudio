"""The Chinese wake word: sherpa-onnx open-vocabulary keyword spotting.

A small streaming speech model constrained to listen for a list of phrases,
written as sound units rather than trained one by one — so "你好小智" is a line
of pinyin, not a data-collection project. Chosen on 2026-09-14 after measuring
it against the older wenetspeech model on the user's own voice through the
robot's microphone; see models/kws-zh-en-3M/README.md for the numbers.

Two things about it shape this file more than the model does.

**An unknown token kills the process.** The native library aborts rather than
raising when a keyword contains a unit its vocabulary does not have: found with
the older model, which lacks the neutral-tone "ue" for 同学, and confirmed with
this one by bypassing the check below — exit code 255, no exception to catch.
In the console that would mean a typo in a setting takes down the robot's only
server. So every keyword is checked against tokens.txt here, in Python, before
the library ever sees it.

**It is judged as a stream.** The measurement that picked this model first
analysed short cut-out clips, each with a fresh stream, and reported four
misses that were not misses: the model had too little lead-in to recognise a
phrase that started at the very edge of a clip. Run continuously, as it runs
here, all fifteen were found. `reset()` exists for the protocol, and a caller
that resets between frames will make it worse, not safer.
"""

from __future__ import annotations

import logging
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import Detection

logger = logging.getLogger("reachy_claw.wake.sherpa")

SAMPLE_RATE = 16000
#: 100ms per call. The model decodes in its own chunks and buffers the rest,
#: so this sets how often a detection can be reported, not what it hears.
FRAME_SAMPLES = 1600

MODEL_DIR = Path(__file__).parent / "models" / "kws-zh-en-3M"

#: The three the user asked for, as the model's own units. Chinese is initial
#: plus toned final; English is ARPAbet from the model's lexicon (HELLO is
#: HH AH0 L OW1 there). 你好 is written with its dictionary tones: the
#: tone-sandhi spelling "n í h ǎo" was tried and changed nothing.
DEFAULT_KEYWORDS: tuple[str, ...] = (
    "n ǐ h ǎo x iǎo zh ì @你好小智",
    "x iǎo zh ì t óng x ué @小智同学",
    "HH AH0 L OW1 x iǎo zh ì @hello小智",
)

#: Default scores as measured. Lowering the threshold to 0.15 changed nothing
#: on the real recording; raising the boost bought 小智同学 on synthetic voices
#: at the price of waking on 小芝同学, which the real voice did not need.
DEFAULT_THRESHOLD = 0.25
DEFAULT_SCORE = 1.0


class KeywordError(ValueError):
    """A keyword the model cannot represent. Raised before the model loads."""


@dataclass(frozen=True, slots=True)
class Keyword:
    tokens: tuple[str, ...]
    label: str
    boost: float | None = None
    threshold: float | None = None

    def line(self) -> str:
        extra = ""
        if self.boost is not None:
            extra += f" :{self.boost}"
        if self.threshold is not None:
            extra += f" #{self.threshold}"
        return f"{' '.join(self.tokens)}{extra} @{self.label}"


def vocabulary(model_dir: Path = MODEL_DIR) -> set[str]:
    with open(model_dir / "tokens.txt", encoding="utf-8") as handle:
        return {line.split()[0] for line in handle if line.strip()}


def parse_keywords(lines: Sequence[str], vocab: set[str]) -> list[Keyword]:
    """Validate keyword lines the way the native library would, minus the abort.

    Format per line, as sherpa-onnx reads it:
        tokens... [:boost] [#threshold] @label
    """
    keywords: list[Keyword] = []
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        if "@" not in text:
            raise KeywordError(f"唤醒词缺少「@名字」：{text!r}")
        body, label = text.rsplit("@", 1)
        label = label.strip()
        if not label or " " in label:
            raise KeywordError(f"唤醒词的名字不能为空、不能有空格：{text!r}")
        tokens, boost, threshold = [], None, None
        for part in body.split():
            if part.startswith(":"):
                boost = _number(part[1:], text)
            elif part.startswith("#"):
                threshold = _number(part[1:], text)
            else:
                tokens.append(part)
        if not tokens:
            raise KeywordError(f"唤醒词没有发音：{text!r}")
        unknown = [token for token in tokens if token not in vocab]
        if unknown:
            raise KeywordError(
                f"唤醒词「{label}」里有模型不认识的发音单元 {unknown}。"
                f"中文写声母加带调韵母（x iǎo zh ì），英文写 ARPAbet 音素（HH AH0 L OW1），"
                f"可用的单元见 {MODEL_DIR.name}/tokens.txt"
            )
        keywords.append(Keyword(tuple(tokens), label, boost, threshold))
    if not keywords:
        raise KeywordError("没有配置任何唤醒词")
    return keywords


def _number(value: str, line: str) -> float:
    try:
        return float(value)
    except ValueError:
        raise KeywordError(f"唤醒词里的数值写错了：{line!r}") from None


class SherpaKeywordDetector:
    def __init__(
        self,
        keywords: Sequence[str] = DEFAULT_KEYWORDS,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        score: float = DEFAULT_SCORE,
        refractory_s: float = 2.0,
        model_dir: Path | str = MODEL_DIR,
        num_threads: int = 1,
    ) -> None:
        import sherpa_onnx

        model_dir = Path(model_dir)
        if not (model_dir / "tokens.txt").exists():
            raise FileNotFoundError(f"唤醒词模型不在 {model_dir}")
        # Before the library sees anything. See the module docstring.
        self.keywords = parse_keywords(keywords, vocabulary(model_dir))
        self._refractory_s = refractory_s
        self._last_fired = 0.0
        self.frames_seen = 0

        # The library takes a path, and it reads the file while constructing,
        # so the file does not have to outlive this call.
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8") as handle:
            handle.write("\n".join(k.line() for k in self.keywords) + "\n")
            handle.flush()
            self._spotter = sherpa_onnx.KeywordSpotter(
                tokens=str(model_dir / "tokens.txt"),
                encoder=str(model_dir / "encoder.int8.onnx"),
                decoder=str(model_dir / "decoder.onnx"),
                joiner=str(model_dir / "joiner.int8.onnx"),
                num_threads=num_threads,
                keywords_file=handle.name,
                provider="cpu",
                max_active_paths=4,
                keywords_score=score,
                keywords_threshold=threshold,
                num_trailing_blanks=1,
            )
        self._stream = self._spotter.create_stream()
        logger.info("configured %d wake words", len(self.keywords))

    @property
    def name(self) -> str:
        return "sherpa:" + "|".join(k.label for k in self.keywords)

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def frame_samples(self) -> int:
        return FRAME_SAMPLES

    def feed(self, frame: np.ndarray) -> Detection | None:
        """One frame of int16 mono at 16 kHz. Returns the phrase it heard, if any."""
        self.frames_seen += 1
        samples = np.asarray(frame, dtype=np.float32) / 32768.0
        self._stream.accept_waveform(SAMPLE_RATE, samples)
        heard: str | None = None
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            result = self._spotter.get_result(self._stream)
            if result:
                heard = result
                # Required after a hit: without it the same phrase is
                # reported again on the next decode.
                self._spotter.reset_stream(self._stream)
        if heard is None:
            return None

        now = time.monotonic()
        if now - self._last_fired < self._refractory_s:
            return None
        self._last_fired = now
        # The spotter reports a match, not a confidence; 1.0 keeps the field
        # meaningful for detectors that do report one.
        return Detection(phrase=heard, score=1.0, at=now)

    def reset(self) -> None:
        self._stream = self._spotter.create_stream()
        self._last_fired = 0.0
