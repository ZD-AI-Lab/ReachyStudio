"""Ears that need no network: sherpa-onnx, on the CPU, in two passes.

The cloud recogniser is the better transcriber and stays the default. This one
exists for the same reason the Piper voice does — on Linux a lost network left
the robot both deaf and mute, and faster-whisper was never a declared
dependency here, so the configured fallback was dead on this machine.

**Two models, because one cannot do both jobs.** The conversation loop asks
two different things of a recogniser:

* *Words while the person is still talking.* `audio/listen.py: _WordsJudge`
  ends a turn when the text stops growing, and `agent/barge_in.py` stops the
  robot on the first recognised word. Both need a streaming model, and both
  are insensitive to which characters it got wrong.
* *The sentence that reaches the model.* That one is judged on accuracy.

So a streaming model runs live and an offline model reads the finished
utterance. Measured here on 2026-09-19, over the same 25 played-back
recordings: the streaming model alone was 38.1% character error on long
sentences, refined by SenseVoice 13.6%, the cloud 4.5%. Refinement is cheap —
47-96 ms for a 3-6 second sentence, RTF 0.014 — but it sits on the critical
path between "they stopped talking" and "the robot answers", so it runs under
a deadline and the streamed text is what happens when the deadline passes.

Both models are int8 ONNX, together under 700MB, and need neither torch nor a
GPU: this provider has to keep working on the day the GPU service is what
died. They are not in git — 336MB and 372MB of weights are not source — so
they live beside the songs and the Piper voices under `~/asr-models`.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from pathlib import Path

import numpy as np

from .base import Transcript

logger = logging.getLogger("reachy_claw.audio.asr.sherpa")

#: What the robot's microphone delivers and what both models were trained on.
SAMPLE_RATE = 16000

#: Where models are looked for when the setting is empty.
DEFAULT_DIRECTORY = Path.home() / "asr-models"

#: Silence appended before the streaming model is told the audio ended. It
#: needs a little lookahead to emit its last characters: measured on the
#: model's own sample, without it the final text stopped at 「是星」 and with
#: 0.3s it reached 「是星期」. 0.6s added nothing.
TAIL_PAD_S = 0.3

#: And silence prepended before the offline model reads an utterance, for the
#: mirror image of the same reason. Measured on six recordings of a person:
#: without it the second pass dropped the first character of three of them —
#: 「算了」 read as 「了」, 「这个」 as 「个」, 「昨天」 as 「天」 — while the
#: streaming model, which gets the audio from the beginning, had them right.
#: 0.2s and 0.3s both fixed all six; 0.1s fixed two of three and 0.5s broke a
#: different one, so the useful band is narrow and this sits in the middle of
#: it. Costs 2-4ms.
HEAD_PAD_S = 0.25

#: On top of the configured refinement deadline, this share of the recording's
#: own length. The measured RTF is 0.014, so a twenty-second recording needs
#: about 280 ms of it — a flat deadline would expire on exactly the long
#: sentences whose accuracy the second pass exists to rescue.
REFINE_RTF_BUDGET = 0.05

#: Longer than this and the offline model is not asked. Measured on a 50s
#: recording of a room with people in it, sliced: at 15s and 20s the refined
#: text matched the streamed one and read better, at 25s it was 36 characters
#: against 40, at 40s 32 against 47 and at 50s 29 against 51. It drops the end
#: of a long recording rather than saying it could not. A turn is capped at
#: `vad_max_speech_s`, 20s, so this is outside normal use — but that cap is a
#: setting somebody can raise, and raising it should not quietly start losing
#: the end of every long sentence.
REFINE_MAX_S = 25.0

#: And inside the range, a refined answer this much shorter than the streamed
#: one is not a better transcript of the same speech. Streamed text stutters
#: (「哎为为什么」 for 「诶为什么」), so a few percent shorter is normal and
#: expected; a third shorter is content going missing.
REFINE_MIN_RATIO = 0.7

#: A stream that stops answering entirely. Only reached if a decode wedges;
#: the loop must not wait on it forever with somebody sitting there.
STREAM_TIMEOUT_S = 20.0


class SherpaASRError(RuntimeError):
    """Raised with what is missing, so it can be fixed."""


def speech_burst(audio: np.ndarray) -> float:
    """How far the loudest part of this rises over its own quiet part.

    A person answering 「对」 is a burst; a room humming is flat. Measured
    through the robot's microphone: ten one-word answers from a person came
    in at 28.7 to 70.2, and 269 three-quarter-second windows of this office's
    own noise — the ones the offline model reads as 「嗯」 — at a median of
    1.6, a p90 of 2.0 and a maximum of 3.7. An order of magnitude apart, so
    the exact line between them is not delicate.

    A door or a chair is a burst too, and this does not claim to tell those
    from a word. It only has to hold where the offline model is answering
    about audio the streaming model heard nothing in.
    """
    frame = int(SAMPLE_RATE * 0.03)
    if audio.size < frame * 4:
        return 0.0
    frames = audio[: audio.size // frame * frame].reshape(-1, frame)
    level = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    floor = float(np.percentile(level, 20))
    if floor <= 0:
        return 0.0
    return float(np.percentile(level, 95)) / floor


#: Below this, audio the streaming model heard nothing in is the room rather
#: than somebody being brief. See `speech_burst` for where the number is from.
BURST_RATIO = 8.0


def choose_text(streamed: str, refined: str, *, burst: float = 0.0) -> str:
    """Which of the two passes to answer with.

    The refined one, normally — that is the whole point of having it. Two
    exceptions, both measured on this robot rather than reasoned about:

    * **The streaming model heard nothing at all**, and the audio does not
      look like anybody spoke. On 202 seconds of the office's own noise the
      streaming model found nothing and refinement produced 「嗯」 or 「啊」 in
      five turns of eleven; a word nobody said sends the robot answering the
      air conditioning. But on a real person's one-word answers — 「对」,
      「行」 — the streaming model also finds nothing and refinement is right,
      2 of 10 measured. Length does not separate those cases and neither
      does character count: both are one character, and short noise windows
      invent *more* often (231 of 269 at 0.75s). `speech_burst` does.
    * **It came back much shorter.** Past about 25 seconds the offline model
      drops the end of a recording instead of saying it could not: 29
      characters where the stream had 51. Streamed text stutters (「哎为为什么」
      for 「诶为什么」), so a few percent shorter is normal; a third is not.
    """
    if not refined:
        return streamed
    if not streamed:
        if burst >= BURST_RATIO:
            logger.info("the streaming model missed %d characters; the audio is a burst "
                        "(%.0fx over its own floor), so it is somebody being "
                        "brief", len(refined), burst)
            return refined
        logger.info("the second pass found %d characters where the streaming model heard "
                    "nothing, and the audio is flat (%.1fx); treating it as "
                    "room noise", len(refined), burst)
        return ""
    if len(refined) < len(streamed) * REFINE_MIN_RATIO:
        logger.info("the second pass returned %d characters against the "
                    "streamed %d; keeping the streamed text",
                    len(refined), len(streamed))
        return streamed
    return refined


def _pick(directory: Path, stem: str) -> str:
    """The quantised file if the release shipped one, whatever it named it.

    Archives disagree: `encoder.int8.onnx` in one, and
    `encoder-epoch-99-avg-1.int8.onnx` in another.
    """
    found = sorted(directory.glob(f"{stem}*.onnx"))
    if not found:
        raise SherpaASRError(f"{directory} 里没有 {stem}*.onnx，不像是识别模型目录")
    quantised = [f for f in found if ".int8." in f.name]
    return str((quantised or found)[0])


def _is_streaming(directory: Path) -> bool:
    """A model that can be fed while somebody is still talking."""
    return bool(list(directory.glob("encoder*.onnx")))


def _is_offline(directory: Path) -> bool:
    """A model that reads a whole utterance at once — SenseVoice and friends."""
    return bool(list(directory.glob("model*.onnx")))


def find_models(
    directory: Path | str = DEFAULT_DIRECTORY,
) -> tuple[Path | None, Path | None]:
    """(streaming, offline) under `directory`, by what the folders contain.

    By shape rather than by name, so a model downloaded again under its full
    release name still works; the tested pair is preferred by name when
    several qualify, because that is the pair the numbers above describe.
    """
    root = Path(directory).expanduser()
    if not root.exists():
        return None, None
    folders = sorted(p for p in root.iterdir() if p.is_dir())

    def best(candidates: list[Path], prefer: str) -> Path | None:
        if not candidates:
            return None
        named = [p for p in candidates if prefer in p.name.lower()]
        return (named or candidates)[0]

    return (
        best([p for p in folders if _is_streaming(p)], "paraformer"),
        best([p for p in folders if _is_offline(p)], "sense"),
    )


def _build_streaming(directory: Path, threads: int):
    import sherpa_onnx

    tokens = str(directory / "tokens.txt")
    if list(directory.glob("joiner*.onnx")):
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=_pick(directory, "encoder"),
            decoder=_pick(directory, "decoder"),
            joiner=_pick(directory, "joiner"),
            num_threads=threads,
            provider="cpu",
            # The Bridge decides when a turn ended — on the level, on the
            # words, and on the person interrupting. A second opinion from
            # the model would cut sentences the loop meant to keep.
            enable_endpoint_detection=False,
        )
    return sherpa_onnx.OnlineRecognizer.from_paraformer(
        tokens=tokens,
        encoder=_pick(directory, "encoder"),
        decoder=_pick(directory, "decoder"),
        num_threads=threads,
        provider="cpu",
    )


def _build_offline(directory: Path, threads: int, language: str | None):
    import sherpa_onnx

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=_pick(directory, "model"),
        tokens=str(directory / "tokens.txt"),
        num_threads=threads,
        # Numbers and dates written as people write them, matching what the
        # cloud recogniser already returns to the model.
        use_itn=True,
        language=language or "auto",
    )


class SherpaASR:
    """Local recognition: a streaming model live, an offline model to refine."""

    def __init__(
        self,
        model: str = "",
        refine_model: str = "",
        *,
        refine_ms: int = 300,
        language: str | None = "zh",
        threads: int = 2,
        punct_model: str = "",
    ) -> None:
        found_streaming, found_offline = find_models()
        streaming = Path(model).expanduser() if model else found_streaming
        # `off` turns the second pass off on purpose — worth being able to say
        # without deleting the model, because it is the one setting that
        # trades accuracy against the pause before the robot answers.
        wanted = (refine_model or "").strip()
        if wanted.lower() in ("off", "none", "关", "-"):
            offline = None
        else:
            offline = Path(wanted).expanduser() if wanted else found_offline
        if streaming is None or not streaming.exists():
            raise SherpaASRError(
                f"本地识别没有找到流式模型。把 sherpa-onnx 的模型目录放到 "
                f"{DEFAULT_DIRECTORY} 下，或在配置里写明路径（audio.sherpa_model）。"
            )
        if offline is not None and not offline.exists():
            raise SherpaASRError(
                f"本地识别的精修模型路径不存在：{offline}（audio.sherpa_refine_model）"
            )
        self._path = streaming
        self._refine_path = offline
        # Neither recogniser writes punctuation, so what reaches the model is
        # one long run of characters: 「你能不能帮我讲一个二三百字以上的故事」.
        # A model reads that well enough most of the time and not always, and
        # the console's transcript is hard for a person to read at all. The
        # marks cost 1-4ms a sentence, measured, against a model that takes
        # over a second — so this is close to free. Absent, it is skipped:
        # punctuation is an improvement, not a requirement for hearing.
        wanted_punct = (punct_model or "").strip()
        if wanted_punct.lower() in ("off", "none", "关", "-"):
            self._punct_path = None
        else:
            found = (Path(wanted_punct).expanduser() if wanted_punct
                     else DEFAULT_DIRECTORY / "punct-ct-transformer")
            model_file = found / "model.onnx" if found.is_dir() else found
            self._punct_path = model_file if model_file.exists() else None
            if wanted_punct and self._punct_path is None:
                raise SherpaASRError(
                    f"标点模型路径不存在：{found}（audio.sherpa_punct_model）")
        self._punct = None
        self._refine_s = max(0.0, refine_ms / 1000)
        self._language = language
        self._threads = threads
        #: Loaded on first use and then kept: ~1s each, and both are wanted
        #: before the first thing anybody says — see `warmup`.
        self._streaming = None
        self._offline = None
        self._warm = False
        #: sherpa's recognisers decode independent streams from independent
        #: threads happily; building one twice at once is what needs guarding,
        #: and barge-in can open a stream while a turn is still finishing.
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        if self._refine_path is None:
            return f"sherpa:{self._path.name}"
        return f"sherpa:{self._path.name}+{self._refine_path.name}"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def refines(self) -> bool:
        return self._refine_path is not None

    def punctuate(self, text: str) -> str:
        """Marks on a finished transcript. Never on a partial one.

        The streaming text is read by the endpointer to decide whether words
        are still arriving, and it is read many times a second; this belongs
        once, at the end, on what the model will actually be given.
        """
        if not text or self._punct_path is None:
            return text
        try:
            if self._punct is None:
                import sherpa_onnx

                with self._lock:
                    if self._punct is None:
                        began = time.perf_counter()
                        self._punct = sherpa_onnx.OfflinePunctuation(
                            sherpa_onnx.OfflinePunctuationConfig(
                                model=sherpa_onnx.OfflinePunctuationModelConfig(
                                    ct_transformer=str(self._punct_path),
                                    num_threads=self._threads)))
                        logger.info("punctuation model loaded in %.1fs",
                                    time.perf_counter() - began)
            return self._punct.add_punctuation(text) or text
        except Exception as exc:
            # Never worth failing a transcript over. A sentence without marks
            # is understood; a turn that raises is not.
            logger.warning("could not punctuate: %s", type(exc).__name__)
            return text

    #: Feed this one the whole reply while the robot talks, not a fragment
    #: starting at the moment the room got loud. Fed fragments it stopped the
    #: robot in two rounds out of three with nobody in the room; fed
    #: continuously it produced one character in 69 seconds of the same audio.
    #: Free to do here — RTF 0.03 on a CPU nobody else is using — and not free
    #: for a service billed by the second, which is why it is a property of
    #: the provider rather than of barge-in. See agent/barge_in.py.
    continuous_barge_in = True

    def streaming(self):
        with self._lock:
            if self._streaming is None:
                started = time.perf_counter()
                self._streaming = _build_streaming(self._path, self._threads)
                logger.info("local streaming model %s loaded in %.1fs",
                            self._path.name, time.perf_counter() - started)
            return self._streaming

    def offline(self):
        if self._refine_path is None:
            return None
        with self._lock:
            if self._offline is None:
                started = time.perf_counter()
                self._offline = _build_offline(
                    self._refine_path, self._threads, self._language
                )
                logger.info("local refinement model %s loaded in %.1fs",
                            self._refine_path.name, time.perf_counter() - started)
            return self._offline

    def refine(self, audio: np.ndarray) -> str:
        """One offline pass over a finished utterance. Blocking; call off-loop."""
        recogniser = self.offline()
        if recogniser is None or audio.size == 0:
            return ""
        stream = recogniser.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.concatenate([
            np.zeros(int(SAMPLE_RATE * HEAD_PAD_S), dtype=np.float32),
            audio.astype(np.float32),
        ]))
        recogniser.decode_stream(stream)
        return (stream.result.text or "").strip()

    def _whole_streaming(self, audio: np.ndarray) -> str:
        """The streaming model over a complete recording — the no-refiner case."""
        recogniser = self.streaming()
        stream = recogniser.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        stream.accept_waveform(
            SAMPLE_RATE, np.zeros(int(SAMPLE_RATE * TAIL_PAD_S), dtype=np.float32)
        )
        stream.input_finished()
        while recogniser.is_ready(stream):
            recogniser.decode_stream(stream)
        return (recogniser.get_result(stream) or "").strip()

    async def warmup(self) -> None:
        """Load both models before the first turn, on a thread that cannot
        delay exit. Otherwise the load lands on the first thing somebody says.
        """
        if self._warm:
            return
        loop = asyncio.get_running_loop()
        finished = asyncio.Event()
        started = time.perf_counter()

        def _work() -> None:
            try:
                quiet = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
                self._whole_streaming(quiet)
                if self._refine_path is not None:
                    self.refine(quiet)
            except Exception as exc:
                logger.warning("local recogniser warm-up failed: %s", exc)
            finally:
                try:
                    loop.call_soon_threadsafe(finished.set)
                except RuntimeError:
                    pass        # the server shut down while models were loading

        threading.Thread(target=_work, daemon=True, name="sherpa-asr-warmup").start()
        await finished.wait()
        self._warm = True
        logger.info("local recogniser warm (%s) in %.1fs",
                    self.name, time.perf_counter() - started)

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        """A whole recording at once — how the fallback path and the test
        button use a recogniser, and how the loop recovers when a stream
        breaks."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"sherpa expects {SAMPLE_RATE}Hz, got {sample_rate}Hz; "
                f"resample before calling"
            )
        started = time.perf_counter()
        samples = np.asarray(audio, dtype=np.float32)
        refines = (
            self._refine_path is not None
            and samples.size / SAMPLE_RATE <= REFINE_MAX_S
        )
        # Both passes, so this path answers by the same rule the streamed one
        # does. It costs a second decode of a recording that is already over —
        # RTF 0.03 against 0.014 — and buys a rule that does not depend on
        # which way the audio happened to arrive.
        text = await asyncio.to_thread(self._whole_streaming, samples)
        if refines:
            text = choose_text(
                text, await asyncio.to_thread(self.refine, samples),
                burst=speech_burst(samples),
            )
        text = self.punctuate(text)
        return Transcript(
            text=text,
            language=self._language,
            duration_s=samples.size / SAMPLE_RATE,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def open_stream(self) -> "SherpaStream":
        return SherpaStream(self)

    async def aclose(self) -> None:
        self._streaming = None
        self._offline = None


class SherpaStream:
    """One utterance, decoded as it is heard.

    Decoding is CPU work holding the GIL, and it happens while the robot is
    also moving, playing audio and talking to a model — so a worker thread
    owns the sherpa stream and `feed` only queues. Nothing here ever waits on
    the event loop, which is the one thing `feed` promises.
    """

    def __init__(self, asr: SherpaASR) -> None:
        self._asr = asr
        self._queue: queue.Queue = queue.Queue()
        self._loop = asyncio.get_running_loop()
        self._done = asyncio.Event()
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._heard: list[np.ndarray] = []
        self._text = ""
        #: perf_counter of the last time the text changed, or None.
        self.changed_at: float | None = None
        self.fed_s = 0.0
        #: Seconds of audio the worker has actually decoded. Behind `fed_s`,
        #: by as much as the machine is busy — and barge-in has to know the
        #: difference, because text appearing now may have been decoded from
        #: audio that arrived before the room got loud. See agent/barge_in.py.
        self.decoded_s = 0.0
        self.refined = False
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="sherpa-asr-stream"
        )
        self._thread.start()

    @property
    def text(self) -> str:
        """What has been recognised so far. Read from the loop while the
        worker writes it: one attribute assignment, so a reader sees either
        the old string or the new one."""
        return self._text

    def feed(self, audio: np.ndarray) -> None:
        samples = np.asarray(audio, dtype=np.float32)
        self.fed_s += samples.size / SAMPLE_RATE
        # Copied because the recorder reuses its buffers, and this one is read
        # on another thread some milliseconds later.
        self._queue.put(samples.copy())

    def _say(self, text: str) -> None:
        text = (text or "").strip()
        if text != self._text:
            self._text = text
            self.changed_at = time.perf_counter()

    def _run(self) -> None:
        try:
            recogniser = self._asr.streaming()
            stream = recogniser.create_stream()
            while True:
                piece = self._queue.get()
                if piece is None or self._stop.is_set():
                    break
                self._heard.append(piece)
                stream.accept_waveform(SAMPLE_RATE, piece)
                while recogniser.is_ready(stream):
                    recogniser.decode_stream(stream)
                self._say(recogniser.get_result(stream))
                self.decoded_s += piece.size / SAMPLE_RATE
            if not self._stop.is_set():
                stream.accept_waveform(
                    SAMPLE_RATE,
                    np.zeros(int(SAMPLE_RATE * TAIL_PAD_S), dtype=np.float32),
                )
                stream.input_finished()
                while recogniser.is_ready(stream):
                    recogniser.decode_stream(stream)
                self._say(recogniser.get_result(stream))
        except Exception as exc:                     # noqa: BLE001 — reported by finish()
            self._error = exc
        finally:
            try:
                self._loop.call_soon_threadsafe(self._done.set)
            except RuntimeError:
                pass            # the loop closed under us; nobody is waiting

    async def finish(self) -> Transcript:
        started = time.perf_counter()
        self._queue.put(None)
        try:
            await asyncio.wait_for(self._done.wait(), STREAM_TIMEOUT_S)
        except asyncio.TimeoutError:
            self._stop.set()
            raise SherpaASRError("本地识别没有在时限内收尾") from None
        if self._error is not None:
            raise SherpaASRError(f"本地识别失败：{self._error}") from self._error

        streamed = self._text
        refined = await self._refined()
        heard = np.concatenate(self._heard) if self._heard else np.zeros(0, np.float32)
        text = self._asr.punctuate(
            choose_text(streamed, refined, burst=speech_burst(heard)))
        #: Whether the answer is the second pass's, for probes and tests.
        self.refined = bool(refined) and text == refined
        return Transcript(
            text=text,
            language=self._asr._language,
            duration_s=self.fed_s,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def _refined(self) -> str:
        """The second pass, or "" if there is none, it fails, or it is late.

        Late is a real outcome and not an error: the streamed text is a worse
        transcript, and a worse transcript now beats a better one after the
        pause has already become awkward. What comes back is then weighed
        against the streamed text by `choose_text`.
        """
        if not self._asr.refines or not self._heard:
            return ""
        audio = np.concatenate(self._heard)
        if audio.size / SAMPLE_RATE > REFINE_MAX_S:
            logger.info("recording is %.0fs; past %.0fs the second pass drops "
                        "the end of it, so answering with the streamed text",
                        audio.size / SAMPLE_RATE, REFINE_MAX_S)
            return ""
        deadline = self._asr._refine_s + audio.size / SAMPLE_RATE * REFINE_RTF_BUDGET
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(self._asr.refine, audio), deadline
            )
        except asyncio.TimeoutError:
            logger.info("refinement passed its %.0fms deadline; "
                        "answering with the streamed text", deadline * 1000)
            return ""
        except Exception as exc:                     # noqa: BLE001
            logger.warning("refinement failed (%s); "
                           "answering with the streamed text", exc)
            return ""
        return text

    async def abort(self) -> None:
        self._stop.set()
        self._queue.put(None)
        try:
            await asyncio.wait_for(self._done.wait(), 2.0)
        except asyncio.TimeoutError:
            logger.debug("local recogniser did not stop promptly; leaving it")


def available(model: str = "") -> bool:
    """Whether this machine could hear without a network."""
    try:
        import sherpa_onnx  # noqa: F401
    except Exception:
        return False
    if model:
        return Path(model).expanduser().exists()
    return find_models()[0] is not None
