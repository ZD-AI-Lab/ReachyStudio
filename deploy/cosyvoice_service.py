"""CosyVoice 3 as a service, beside the Bridge rather than inside it.

The Bridge is CPU-only by design — the local voice it already ships runs on
onnxruntime precisely so that a dead GPU service cannot make the robot mute.
This keeps that property: torch, CUDA and nine gigabytes of weights live in a
container, and the Bridge talks to it over HTTP like it talks to a cloud.

Two things this does that a bare script does not, both of them latency:

*The voice is registered once, at startup.* Handing the reference audio over
on every sentence costs about 700ms, measured — the model re-derives the
speaker embedding each time. Registered, a sentence only carries its text.

*Audio streams out as it is made.* CosyVoice yields chunks; the sink wants
chunks; anything that collects the whole utterance first adds its length to
the wait. Measured on this machine, streaming takes the first packet on a
long answer from 3958ms to 1825ms.

    uvicorn cosyvoice_service:app --host 0.0.0.0 --port 8020

Environment: COSYVOICE_MODEL, COSYVOICE_REFERENCE, COSYVOICE_REFERENCE_TEXT.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/tts/CosyVoice")
sys.path.insert(0, "/tts/CosyVoice/third_party/Matcha-TTS")

import numpy as np  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cosyvoice.service")

MODEL = os.environ.get("COSYVOICE_MODEL", "/tts/models/Fun-CosyVoice3-0.5B")
REFERENCE = os.environ.get("COSYVOICE_REFERENCE",
                           "/tts/CosyVoice/asset/zero_shot_prompt.wav")
REFERENCE_TEXT = os.environ.get("COSYVOICE_REFERENCE_TEXT",
                                "希望你以后能够做的比我还好呦。")

#: CosyVoice 3 refuses a prompt with no `<|endofprompt|>` in it — and refuses
#: it three layers down, as "Kernel size can't be greater than actual input
#: size" from the vocoder, having produced about three frames. An hour went
#: into reading that as a broken model.
SYSTEM = "You are a helpful assistant."
MARKER = "<|endofprompt|>"

#: The registered voice. One name, because this service exists to speak as one
#: robot; a second robot would run a second service.
VOICE = "robot"

#: How many speech tokens to gather before handing over the first audio.
#: The model was trained with 25. Smaller hops can start a little sooner but
#: make its continuation slower, which is audible as gaps on a long sentence.
TOKEN_HOP_LEN = int(os.environ.get("COSYVOICE_TOKEN_HOP", "25"))
FLOW_ENGINE = os.environ.get("COSYVOICE_FLOW_ENGINE", "/tts/engines/cosyvoice3-flow-fp32.plan")

app = FastAPI()
#: Set once at startup. Everything else waits on it.
_model: Any = None
_rate = 24000
#: (voice, instruction) -> the model input for it, with the reference audio
#: already turned into features. Deriving those costs 406ms, measured, and they
#: depend on the recording rather than on the sentence — so a robot with eight
#: feelings reuses the features registered once for that voice.
#:
#: Do not synthesise through the registered zero-shot prompt: it carries the
#: reference transcript into the generation context. The model can then speak
#: that transcript instead of the requested sentence, even with no emotion.
_told: dict[tuple[str, str], dict] = {}
#: id -> (path to the recording, what it says). The voice this service started
#: with is registered under VOICE; the console adds the rest.
_voices: dict[str, tuple[str, str]] = {}
_reference_seconds: dict[str, float] = {}
#: Synthesis holds the GIL for long stretches and the model is not re-entrant;
#: one sentence at a time, which is also all the robot ever asks for.
_speaking = asyncio.Lock()
_flow_backend = "torch"
_flow_error = ""
_workers: set[asyncio.Task] = set()


class _FlowContext:
    """Allocate activation memory for the actual shape, not the longest input."""

    def __init__(self, context, torch, device):
        self.context, self.torch, self.device = context, torch, device
        self.shapes = {}
        self.workspace = None
        self.dirty = True

    def set_input_shape(self, name, shape):
        if self.shapes.get(name) != shape:
            result = self.context.set_input_shape(name, shape)
            if result is False:
                raise RuntimeError(f"flow engine rejected shape {name}={shape}")
            self.shapes[name] = shape
            self.dirty = True

    def set_tensor_address(self, name, address):
        return self.context.set_tensor_address(name, address)

    def execute_async_v3(self, stream_handle):
        if self.dirty:
            size = self.context.update_device_memory_size_for_shapes()
            if size < 0:
                raise RuntimeError("invalid flow workspace size")
            if self.workspace is None or self.workspace.numel() < size:
                self.workspace = self.torch.empty(max(256, size), dtype=self.torch.uint8,
                                                  device=self.device)
            self.context.device_memory = self.workspace.data_ptr()
            self.dirty = False
        return self.context.execute_async_v3(stream_handle)


class _FlowEngine:
    """The upstream adapter contract; synthesis ownership is held by _speaking."""

    def __init__(self, runtime, engine, torch, trt, device):
        self.runtime, self.trt_engine = runtime, engine
        context = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        if context is None:
            raise RuntimeError("could not create flow execution context")
        self.context = _FlowContext(context, torch, device)
        self.stream = torch.cuda.stream(torch.cuda.Stream(device))

    def acquire_estimator(self):
        return [self.context, self.stream], self.trt_engine

    def release_estimator(self, context, stream):
        pass  # The service keeps exclusive ownership until synthesis finishes.


def _install_flow_engine():
    """Replace only the flow estimator, after validating the prebuilt engine.

    Keep the original until startup synthesis succeeds so installation/warmup
    failures can restore the working PyTorch path. Never build in this process.
    """
    import torch
    import tensorrt as trt

    path = Path(FLOW_ENGINE)
    metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
    if metadata["tensorrt"] != trt.__version__:
        raise RuntimeError("flow engine TensorRT version mismatch; rebuild it")
    if metadata["capability"] != list(torch.cuda.get_device_capability()):
        raise RuntimeError("flow engine GPU capability mismatch; rebuild it")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["engine_sha256"]:
        raise RuntimeError("flow engine checksum mismatch")
    onnx = Path(MODEL) / "flow.decoder.estimator.fp32.onnx"
    with onnx.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["onnx_sha256"]:
            raise RuntimeError("flow engine does not match the installed model")
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(payload)
    if engine is None:
        raise RuntimeError("could not deserialize flow engine")
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if names != ["x", "mask", "mu", "t", "spks", "cond", "estimator_out"]:
        raise RuntimeError("flow engine tensor order does not match the upstream adapter")
    replacement = _FlowEngine(runtime, engine, torch, trt, _model.model.device)
    decoder = _model.model.flow.decoder
    original = decoder.estimator
    del decoder.estimator
    decoder.estimator = replacement
    try:
        # Validate the installed ONNX against the loaded weights before use.
        # The export represents the non-streaming estimator call.
        with torch.inference_mode():
            for frames in (256, 1024):
                device = _model.model.device
                x = torch.randn(2, 80, frames, device=device)
                mask = torch.ones(2, 1, frames, device=device)
                mu, cond = torch.randn_like(x), torch.randn_like(x)
                t = torch.full((2,), 0.5, device=device)
                spks = torch.randn(2, 80, device=device)
                expected = original(x.clone(), mask, mu, t, spks, cond, streaming=False)
                actual = decoder.forward_estimator(x.clone(), mask, mu, t, spks, cond)
                error = (actual - expected).square().mean().sqrt()
                relative = (error / expected.square().mean().sqrt().clamp_min(1e-6)).item()
                if not torch.isfinite(actual).all() or relative > 0.01:
                    raise RuntimeError(f"flow numerical validation failed: relative RMSE={relative:.6f}")
                logger.info("flow validation: %d frames, relative RMSE %.6f", frames, relative)
    except Exception:
        del decoder.estimator
        decoder.estimator = original
        raise
    return original


class Ask(BaseModel):
    text: str
    #: Plain language, as the robot's emotion table writes it: "用开心的语气说".
    #: Empty means say it plainly.
    instruction: str = ""
    #: Which registered voice to speak as. Empty means the one this service
    #: started with.
    voice: str = ""
    #: 1.0 is the pace of the reference recording. The model takes this
    #: directly, so the console's rate control reaches the voice rather than
    #: being accepted and dropped.
    speed: float = 1.0


class Register(BaseModel):
    """A voice to clone: a recording, and what it says.

    Both are required and the second is the one people forget. Zero-shot
    cloning lines the audio up against its transcript; given the wrong words,
    or none, the model copies a timbre and mumbles the rhythm.
    """

    id: str
    #: Readable by this process — the container sees the host's `~/tts` as
    #: `/tts`, which is where the console writes the recordings.
    path: str
    said: str
    #: Optional shorter acoustic context. Speaker identity is still extracted
    #: from the entire recording. Zero keeps the original context.
    reference_seconds: float = Field(default=0.0, ge=0.0, le=15.0)


@app.on_event("startup")
async def _load() -> None:
    global _model, _rate, _flow_backend, _flow_error

    from cosyvoice.cli.cosyvoice import CosyVoice3

    began = time.perf_counter()
    _model = CosyVoice3(model_dir=MODEL, load_trt=False, load_vllm=False, fp16=False)
    _rate = _model.sample_rate
    _model.model.token_hop_len = TOKEN_HOP_LEN
    _model.model.token_max_hop_len = 4 * TOKEN_HOP_LEN
    _register(VOICE, REFERENCE, REFERENCE_TEXT)
    original = None
    _flow_backend, _flow_error = "torch", ""
    if FLOW_ENGINE and Path(FLOW_ENGINE).is_file():
        try:
            original = _install_flow_engine()
            _flow_backend = "tensorrt-fp32"
        except Exception as exc:
            _flow_error = type(exc).__name__ + ": " + str(exc)
            logger.warning("flow acceleration unavailable; keeping PyTorch: %s", type(exc).__name__)
    registered = True
    # Kept in memory: save_spkinfo() writes into the weights directory, and a
    # service that edits its own model is one you cannot reinstall cleanly.
    logger.info("model loaded in %.1fs, voice registered: %s",
                time.perf_counter() - began, registered)
    # The first synthesis of a process pays for warm kernels. Nobody waiting in
    # front of the robot should be the one to pay it.
    try:
        await asyncio.to_thread(lambda: list(_chunks(
            "先说一句话，把这条路走热。", "", VOICE, 1.0)))
    except Exception as exc:
        if original is None:
            raise
        # A failed flow call can leave the token-generating thread finishing
        # its short startup line. Let it finish before reusing its CUDA stream.
        deadline = time.monotonic() + 30
        while not all(_model.model.llm_end_dict.values()):
            if time.monotonic() >= deadline:
                raise RuntimeError("token generator did not finish after failed warmup") from exc
            await asyncio.sleep(0.05)
        decoder = _model.model.flow.decoder
        del decoder.estimator
        decoder.estimator = original
        _flow_backend, _flow_error = "torch", type(exc).__name__ + ": " + str(exc)
        logger.warning("accelerated warmup failed; restored PyTorch: %s", exc)
        await asyncio.to_thread(lambda: list(_chunks(
            "先说一句话，把这条路走热。", "", VOICE, 1.0)))
    logger.info("warm; flow backend: %s", _flow_backend)
    if original is not None and _flow_backend == "tensorrt-fp32":
        # Return the replaced module's cached CUDA allocations to other apps.
        original = None
        import torch
        torch.cuda.empty_cache()


@app.get("/healthz")
async def healthz() -> JSONResponse:
    """Whether it is up, and whether it is on the GPU.

    The second one is here because of an evening spent on the first. A
    container keeps its `--gpus` request and its device nodes across a host
    driver update, but the libraries injected into it go stale, and torch then
    quietly reports no CUDA and runs the model on the CPU. Nothing fails. A
    sentence goes from 1.0s to 9.2s and a whole answer times out into the
    fallback voice, which reads as "the local voice got much worse" rather
    than as a broken container. Restarting the container re-injects them.
    """
    import torch

    workspace = None
    if _flow_backend == "tensorrt-fp32" and _model is not None:
        workspace = _model.model.flow.decoder.estimator.context.workspace

    return JSONResponse({"ok": _model is not None, "sample_rate": _rate,
                         "voice": VOICE, "voices": sorted(_voices),
                         "reference_seconds": _reference_seconds,
                         "token_hop_len": TOKEN_HOP_LEN,
                         "flow_backend": _flow_backend,
                         "flow_error": _flow_error,
                         "flow_workspace_bytes": workspace.numel() if workspace is not None else 0,
                         "cuda": bool(torch.cuda.is_available()),
                         "speaking": _speaking.locked()})


@app.post("/voice")
async def register(ask: Register) -> JSONResponse:
    """Learn a voice from a recording, or relearn one that changed.

    Deriving the speaker takes a few hundred milliseconds and holds the GPU,
    so it waits its turn behind whatever is being said.
    """
    if not os.path.exists(ask.path):
        return JSONResponse(
            {"ok": False, "error": f"读不到参考录音：{ask.path}"}, 400)
    if not ask.said.strip():
        return JSONResponse(
            {"ok": False, "error": "要填这段录音说的是什么，克隆需要对照文本"}, 400)
    if 0 < ask.reference_seconds < 3:
        return JSONResponse({"ok": False, "error": "快速参考至少需要 3 秒"}, 400)
    async with _speaking:
        try:
            await asyncio.to_thread(_register, ask.id, ask.path, ask.said.strip(),
                                    ask.reference_seconds)
        except Exception as exc:
            logger.warning("could not register voice: %s", type(exc).__name__)
            return JSONResponse({"ok": False, "error": str(exc)[:300]}, 400)
    return JSONResponse({"ok": True, "voice": ask.id, "voices": sorted(_voices),
                         "reference_seconds": ask.reference_seconds})


def _register(voice: str, path: str, said: str, reference_seconds: float = 0.0) -> None:
    """Extract the full voice once, with an optional shorter flow reference."""
    began = time.perf_counter()
    _model.add_zero_shot_spk(f"{SYSTEM}{MARKER}{said}", path, voice)
    if reference_seconds:
        features = _model.frontend.spk2info[voice]
        _model.frontend.spk2info[voice] = _limit_reference(features, reference_seconds)
    _voices[voice] = (path, said)
    _reference_seconds[voice] = reference_seconds
    # Anything prepared for a voice that is being re-registered describes the
    # old recording. Dropping it is cheaper than explaining why the robot kept
    # the previous timbre for one feeling and not the others.
    for key in [k for k in _told if k[0] == voice]:
        del _told[key]
    logger.info("registered voice in %.0fms",
                (time.perf_counter() - began) * 1000)


def _limit_reference(features: dict, seconds: float) -> dict:
    """Keep the full speaker embedding, but shorten repeated flow context.

    The flow decoder reprocesses the acoustic reference on EVERY output chunk,
    even when its extraction was cached. Keep token/mel frames aligned using
    the model's actual rates; no waveform or transcript on disk is modified.
    """
    flow = _model.model.flow
    limit = min(int(seconds * flow.input_frame_rate),
                features["flow_prompt_speech_token"].shape[1],
                features["prompt_speech_feat"].shape[1] // flow.token_mel_ratio)
    limited = {**features}
    limited["flow_prompt_speech_token"] = features["flow_prompt_speech_token"][:, :limit]
    limited["flow_prompt_speech_token_len"] = features["flow_prompt_speech_token_len"] * 0 + limit
    frames = limit * flow.token_mel_ratio
    limited["prompt_speech_feat"] = features["prompt_speech_feat"][:, :frames]
    limited["prompt_speech_feat_len"] = features["prompt_speech_feat_len"] * 0 + frames
    return limited


def _prepared(voice: str, instruction: str) -> dict:
    """The model input for a feeling, with the reference audio done once."""
    key = (voice, instruction)
    if key not in _told:
        began = time.perf_counter()
        told = f"{SYSTEM} {instruction}{MARKER}"
        # Reuse the registered acoustic features, including for a new emotion.
        # The registered path ignores instruct_text and returns the reference
        # transcript as prompt_text, so replace BOTH prompt fields explicitly.
        # Merely passing `told` here is what previously leaked reference words.
        whole = _model.frontend.frontend_instruct2(
            "占位", told, "", _model.sample_rate, voice)
        (whole["prompt_text"], whole["prompt_text_len"]) = (
            _model.frontend._extract_text_token(told))
        _told[key] = {k: v for k, v in whole.items()
                      if k not in ("text", "text_len")}
        logger.info("prepared voice in %.0fms",
                    (time.perf_counter() - began) * 1000)
    return _told[key]


def _chunks(text: str, instruction: str, voice: str, speed: float):
    """Whatever CosyVoice yields, as 16-bit little-endian bytes.

    A rate other than 1.0 turns the streaming off. CosyVoice changes speed by
    stretching the mel spectrogram before the vocoder — which keeps the pitch,
    unlike resampling the waveform — and it can only do that when it has the
    whole utterance: `speed change only support non-stream inference mode`,
    asserted in its own token2wav. Streamed, the rate was accepted and
    silently ignored: 0.7 and 1.0 produced audio of exactly the same length,
    which is the "reports success and changes nothing" this project treats as
    worse than saying no. Measured on this machine, one sentence: streamed the
    first packet is about 1.1s, whole at 2.0-2.3s — so a rate costs roughly a
    second before the robot opens its mouth, and only for somebody who set one.
    """
    stream = abs(speed - 1.0) < 0.01
    # Both plain and emotional speech need an instruction prompt rather than
    # the reference transcript. The latter was being spoken aloud with newly
    # cloned voices, including when the requested text was just a few words.
    model_input = {**_prepared(voice, instruction)}
    (model_input["text"],
     model_input["text_len"]) = _model.frontend._extract_text_token(text)
    # The upstream streamer grows this *instance* field as an utterance goes
    # on. Without resetting it, later sentences start at the previous sentence's
    # largest hop (100), so they wait for four times as many tokens to speak.
    _model.model.token_hop_len = TOKEN_HOP_LEN
    try:
        pieces = _model.model.tts(**model_input, stream=stream, speed=speed)
        for piece in pieces:
            audio = piece["tts_speech"].squeeze(0).cpu().numpy()
            if not np.isfinite(audio).all():
                raise RuntimeError("synthesis produced non-finite audio")
            yield (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    finally:
        _model.model.token_hop_len = TOKEN_HOP_LEN


@app.post("/tts")
async def tts(ask: Ask) -> StreamingResponse:
    """Stream one sentence. Raw PCM, mono, at this model's own rate."""

    voice = (ask.voice or "").strip() or VOICE
    if voice not in _voices:
        if len(_voices) == 1:
            # A machine that has not cloned anything yet has exactly one voice
            # it could possibly mean, so a name this service has never heard —
            # the profile a fresh database ships with — is not ambiguous. The
            # alternative is a robot that refuses to speak until somebody
            # uploads a recording, which is worse than speaking in the only
            # voice it has.
            voice = VOICE
        else:
            # Once real voices exist, substituting one is how a robot ends up
            # sounding like somebody else and nothing says why.
            return JSONResponse({"ok": False, "error": (
                f"没有注册过音色 {voice!r}；先调 POST /voice 把参考录音登记进来。"
                f"已注册：{sorted(_voices)}")}, 409)

    async def audio():
        said = (ask.text or "").strip()
        if not said:
            return
        queue: asyncio.Queue = asyncio.Queue(maxsize=8)
        disconnected = asyncio.Event()
        loop = asyncio.get_running_loop()

        async def deliver(raw):
            if disconnected.is_set():
                return
            putting = asyncio.create_task(queue.put(raw))
            leaving = asyncio.create_task(disconnected.wait())
            try:
                await asyncio.wait({putting, leaving}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                putting.cancel()
                leaving.cancel()
                await asyncio.gather(putting, leaving, return_exceptions=True)

        async def synthesise():
            # The worker owns the model, not the HTTP consumer. A disconnect
            # stops delivery but must not release the model while its thread
            # is still running (or leave it blocked on a full delivery queue).
            async with _speaking:
                if disconnected.is_set():
                    return
                began = time.perf_counter()
                first = None

                def produce() -> None:
                    nonlocal first
                    try:
                        for raw in _chunks(said, ask.instruction, voice,
                                          max(0.5, min(2.0, ask.speed))):
                            if first is None:
                                first = (time.perf_counter() - began) * 1000
                            if not disconnected.is_set():
                                asyncio.run_coroutine_threadsafe(deliver(raw), loop).result()
                    except Exception as exc:
                        logger.warning("synthesis failed: %s", type(exc).__name__)
                    finally:
                        asyncio.run_coroutine_threadsafe(deliver(None), loop).result()

                await asyncio.to_thread(produce)
                logger.info("said %d chars: first packet %sms; disconnected=%s",
                            len(said), round(first) if first else "?", disconnected.is_set())

        worker = asyncio.create_task(synthesise())
        _workers.add(worker)
        worker.add_done_callback(_workers.discard)
        try:
            while True:
                raw = await queue.get()
                if raw is None:
                    break
                yield raw
            await worker
        finally:
            disconnected.set()

    return StreamingResponse(audio(), media_type="audio/L16",
                             headers={"X-Sample-Rate": str(_rate)})
