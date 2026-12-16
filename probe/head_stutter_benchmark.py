"""Measure sentence playback gaps with real local engines and a silent backend."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import threading
import time
import wave

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clone_voice_benchmark import ollama_load
from reachy_claw.agent.streaming import sentences_of
from reachy_claw.audio.sink import AudioSink
from reachy_claw.audio.emotion import colour
from reachy_claw.audio.speech import SpeechService, Utterance
from reachy_claw.audio.tts.cosyvoice import CosyVoiceTTS
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.settings import resolve

SENTENCES = (
    "好呀，我给你讲个故事。", "小狐狸住在森林里。", "它很胆小。",
    "有一天，它遇到一只迷路的小鸟。", "怎么办呢？", "小狐狸鼓起勇气，带小鸟寻找回家的路。",
    "终于找到了！", "从那以后，它们成了好朋友。",
)


class Recorder(FakeBackend):
    def __init__(self, *, capture=False):
        super().__init__()
        self.timeline = []
        self.pcm = bytearray() if capture else None
        self.first_packet = asyncio.Event()

    async def push_audio(self, samples):
        # No device, SDK or playback call; only record delivery times.
        self.timeline.append((time.perf_counter(), len(samples) / self.audio_rate))
        if self.pcm is not None:
            self.pcm.extend((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        self.first_packet.set()

    def save(self, path):
        if self.pcm is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as output:
            # AudioSink supplies mono samples even when the fake device
            # advertises stereo; its channel count is not the PCM layout.
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(self.audio_rate)
            output.writeframes(self.pcm)


async def run(config, reserve, with_ollama, prompt, production_brain=False,
              *, voice="robot", history=(), wav_path=None):
    backend = Recorder(capture=wav_path is not None)
    await backend.connect()
    tts = CosyVoiceTTS(config.audio.cosyvoice_url, voice=voice)
    tts.startup_audio_s = reserve
    speech = SpeechService(AudioSink(backend, warmup_s=0), tts)
    await speech.prepare()
    load = None
    if with_ollama:
        ready = threading.Event()
        load = asyncio.create_task(asyncio.to_thread(ollama_load, config, ready))
        if not await asyncio.to_thread(ready.wait, 30):
            await load
            raise RuntimeError("Ollama did not start generating")

    async def sentences():
        for text in SENTENCES:
            yield text

    progress = Utterance()
    began = time.perf_counter()
    model_done = None
    brain = None
    reply = None

    async def pieces():
        nonlocal model_done
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            async with client.stream("POST", config.agent.ollama_base_url.rstrip("/")
                                     + "/chat/completions", json={
                "model": config.agent.ollama_model, "stream": True,
                "max_tokens": 256, "reasoning_effort": "none", "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            }) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: ") and line[6:] != "[DONE]":
                        delta = json.loads(line[6:]).get("choices", [{}])[0].get("delta", {})
                        if delta.get("content"):
                            yield delta["content"]
                model_done = time.perf_counter() - began

    try:
        source = sentences_of(pieces()) if prompt else sentences()
        voice_colour = colour(None)
        if production_brain:
            from reachy_claw.mcp.server import _one_brain

            # Use the configured local persona and token budget, without cloud
            # fallback, robot ownership or permission to execute tools.
            brain = _one_brain(config, "ollama")
            reply = await brain.respond_stream(prompt, list(history))
            if reply.tool:
                raise RuntimeError("probe cannot execute a requested tool")
            voice_colour = colour(reply.emotion)

            async def reply_pieces():
                nonlocal model_done
                if reply.stream is not None:
                    async for piece in reply.stream:
                        yield piece
                elif reply.text:
                    yield reply.text
                model_done = time.perf_counter() - began

            source = sentences_of(reply_pieces())
        result = await speech.say_sentences(source, instruction=voice_colour.instruction,
                                           pitch=voice_colour.pitch, progress=progress)
        if not backend.timeline or progress.error:
            raise RuntimeError(progress.error or "no speech audio was delivered")
        until, gaps = None, []
        for at, duration in backend.timeline:
            if until is not None and at > until + 0.05:
                gaps.append({"at_s": at - began, "duration_s": at - until})
            until = max(at, until or at) + duration
        row = {"reserve_s": reserve, "with_ollama": with_ollama,
               "actual_reply": bool(prompt), "model_done_s": model_done,
               "production_brain": production_brain,
               "voice": voice, "emotion": reply.emotion if reply else "neutral",
               "farewell": reply.farewell if reply else False,
               "first_s": backend.timeline[0][0] - began,
               "audio_s": result.stats.audio_seconds,
               "wall_s": result.stats.wall_seconds,
               "gap_s": sum(item["duration_s"] for item in gaps),
               "gaps": gaps, "requests": progress.sentences,
               "timeline": [{"at_s": at - began, "audio_s": duration}
                            for at, duration in backend.timeline]}
    finally:
        await speech.aclose()
        if wav_path:
            backend.save(wav_path)
        if brain:
            await brain.aclose()
        if load:
            await load
    return row


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="reachy-claw.db")
    parser.add_argument("--reserve", type=float, nargs="+", default=[0, 4])
    parser.add_argument("--with-ollama", action="store_true")
    parser.add_argument("--prompt", help="Speak the real streamed model reply instead of fixed text")
    parser.add_argument("--production-brain", action="store_true",
                        help="Use the configured local persona, token budget and emotion")
    parser.add_argument("--voice", default="robot", help="Registered service voice ID")
    parser.add_argument("--wav-dir", type=Path, help="Save silent backend output for listening")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.prompt and args.with_ollama:
        parser.error("use --prompt or --with-ollama, not both")
    if args.production_brain and not args.prompt:
        parser.error("--production-brain requires --prompt")
    if any(value < 0 for value in args.reserve):
        parser.error("reserve must be nonnegative")
    with SettingsStore(args.db) as store:
        config = resolve(store).config
    rows = []
    for index, reserve in enumerate(args.reserve):
        row = await run(config, reserve, args.with_ollama, args.prompt, args.production_brain,
                        voice=args.voice,
                        wav_path=args.wav_dir / f"reply-{index}.wav" if args.wav_dir else None)
        rows.append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(json.dumps({key: value for key, value in row.items()
                          if key not in ("timeline", "requests")}), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
