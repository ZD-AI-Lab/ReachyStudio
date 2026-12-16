"""Offline fixture checks with local services. No private DB, microphone or robot."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import re
from time import perf_counter

import cv2
import httpx
import numpy as np

from head_stutter_benchmark import run
from reachy_claw.agent.base import Turn
from reachy_claw.core.config import Config
from reachy_claw.mcp.server import build_asr, build_brain, build_tts, build_vision

PROMPTS = [
    "你叫什么名字？",
    "用一句话介绍至顶人工智能实验室。",
    "请记住，我喜欢的颜色是蓝色。",
    "我刚才说我喜欢什么颜色？",
    "请开心地点点头，和我打个招呼。",
    "给我讲一个五十字的小狐狸故事。",
]
MODELS = ("qwen3.8:27b", "qwen3.8:27b-q8")


async def test_audio(cfg, save):
    tts, asr = build_tts(cfg), build_asr(cfg)
    try:
        for prompt in PROMPTS:
            began = perf_counter()
            first, parts = None, []
            async for part in tts.stream(prompt):
                if first is None:
                    first = perf_counter()
                parts.append(part)
            wall = perf_counter() - began
            audio = np.frombuffer(b"".join(parts), dtype="<i2").astype(np.float32)/32768
            if not audio.size or not np.any(audio):
                raise ValueError("empty audio")
            row = await asr.transcribe(audio, 16000)
            norm = lambda x: re.sub(r"[^\w]", "", x)
            save("audio", prompt=prompt, seconds=round(row.duration_s, 3),
                 first_ms=round((first-began)*1000, 1), synth_ms=round(wall*1000, 1),
                 asr_ms=round(row.latency_ms, 1), transcript=row.text,
                 exact=norm(prompt) == norm(row.text))
    finally:
        await tts.aclose()
        await asr.aclose()


async def test_model(cfg, save):
    brain, vision = build_brain(cfg), build_vision(cfg)
    history = []
    try:
        for prompt in PROMPTS:
            started = perf_counter()
            reply = await brain.respond_stream(prompt, history)
            text = "".join([s async for s in reply.stream]) if reply.stream else reply.text
            if not text:
                raise ValueError("no spoken reply")
            save("chat", prompt=prompt, answer=text, emotion=reply.emotion,
                 actions=reply.actions, wall_ms=round((perf_counter()-started)*1000, 1))
            history.append(Turn(heard=prompt, said=text, emotion=reply.emotion))
        # A fixed, unambiguous test pattern. No camera or user media.
        scene = np.full((384, 512, 3), 255, np.uint8)
        cv2.circle(scene, (256, 192), 105, (0, 0, 255), -1)
        jpeg = cv2.imencode(".jpg", scene)[1].tobytes()
        answer = await vision.describe(jpeg, "白底上是什么颜色、什么形状？只说颜色和形状。")
        save("vision", answer=answer.text, wall_ms=round(answer.latency_ms, 1))
    finally:
        await vision.aclose()
        await brain.aclose()


async def main(args):
    cfg = Config()
    template = Path(__file__).resolve().parents[1] / "examples/local.json"
    for key, value in json.loads(template.read_text()).items():
        cfg.apply(key, value)
    if (cfg.agent.brain, cfg.model.provider, cfg.audio.tts_provider, cfg.audio.asr_provider,
        cfg.agent.fallback, cfg.audio.tts_fallback, cfg.audio.asr_fallback) != (
            "ollama", "ollama", "cosyvoice", "sherpa", "", "", ""):
        raise ValueError("requires local profile without fallback")
    base = f"http://127.0.0.1:{args.ollama_port}"
    cfg.agent.ollama_base_url = cfg.model.ollama_base_url = base+"/v1"
    cfg.audio.cosyvoice_url = f"http://127.0.0.1:{args.tts_port}"
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save(kind, **data):
        row = dict(kind=kind, model=cfg.agent.ollama_model if kind != "audio" else None, **data)
        rows.append(row)
        args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False)+"\n")
        print(kind, len(rows), flush=True)

    if args.audio:
        await test_audio(cfg, save)
    async with httpx.AsyncClient(trust_env=False, timeout=180) as client:
        for model in args.model or []:
            info = (await client.post(base+"/api/show", json={"model": model})).raise_for_status().json()
            if info.get("remote_host") or info.get("remote_model"):
                raise ValueError("requires local weights")
            cfg.agent.ollama_model = cfg.model.ollama_model = model
            await client.post(base+"/api/generate", json={"model": model, "prompt": "", "stream": False})
            try:
                await test_model(cfg, save)
            except Exception as exc:
                save("model_failure", error=type(exc).__name__)
            for prompt in (PROMPTS[0], PROMPTS[1], PROMPTS[-1]):
                try:
                    row = await run(cfg, 4, False, prompt, production_brain=True)
                    save("playback", prompt=prompt, **{k: row[k] for k in
                         ("first_s", "model_done_s", "gap_s", "audio_s", "wall_s", "emotion")})
                except Exception as exc:
                    save("playback_failure", prompt=prompt, error=type(exc).__name__)
    if any("error" in row for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ollama-port", type=int, default=11434)
    parser.add_argument("--tts-port", type=int, default=8020)
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--model", action="append", choices=MODELS)
    options = parser.parse_args()
    if not (options.audio or options.model):
        parser.error("select --audio and/or --model")
    asyncio.run(main(options))
