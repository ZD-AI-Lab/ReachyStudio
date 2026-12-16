"""Compare built-in, full-reference and fast-reference voices without playback.

Uses the running CosyVoice service; loads no additional GPU engine and never
changes the selected voice. Optional Ollama load uses the configured model.
All samples are saved for listening and local ASR checks.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx

from reachy_claw.audio.tts.cosyvoice import DEFAULT_URL, DEFAULT_VOICE
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.settings import resolve
from reachy_claw.store.voices import FAST_REFERENCE_SECONDS, VoiceLibrary

TEXTS = {
    "sentence": "我看见你手里拿着一个杯子。",
    "long": "这个笔记本壳子碎得像蜘蛛网，居然还没换外壳就接着干活，"
            "你这台机器陪你熬过不少夜吧。",
}


def ollama_load(config, ready: threading.Event) -> int:
    """Keep actual token generation running alongside synthesis."""
    tokens = 0
    with httpx.Client(trust_env=False, timeout=120) as client:
        with client.stream("POST", config.agent.ollama_base_url.rstrip("/")
                           + "/chat/completions", json={
            "model": config.agent.ollama_model, "stream": True,
            "max_tokens": 256, "reasoning_effort": "none", "temperature": 0,
            "messages": [{"role": "user", "content":
                          "请直接讲一个三百字左右的森林小动物故事，不要标题。"}],
        }) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    delta = json.loads(line[6:]).get("choices", [{}])[0].get("delta", {})
                    if delta.get("content"):
                        tokens += 1
                        ready.set()
    return tokens


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="reachy-claw.db")
    parser.add_argument("--voice", help="voice library ID; first voice if omitted")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--case", choices=(*TEXTS, "all"), default="all")
    parser.add_argument("--with-ollama", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    with SettingsStore(args.db) as store:
        config = resolve(store).config
        voices = VoiceLibrary(store).all()
        voice = VoiceLibrary(store).get(args.voice) if args.voice else next(iter(voices), None)
    if voice is None:
        parser.error("no such voice in the library")
    args.out.mkdir(parents=True, exist_ok=True)
    url = (config.audio.cosyvoice_url or DEFAULT_URL).rstrip("/")
    variants = [("default", DEFAULT_VOICE, None),
                ("original", f"probe-original-{voice.id}", 0.0),
                ("fast", f"probe-fast-{voice.id}", FAST_REFERENCE_SECONDS)]
    rows = []
    with httpx.Client(trust_env=False, timeout=120) as client, ThreadPoolExecutor(max_workers=1) as pool:
        health = client.get(url + "/healthz")
        health.raise_for_status()
        if not health.json().get("cuda"):
            raise RuntimeError("CosyVoice is not running on CUDA")
        for label, speaker, limit in variants:
            if limit is None:
                continue
            reply = client.post(url + "/voice", json={
                "id": speaker,
                "path": f"{config.voice.service_directory.rstrip('/')}/{voice.id}.wav",
                "said": voice.said, "reference_seconds": limit,
            })
            reply.raise_for_status()
            if not reply.json().get("ok"):
                raise RuntimeError("voice registration failed")
            registered = client.get(url + "/healthz").json()
            if registered.get("reference_seconds", {}).get(speaker) != limit:
                raise RuntimeError("service does not support the requested reference mode")
        cases = TEXTS.items() if args.case == "all" else [(args.case, TEXTS[args.case])]
        for case, text in cases:
            for iteration in range(args.rounds):
                # Rotate the order to avoid systematically favouring one voice.
                order = variants[iteration % 3:] + variants[:iteration % 3]
                for label, speaker, _ in order:
                    load = None
                    if args.with_ollama:
                        ready = threading.Event()
                        load = pool.submit(ollama_load, config, ready)
                        if not ready.wait(30):
                            if load.done():
                                load.result()
                            raise RuntimeError("Ollama did not begin generating")
                    began = time.perf_counter()
                    first = None
                    chunks, pcm = [], bytearray()
                    with client.stream("POST", url + "/tts", json={
                        "text": text, "voice": speaker, "speed": 1.0,
                    }) as response:
                        response.raise_for_status()
                        for chunk in response.iter_bytes():
                            elapsed = time.perf_counter() - began
                            if first is None:
                                first = elapsed
                            pcm.extend(chunk)
                            chunks.append({"at_s": elapsed, "audio_s": len(chunk) / 48000})
                    wall = time.perf_counter() - began
                    seconds = len(pcm) / 48000
                    if not seconds:
                        raise RuntimeError("synthesis returned empty audio")
                    until, gap = first, 0.0
                    for chunk in chunks:
                        gap += max(0.0, chunk["at_s"] - until)
                        until = max(until, chunk["at_s"]) + chunk["audio_s"]
                    path = args.out / f"{case}-{label}-{iteration}.wav"
                    with wave.open(str(path), "wb") as wav:
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(24000)
                        wav.writeframes(pcm)
                    row = {"case": case, "voice": label, "iteration": iteration,
                           "text": text, "first_s": first, "wall_s": wall,
                           "audio_s": seconds, "rtf": wall / seconds,
                           "unbuffered_gap_s": gap, "chunks": chunks,
                           "with_ollama": args.with_ollama}
                    if load:
                        row["ollama_chunks"] = load.result()
                    rows.append(row)
                    (args.out / "measurements.json").write_text(
                        json.dumps(rows, ensure_ascii=False, indent=2))
                    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v
                                      for k, v in row.items() if k not in ("chunks", "text")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
