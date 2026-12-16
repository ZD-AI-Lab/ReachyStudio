"""Single-user, local-only Ollama timing. No robot, database or external APIs."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import httpx

QUESTIONS = [
    "用一句话说说为什么会下雨。",
    "请用两句话介绍桌面机器人。",
    "讲一个三十字的森林故事。",
    "用一句话介绍太阳系。",
    "用两句话解释什么是人工智能。",
]


def measure(client, model, question):
    start = perf_counter()
    first = None
    with client.stream("POST", "/api/chat", json={
        "model": model, "messages": [{"role": "user", "content": question}],
        "stream": True, "think": False,
        "options": {"temperature": 0, "num_predict": 64, "num_ctx": 8192},
    }) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            event = json.loads(line)
            if event.get("message", {}).get("content") and first is None:
                first = perf_counter()
            if event.get("done"):
                if first is None or not event.get("eval_duration"):
                    break
                return dict(first_content_ms=round((first-start)*1000, 1),
                            tokens=event["eval_count"],
                            tokens_s=round(event["eval_count"]*1e9/event["eval_duration"], 2),
                            wall_ms=round((perf_counter()-start)*1000, 1),
                            stop=event.get("done_reason", ""))
    raise RuntimeError("No complete response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--model", required=True, choices=["qwen3.8:27b", "qwen3.8:27b-q8"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=180) as client:
        if client.get("/api/ps").raise_for_status().json()["models"]:
            parser.error("Use a separate, idle Ollama instance with no resident models.")
        info = client.post("/api/show", json={"model": args.model}).raise_for_status().json()
        if info.get("remote_host") or info.get("remote_model"):
            parser.error("Only local weights are supported.")
        rows = []
        result = dict(model=args.model, quantization=info["details"]["quantization_level"],
                      version=client.get("/api/version").raise_for_status().json()["version"],
                      prompts=QUESTIONS, samples=rows)
        try:
            start = perf_counter()
            client.post("/api/generate", json={"model": args.model, "prompt": "", "stream": False,
                        "options": {"num_ctx": 8192}}).raise_for_status()
            result["load_s"] = round(perf_counter()-start, 3)
            ps = client.get("/api/ps").raise_for_status().json()["models"]
            current = next(m for m in ps if m["name"] == args.model)
            result["ollama_size_vram_bytes"] = current["size_vram"]
            result["warmup"] = measure(client, args.model, "请说你好。")
            for i in range(20):
                pos = i % len(QUESTIONS)
                try:
                    row = measure(client, args.model, QUESTIONS[pos])
                except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
                    row = {"error": type(exc).__name__}
                rows.append(dict(prompt_index=pos, **row))
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
                print(i+1, row, flush=True)
        finally:
            client.post("/api/generate", json={"model": args.model, "prompt": "",
                        "stream": False, "keep_alive": 0}).raise_for_status()


if __name__ == "__main__":
    main()
