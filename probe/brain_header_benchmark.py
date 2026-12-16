"""Compare local reply metadata formats without executing robot tools."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.controller import ReachyController
from reachy_claw.mcp.server import _one_brain
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.settings import resolve
from reachy_claw.tools.registry import brain_surface

PROMPTS = (
    ("greet", "你好，简单打个招呼。"),
    ("comfort", "我有点累了，安慰我两句。"),
    ("story", "给我讲一个短小狐狸故事，直接开始。"),
    ("action", "点点头，表示你同意。"),
    ("farewell", "好，你先退出吧。"),
    ("see", "看看我手里拿的是什么。"),
)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="reachy-claw.db")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with SettingsStore(args.db) as store:
        config = resolve(store).config
        controller = ReachyController(config, FakeBackend())
        # Only descriptions leave the fake controller. Neither motor nor
        # camera callbacks are executed by this probe.
        specs = brain_surface(controller, store=store, vision=lambda: None).specs
    rows = []
    for iteration in range(args.rounds):
        order = ("full", "compact") if iteration % 2 == 0 else ("compact", "full")
        for mode in order:
            brain = _one_brain(config, "ollama", specs)
            brain._compact_metadata = mode == "compact"
            try:
                for case, prompt in PROMPTS:
                    began = time.perf_counter()
                    reply = await brain.respond_stream(prompt, [])
                    decision = time.perf_counter() - began
                    said = reply.text
                    if reply.stream is not None:
                        said = "".join([piece async for piece in reply.stream])
                    row = {"iteration": iteration, "mode": mode, "case": case,
                           "decision_s": decision, "done_s": time.perf_counter() - began,
                           "emotion": reply.emotion, "actions": reply.actions,
                           "farewell": reply.farewell,
                           "tool": reply.tool.name if reply.tool else None,
                           "text": said}
                    rows.append(row)
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
                    print(json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)
            finally:
                await brain.aclose()


if __name__ == "__main__":
    asyncio.run(main())
