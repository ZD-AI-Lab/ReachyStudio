"""Exercise resident local engines across voices, history and cancellation.

Never opens a real microphone, speaker, camera or motor connection. This checks
software recovery; acoustic barge-in and voice resemblance still need a person.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from head_stutter_benchmark import Recorder, run
from reachy_claw.agent.base import Turn
from reachy_claw.audio.sink import AudioSink
from reachy_claw.audio.speech import SpeechService, Utterance
from reachy_claw.audio.tts.cosyvoice import DEFAULT_URL, CosyVoiceTTS
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.settings import resolve
from reachy_claw.store.voices import FAST_REFERENCE_SECONDS, VoiceLibrary


async def cancellation(config, out):
    backend = Recorder(capture=True)
    await backend.connect()
    speech = SpeechService(AudioSink(backend, warmup_s=0),
                           CosyVoiceTTS(config.audio.cosyvoice_url, voice="robot"))
    await speech.prepare()
    progress = Utterance()

    async def sentences():
        yield "小狐狸沿着河边散步，看见小鸟正在树上唱歌，它便停下来，静静地听了一会儿。"
        yield "这一句话还没有播放，不应该被记进已经听到的历史。"
        yield "这又是一句还在排队等待的内容。"

    task = asyncio.create_task(speech.say_sentences(sentences(), progress=progress))
    try:
        await asyncio.wait_for(backend.first_packet.wait(), 40)
        await asyncio.sleep(1)
        began = time.perf_counter()
        heard = progress.heard()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        cancelled_s = time.perf_counter() - began
        assert not speech.speaking
        assert "这一句话还没有播放" not in heard
        backend.save(out / "interrupted.wav")
        backend.timeline.clear()
        backend.pcm.clear()
        resumed = time.perf_counter()
        result = await speech.say("现在继续说下一句话。")
        assert result.stats.audio_seconds > 0
        backend.save(out / "after-interruption.wav")
        return {"case": "cancel_and_resume", "cancel_s": cancelled_s,
                "next_first_s": result.stats.first_audio_ms / 1000,
                "next_wall_s": time.perf_counter() - resumed,
                "heard_history": heard, "history_excludes_unplayed": True}
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await speech.aclose()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="reachy-claw.db")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with SettingsStore(args.db) as store:
        config = resolve(store).config
        voice = next(iter(VoiceLibrary(store).all()), None)
    if voice is None:
        parser.error("no cloned voice is available")
    url = (config.audio.cosyvoice_url or DEFAULT_URL).rstrip("/")
    speakers = {"default": "robot", "fast": f"accept-fast-{voice.id}",
                "original": f"accept-original-{voice.id}"}
    async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
        state = (await client.get("http://127.0.0.1:8765/api/talk")).json()
        if state.get("running"):
            raise RuntimeError("the real robot is in a conversation")
        for mode, seconds in (("fast", FAST_REFERENCE_SECONDS), ("original", 0.0)):
            response = await client.post(url + "/voice", json={
                "id": speakers[mode],
                "path": f"{config.voice.service_directory.rstrip('/')}/{voice.id}.wav",
                "said": voice.said, "reference_seconds": seconds,
            })
            response.raise_for_status()
            if not response.json().get("ok"):
                raise RuntimeError("could not register acceptance voice")
    cases = (
        ("introduce", "default", "我叫小林，今天想和你聊聊天，简单打个招呼吧。"),
        ("remember", "fast", "我刚才告诉你，我叫什么名字？一句话回答就好。"),
        ("story_fast", "fast", "给我讲一个一百字左右的小狐狸故事，直接开始。"),
        ("voice_full", "original", "用一句话告诉我，今天可以陪我做什么。"),
        ("story_default", "default", "说一段简短的单口相声，直接开始。"),
        ("farewell", "default", "好，你先退出吧。"),
        ("new_session", "default", "你好，我又回来了，简单打个招呼。"),
    )
    history, rows = [], []
    for name, mode, prompt in cases:
        if name == "new_session":
            history = []
        row = await run(config, 4, False, prompt, True, voice=speakers[mode],
                        history=history, wav_path=args.out / f"{name}.wav")
        row.update(case=name, voice_mode=mode, prompt=prompt)
        if name == "remember":
            assert "小林" in "".join(row["requests"]), "conversation history was lost"
        if name == "farewell":
            assert row["farewell"], "the local brain did not recognise goodbye"
        history.append(Turn(heard=prompt, said="".join(row["requests"]), emotion=row["emotion"]))
        rows.append(row)
        (args.out / "measurements.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(json.dumps({k: v for k, v in row.items()
                          if k not in ("timeline", "requests")}, ensure_ascii=False), flush=True)
    rows.append(await cancellation(config, args.out))
    async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
        health = (await client.get(url + "/healthz")).json()
        assert health["ok"] and health["cuda"] and not health["speaking"]
    (args.out / "measurements.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
