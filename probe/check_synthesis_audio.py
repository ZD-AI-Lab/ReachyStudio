"""Check saved synthesis with local CPU recognition, without audio playback."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import re
import sys
import wave

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reachy_claw.audio.asr.sherpa import SherpaASR


def normalise(text):
    return "".join(re.findall(r"[\w\u3400-\u9fff]", text)).lower()


def character_errors(expected, actual):
    previous = list(range(len(actual) + 1))
    for i, left in enumerate(expected, 1):
        current = [i]
        for j, right in enumerate(actual, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1] / max(1, len(expected))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected = {}
    for path in args.directory.rglob("measurements.json"):
        for index, row in enumerate(json.loads(path.read_text())):
            if "iteration" in row:
                name = f"{row['case']}-{row['voice']}-{row['iteration']}.wav"
                text = row["text"]
            elif "requests" in row:
                name = row["case"] + ".wav" if row.get("case") else f"reply-{index}.wav"
                text = "".join(row["requests"])
            elif row.get("case") == "cancel_and_resume":
                name, text = "after-interruption.wav", "现在继续说下一句话。"
            else:
                continue
            expected[path.parent / name] = text
    recogniser, rows = SherpaASR(), []
    try:
        for path in sorted(args.directory.rglob("*.wav")):
            with wave.open(str(path), "rb") as wav:
                rate, channels = wav.getframerate(), wav.getnchannels()
                if wav.getsampwidth() != 2:
                    raise ValueError(f"expected PCM16 audio: {path.name}")
                audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            samples = audio.astype(np.float32).reshape(-1, channels).mean(axis=1) / 32768
            divisor = math.gcd(rate, 16000)
            samples = resample_poly(samples, 16000 // divisor, rate // divisor)
            # Refine independent short windows so long stories do not lose
            # their tail at SenseVoice's maximum recording length.
            texts = []
            for start in range(0, len(samples), 12 * 16000):
                result = await recogniser.transcribe(samples[start:start + 12 * 16000], 16000)
                texts.append(result.text)
            said = "".join(texts)
            target = expected.get(path)
            row = {"file": str(path.relative_to(args.directory)), "recognised": said,
                   "expected": target,
                   "character_error_rate": character_errors(normalise(target), normalise(said))
                   if target else None}
            rows.append(row)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await recogniser.aclose()


if __name__ == "__main__":
    asyncio.run(main())
