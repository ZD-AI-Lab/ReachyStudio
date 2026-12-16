"""The local voice that can be cloned, and can be told how to feel.

Piper made the robot able to speak with no network. It cannot do the two
things this one is here for: sound like a particular person, and sound like it
means it. Measured on the robot, the same six sentences: CosyVoice's pace
moves from 2.6 characters a second when told to sound sleepy to 4.8 when told
to sound curious; Piper stays between 4.7 and 6.3 whatever it is told, and
reads the sad line faster than any other line in the set.

What it costs is the first packet: about 1.4s for an ordinary sentence and
2.0-2.9s with a feeling attached, against the cloud's 0.3s. The conversation
loop already has the machinery to hide that — filler lines are synthesised at
startup and play from memory, and answers are spoken a sentence at a time
while the model is still writing — which is why this is worth having at all.

The model itself lives in a container with torch and nine gigabytes of
weights (`deploy/cosyvoice_service.py`). This talks to it over HTTP, which
keeps the Bridge CPU-only: when the GPU service dies, the fallback voice still
speaks, and a robot that sounds wrong is better than a robot that is silent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator

import httpx
import numpy as np

logger = logging.getLogger("reachy_claw.audio.tts.cosyvoice")

#: What the sink is promised. The service emits 24kHz, which is resampled here
#: for the same reason Piper's 22.05kHz is: `FallbackTTS` refuses a backup
#: whose rate differs from the primary's, and the sink is told the rate once,
#: before a word is synthesised.
SAMPLE_RATE = 16000
CHANNELS = 1
DEFAULT_VOICE = "robot"

DEFAULT_URL = "http://127.0.0.1:8020"

#: Long enough for a first packet that has to load nothing (the service warms
#: itself at startup) but not so long that a dead service holds the robot
#: silent through a whole turn.
CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 30.0

#: How much louder to make it, and where the curve flattens. 1.6 brings the
#: body of a sentence from 0.106 rms to about 0.17（实测 2.0 → 0.152、2.4 → 0.195）, which is where the cloud
#: voice sits after its own gain — measured, the two then sound level at the
#: same speaker setting. The ceiling leaves headroom below the sink's own
#: clip so that nothing arrives already square.
LOUDNESS = 2.2
CEILING = 0.92


class CosyVoiceTTSError(RuntimeError):
    """Raised with what is wrong, so it can be fixed."""


class CosyVoiceTTS:
    """CosyVoice 3, over HTTP, resampled to what the sink expects."""

    def __init__(self, url: str = "", *, network: str = "direct",
                 voice: str = "", speed: float = 1.0) -> None:
        self._url = (url or DEFAULT_URL).rstrip("/")
        self.speed = speed
        #: Which registered voice to speak as. Empty lets the service use the
        #: one it started with, which is what a machine with no cloned voice
        #: yet should do rather than refusing to speak.
        self._voice = voice
        # The service is on this machine; a proxy in the environment would
        # send a local request abroad and back. See core/proxy.py for the
        # afternoon that taught this project to say so explicitly.
        self._client = httpx.AsyncClient(
            trust_env=(network == "system"),
            timeout=httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S),
        )
        self._service_rate: int | None = None
        #: One request at a time, in the order the sentences were written.
        #:
        #: The service synthesises one sentence at a time — the model is not
        #: re-entrant — so firing the lookahead's three at once does not make
        #: them arrive sooner. It makes them arrive *out of order*, because the
        #: lock inside the service is granted by whichever request reached it
        #: first, while playback is strictly in order; and it makes the ones at
        #: the back wait out the whole queue against a read timeout meant for
        #: one synthesis. Measured on the robot: long gaps between the first
        #: four sentences, then a thirty-second timeout and the rest of the
        #: answer in the fallback voice.
        #:
        #: Queued here instead, so the wait happens before the request rather
        #: than inside it, and the order is the order they were asked for.
        self._turn = asyncio.Lock()

    @property
    def name(self) -> str:
        return f"cosyvoice:{self._voice}" if self._voice else "cosyvoice"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def channels(self) -> int:
        return CHANNELS

    #: Left at one because the lifting happens here instead. The sink's gain
    #: is a plain multiply followed by a hard clip, which is right for a voice
    #: whose peaks are predictable — the cloud one lands between 0.419 and
    #: 0.476 every time, so 1.9 is safe. This one does not: measured over six
    #: utterances its peaks run 0.423 to 0.990 while the body of the sound
    #: stays at 0.056–0.142 rms. Multiplying enough to be heard would clip the
    #: loud ones; leaving it alone is what a person hears as "the local voice
    #: is quieter than the cloud".
    gain: float = 1.0
    #: How many sentences to synthesise ahead of the one being played. Five
    #: rather than the cloud's one: this voice costs GPU time instead of money,
    #: and it is slow enough that one ahead leaves audible holes between
    #: sentences. The service takes one sentence at a time anyway, so the extra
    #: ones queue rather than compete.
    #:
    #: Three was not enough on a long answer — reported as "it pauses for one
    #: to three seconds after the first sentence, and again after the second",
    #: which is the queue draining faster than it fills at the start of an
    #: answer. What deeper costs is work thrown away when somebody interrupts:
    #: up to five sentences synthesised and never played, which is GPU time
    #: rather than anything the person hears.
    lookahead: int = 5
    #: Join the opening sentences until the first request has at least this
    #: many characters. This voice costs about a second per request whatever
    #: the length, so a two-character opener is a second of synthesis that
    #: buys one second of playback and leaves the next sentence late. Measured:
    #: an 11-character opener leaves a 0.16s gap, a 2-character one leaves
    #: 1.5s. So the bar sits just under the length that already works: an
    #: opener that is a real sentence goes on its own and nothing is delayed.
    min_first_chars: int = 10
    #: Prefer continuous playback over the earliest possible first packet.
    #: This is PCM held here, not a larger buffer on the robot: stopping still
    #: flushes the ordinary 250 ms device lead. Short answers flush at EOF.
    startup_audio_s: float = 4.0
    startup_wait_s: float = 8.0

    def _louder(self, samples: np.ndarray) -> np.ndarray:
        """Lift the quiet body without squaring off the loud moments.

        `tanh` rather than a clip: it is linear where the signal spends most
        of its time and bends only as it approaches the ceiling, so the gain
        is real for the body of the sentence and the occasional transient is
        rounded rather than flattened. A hard clip at the same gain buzzes on
        exactly the syllables that were already loudest.
        """
        if LOUDNESS == 1.0:
            return samples
        return CEILING * np.tanh(samples * LOUDNESS / CEILING)

    async def warmup(self) -> None:
        """Ask whether the service is up, without making it speak."""
        try:
            reply = await self._client.get(f"{self._url}/healthz")
            reply.raise_for_status()
            # Up but on the CPU is the failure that does not announce itself:
            # every sentence takes about ten times as long, a long answer
            # times out into the fallback voice, and the only symptom is that
            # the local voice "got worse". Restarting the container fixes it.
            if not reply.json().get("cuda", True):
                logger.warning(
                    "本地合成服务没有用上 GPU，合成会慢十倍左右。"
                    "多半是宿主机驱动更新过而容器还持着旧的注入库："
                    "docker restart cv-build，然后重新启动服务")
        except Exception as exc:
            raise CosyVoiceTTSError(
                f"本地合成服务没有应答（{self._url}）。"
                f"先在容器里启动 deploy/cosyvoice_service.py。原因：{exc}"
            ) from exc

    def _resample(self, raw: bytes, rate: int) -> bytes:
        """To the sink's rate, and up to the sink's expected loudness."""
        if not raw:
            return raw
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if rate != SAMPLE_RATE:
            wanted = int(len(samples) * SAMPLE_RATE / rate)
            if wanted <= 0:
                return b""
            # Linear, as in the Piper provider: a filter and a dependency do
            # not pay for themselves on speech at these rates.
            at = np.linspace(0, len(samples) - 1, wanted, dtype=np.float32)
            samples = np.interp(at, np.arange(len(samples)), samples)
        return (np.clip(self._louder(samples), -1.0, 1.0) * 32767
                ).astype("<i2").tobytes()

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Yield the sentence as it is synthesised.

        `pitch` is ignored: the feeling travels in `instruction`, which this
        model takes as plain language, and shifting the pitch of a cloned
        voice is how it stops sounding like the person it was cloned from.
        """
        said = (text or "").strip()
        if not said:
            return
        body = {"text": said, "instruction": (instruction or "").strip(),
                "voice": self._voice, "speed": float(self.speed)}
        queued_at = time.perf_counter()
        try:
            async with self._turn:
                requested_at = time.perf_counter()
                async with self._client.stream(
                    "POST", f"{self._url}/tts", json=body
                ) as reply:
                    reply.raise_for_status()
                    rate = int(reply.headers.get("X-Sample-Rate", 24000))
                    self._service_rate = rate
                    # An odd byte would split a sample across two chunks and
                    # put a click in the middle of a word.
                    spare = b""
                    first = True
                    async for piece in reply.aiter_bytes():
                        if not piece:
                            continue
                        piece = spare + piece
                        keep = len(piece) - (len(piece) % 2)
                        spare = piece[keep:]
                        if keep:
                            if first:
                                first = False
                                logger.info(
                                    "CosyVoice first packet: %d chars, speed %.2f, "
                                    "queue %.0f ms, request %.0f ms",
                                    len(said), self.speed,
                                    (requested_at - queued_at) * 1000,
                                    (time.perf_counter() - requested_at) * 1000,
                                )
                            yield self._resample(piece[:keep], rate)
        except httpx.HTTPError as exc:
            raise CosyVoiceTTSError(
                f"本地合成失败（{self._url}）：{exc}"
            ) from exc

    async def aclose(self) -> None:
        await self._client.aclose()
