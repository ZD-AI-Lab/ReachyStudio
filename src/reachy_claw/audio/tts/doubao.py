"""Doubao (Volcano Engine) streaming speech synthesis.

Uses the unidirectional HTTP streaming endpoint: the whole utterance is sent
once and audio comes back in chunks, so the robot starts speaking well before
synthesis finishes. That is the entire latency argument — the listener
experiences the gap before the first sound, not the total synthesis time.

The bidirectional endpoint exists and is the better fit for feeding a language
model's token stream, but nothing upstream produces one today: ``reachy_speak``
is an MCP tool call and receives a finished string. Building for that now would
be building for an architecture that does not exist yet, so the provider
exposes ``stream_text`` as the seam for when it does.

Audio is requested as **pcm 16 kHz**, which is exactly what the robot's speaker
wants, so nothing is resampled on the way through.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator

import httpx

logger = logging.getLogger("reachy_claw.audio.tts.doubao")

ENDPOINT = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
RESOURCE_ID = "seed-tts-2.0"

#: The robot's speaker runs at 16 kHz, so asking for it avoids a resample.
SAMPLE_RATE = 16000



def _rate(speed: float) -> int:
    """The vendor's speaking rate for a human-facing multiplier.

    `speech_rate` is an integer and rejects anything else: sending 0.8 fails
    the whole request with "cannot unmarshal number 0.8 into Go struct field",
    so the ratio this project stored was never usable — 1.0 happened to work
    only because Go accepts an integral float, and it meant 1, which is
    normal speed. The setting had never done anything.

    Measured against the endpoint, audio length against rate:

        -50 -> 2.00x    -20 -> 1.20x    0 -> 1.00x    50 -> 0.67x

    which is 100 / (100 + rate), so a multiplier maps back as below.
    """
    return max(-50, min(100, round((float(speed) - 1.0) * 100)))

class DoubaoTTSError(RuntimeError):
    """Raised with the vendor's own message, so the cause is visible."""


class DoubaoTTS:
    def __init__(
        self,
        api_key: str = "",
        *,
        app_id: str = "",
        access_token: str = "",
        voice: str = "",
        speed: float = 1.0,
        endpoint: str = ENDPOINT,
        timeout_s: float = 30.0,
        network: str = "direct",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key and not (app_id and access_token):
            raise DoubaoTTSError(
                "Doubao TTS is not configured. Either set audio.doubao_api_key "
                "(new console), or set both audio.doubao_app_id and "
                "audio.doubao_access_token (legacy console)."
            )
        self._api_key = api_key
        self._app_id = app_id
        self._access_token = access_token
        self._voice = voice
        self._speed = speed
        self._endpoint = endpoint
        # One client, kept open: a fresh TLS handshake per utterance would land
        # squarely on first-audio latency.
        # trust_env carries the proxy decision. This endpoint is domestic and
        # the machine's proxy is for reaching services abroad: measured, first
        # audio went from ~800ms direct to 1708ms through it.
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s, trust_env=(network == "system")
        )
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return f"doubao:{self._voice}" if self._voice else "doubao"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def channels(self) -> int:
        return 1

    def _headers(self) -> dict[str, str]:
        """One auth scheme, never both.

        The two consoles authenticate differently: the current one takes a
        single X-Api-Key, the legacy one takes an app id plus an access key.
        Sending both makes the service fall back to legacy validation and
        reject the request — and the error points at credentials, which is a
        long way from "the client sent one header too many".
        """
        headers = {
            "X-Api-Resource-Id": RESOURCE_ID,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "Content-Type": "application/json",
        }
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        else:
            headers["X-Api-App-Key"] = self._app_id
            headers["X-Api-Access-Key"] = self._access_token
        return headers

    @property
    def speed(self) -> float:
        return self._speed

    @speed.setter
    def speed(self, value: float) -> None:
        """Settable while running, on purpose.

        Speaking rate is judged by ear, one utterance at a time, and a setting
        that needs a restart to be heard cannot be judged that way. Three
        settings have already shipped in this project that the page could
        change and the robot ignored.
        """
        self._speed = max(0.5, min(2.0, float(value)))

    @property
    def auth_mode(self) -> str:
        return "api_key" if self._api_key else "app_id + access_token"

    def _payload(self, text: str, instruction: str = "", pitch: int = 0) -> dict:
        audio: dict[str, object] = {
            "format": "pcm",
            "sample_rate": SAMPLE_RATE,
            "speech_rate": _rate(self._speed),
        }
        request: dict[str, object] = {"text": text}
        if self._voice:
            request["speaker"] = self._voice
        if instruction:
            # A plain-language direction for the delivery. Documented under
            # the bidirectional endpoint; measured to work here too.
            request["context_texts"] = [instruction]
        if pitch:
            request["post_process"] = {"pitch": max(-12, min(12, int(pitch)))}
        return {"req_params": {"audio_params": audio, **request}}

    @property
    def gain(self) -> float:
        """How far this voice's output sits below full scale.

        Measured across eight utterances — short, long, questions, numbers,
        and every emotion — the peak lands between 0.419 and 0.476, a spread
        of 13%. Multiplying by 1.9 puts the loudest at 0.90 and the quietest
        at 0.80, so nothing clips and the speaker no longer has to run near
        maximum to be heard.
        """
        return 1.9

    async def stream(
        self, text: str, instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Yield 16-bit PCM chunks as the vendor produces them.

        The response is line-delimited JSON carrying base64 audio, and a line
        routinely spans several HTTP chunks — measured at 19 chunks for 12
        lines. Decoding each chunk on its own therefore fed the speaker a
        mixture of real audio and the text of half-parsed JSON, which came out
        as noise you could almost hear words in.

        Failures also arrive as **HTTP 200 with an error body**, so the status
        code proves nothing on its own.
        """
        async with self._client.stream(
            "POST", self._endpoint, headers=self._headers(),
            json=self._payload(text, instruction, pitch),
        ) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode("utf-8", "replace")[:300]
                raise DoubaoTTSError(
                    f"Doubao TTS returned HTTP {response.status_code}: {body}"
                )

            buffer = b""
            framing: str | None = None
            emitted = 0

            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                if framing is None:
                    # Decide once, from the start of the stream: some
                    # deployments send raw PCM, which must not be split on
                    # bytes that happen to look like newlines.
                    framing = "json" if chunk.lstrip()[:1] in (b"{", b"d") else "pcm"
                if framing == "pcm":
                    emitted += len(chunk)
                    yield chunk
                    continue

                buffer += chunk
                while b"\n" in buffer:
                    line, _, buffer = buffer.partition(b"\n")
                    for audio in self._decode_line(line):
                        emitted += len(audio)
                        yield audio

            if framing == "json" and buffer.strip():
                for audio in self._decode_line(buffer):
                    emitted += len(audio)
                    yield audio

            if not emitted:
                raise DoubaoTTSError(
                    "Doubao TTS returned no audio. The request was accepted but "
                    "produced nothing playable."
                )

    @classmethod
    def _decode_line(cls, line: bytes) -> list[bytes]:
        """One complete line: audio, nothing, or an error worth raising."""
        import base64

        line = line.strip()
        if not line or line == b"[DONE]":
            return []
        if line.startswith(b"data:"):
            line = line[5:].strip()
        try:
            message = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            # Not JSON after all. Discard rather than play it: feeding stray
            # bytes to the speaker is what produced the noise this replaced.
            logger.debug("discarding %d unparseable bytes", len(line))
            return []
        if not isinstance(message, dict):
            return []
        code = message.get("code")
        if code not in (None, 0, 20000000):
            raise DoubaoTTSError(cls._explain(code, message.get("message", "")))
        payload = message.get("data") or message.get("audio") or ""
        return [base64.b64decode(payload)] if payload else []

    @staticmethod
    def _explain(code: object, message: str) -> str:
        """Attach the fix to the vendor's message where the cause is known."""
        hint = ""
        text = message.lower()
        if "speaker" in text or "resource" in text:
            hint = (
                " — set 音色 (audio.doubao_voice) to a speaker your account has "
                "enabled for seed-tts-2.0; the resource and the speaker must match."
            )
        elif "auth" in text or "token" in text or "key" in text:
            hint = (
                " — check the API Key, and remember the two auth schemes are "
                "exclusive: API Key alone, or APP ID plus Access Token."
            )
        return f"Doubao TTS error {code}: {message}{hint}"

    async def stream_text(
        self, chunks: AsyncIterator[str], instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Seam for the bidirectional endpoint.

        Until something upstream streams text, this collects the chunks and
        uses the unidirectional path, which is still correct — just without the
        head start that feeding partial text would buy.
        """
        text = "".join([chunk async for chunk in chunks])
        async for audio in self.stream(text, instruction, pitch):
            yield audio

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
