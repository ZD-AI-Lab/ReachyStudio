"""Doubao (Volcano Engine) streaming speech recognition.

Cloud recognition is markedly better at Chinese than a small local whisper,
and it frees the Bridge from Apple Silicon — mlx-whisper cannot follow this
project onto other hardware.

It also removes the fixed recording window eventually: the service decides
when an utterance has ended, which is a better answer than guessing five
seconds. This first implementation keeps the existing interface — a complete
recording in, text out — because the caller still records a fixed window; the
streaming semantics only pay off once a wake word opens the session.

The wire format is ByteDance's binary speech protocol: a four byte header,
then a big-endian payload length, then gzipped JSON or raw audio.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
import uuid
from dataclasses import dataclass

import numpy as np

from .base import Transcript

logger = logging.getLogger("reachy_claw.audio.asr.doubao")

SAMPLE_RATE = 16000

# -- protocol constants -------------------------------------------------
PROTOCOL_VERSION = 0b0001
HEADER_SIZE = 0b0001

CLIENT_FULL_REQUEST = 0b0001
CLIENT_AUDIO_ONLY = 0b0010
SERVER_FULL_RESPONSE = 0b1001
SERVER_ERROR = 0b1111

#: Flags occupy the low nibble of header byte 1. Bit 0 says whether the four
#: bytes after the header carry a sequence number; bit 1 marks the last packet.
#: They are independent, so 0b0010 means "final packet, and no sequence
#: number" — reading one where none exists shifts the payload length by four
#: bytes and turns the rest of the frame into noise.
NO_SEQUENCE = 0b0000
HAS_SEQUENCE = 0b0001
LAST_NO_SEQUENCE = 0b0010      # final audio packet, no sequence number
LAST_WITH_SEQUENCE = 0b0011

JSON_SERIALIZATION = 0b0001
NO_SERIALIZATION = 0b0000
GZIP = 0b0001


class DoubaoASRError(RuntimeError):
    pass


@dataclass(slots=True)
class _Frame:
    message_type: int
    payload: bytes


def _header(message_type: int, flags: int, serialization: int, compression: int) -> bytes:
    return bytes([
        (PROTOCOL_VERSION << 4) | HEADER_SIZE,
        (message_type << 4) | flags,
        (serialization << 4) | compression,
        0x00,
    ])


def _pack(message_type: int, flags: int, payload: bytes, *, is_json: bool) -> bytes:
    body = gzip.compress(payload)
    serialization = JSON_SERIALIZATION if is_json else NO_SERIALIZATION
    return (
        _header(message_type, flags, serialization, GZIP)
        + len(body).to_bytes(4, "big")
        + body
    )


def _unpack(message: bytes) -> _Frame:
    if len(message) < 8:
        raise DoubaoASRError(f"truncated frame ({len(message)} bytes)")
    message_type = message[1] >> 4
    flags = message[1] & 0x0F
    compression = message[2] & 0x0F
    offset = 4 + (4 if flags & HAS_SEQUENCE else 0)
    size = int.from_bytes(message[offset:offset + 4], "big")
    payload = message[offset + 4: offset + 4 + size]
    if compression == GZIP and payload:
        payload = gzip.decompress(payload)
    return _Frame(message_type=message_type, payload=payload)


class DoubaoASR:
    """Sends a complete recording and returns what was said."""

    def __init__(
        self,
        *,
        endpoint: str,
        resource_id: str,
        api_key: str = "",
        app_id: str = "",
        access_token: str = "",
        language: str | None = "zh",
        timeout_s: float = 20.0,
        network: str = "direct",
        nonstream: bool = True,
    ) -> None:
        if not api_key and not (app_id and access_token):
            raise DoubaoASRError(
                "Doubao ASR is not configured. Either set "
                "audio.doubao_asr_api_key (new console), or both "
                "audio.doubao_asr_app_id and audio.doubao_asr_access_token."
            )
        self._endpoint = endpoint
        self._network = network
        #: The second pass. On by default — see where it is sent for the
        #: measurement that decided that. Switchable so the cost of it can be
        #: measured again against a local recogniser rather than assumed.
        self._nonstream = nonstream
        self._resource_id = resource_id
        self._api_key = api_key
        self._app_id = app_id
        self._access_token = access_token
        self._language = language
        self._timeout_s = timeout_s

    @property
    def name(self) -> str:
        return "doubao-asr"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def auth_mode(self) -> str:
        return "api_key" if self._api_key else "app_id + access_token"

    def _headers(self) -> dict[str, str]:
        """One scheme, never both — the same trap the TTS side already hit."""
        headers = {
            "X-Api-Resource-Id": self._resource_id,
            "X-Api-Request-Id": str(uuid.uuid4()),
            "X-Api-Connect-Id": str(uuid.uuid4()),
            "X-Api-Sequence": "-1",          # required, and always this value
        }
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        else:
            headers["X-Api-App-Key"] = self._app_id
            headers["X-Api-Access-Key"] = self._access_token
        return headers

    def _start_request(self) -> bytes:
        # `language` is deliberately absent: only the non-streaming endpoint
        # accepts it, and with it unset the model already covers Mandarin
        # alongside English and several regional varieties.
        request = {
            "user": {"uid": "reachy-claw"},
            "audio": {
                "format": "pcm",
                "codec": "raw",
                "rate": SAMPLE_RATE,
                "bits": 16,
                "channel": 1,
            },
            "request": {
                "model_name": "bigmodel",
                "enable_punc": True,
                "enable_itn": True,
                # A second, non-streaming pass over the finished utterance.
                # Reported on the robot: one- and two-character answers — 是,
                # 不是, 对 — often came back empty. Measured on 24 short words:
                # 17 recognised without it, 19 with it; one long sentence
                # waited 179 → 487 ms, the rest unchanged. The words it still
                # misses are handled in the conversation loop.
                "enable_nonstream": self._nonstream,
            },
        }
        return _pack(
            CLIENT_FULL_REQUEST, NO_SEQUENCE,
            json.dumps(request).encode("utf-8"), is_json=True,
        )

    @staticmethod
    def _extract_text(payload: bytes) -> str:
        if not payload:
            return ""
        try:
            message = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return ""
        result = message.get("result") or {}
        if isinstance(result, list):
            return " ".join(str(r.get("text", "")) for r in result).strip()
        text = result.get("text")
        if text:
            return str(text).strip()
        utterances = result.get("utterances") or []
        return " ".join(str(u.get("text", "")) for u in utterances).strip()

    async def transcribe(self, audio: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Doubao ASR expects {SAMPLE_RATE}Hz, got {sample_rate}Hz"
            )
        import websockets

        pcm = np.clip(audio, -1.0, 1.0)
        pcm = (pcm * 32767).astype("<i2").tobytes()
        started = time.perf_counter()
        text = ""

        try:
            async with websockets.connect(
                self._endpoint,
                additional_headers=self._headers(),
                open_timeout=self._timeout_s,
                close_timeout=5,
                max_size=None,
                # websockets reads the environment's proxy settings by
                # default, which is the Sprint 0 trap in a third place. This
                # endpoint is domestic; the proxy is for reaching abroad.
                proxy=True if self._network == "system" else None,
            ) as socket:
                await socket.send(self._start_request())
                await socket.recv()                     # session acknowledgement

                # 200ms of audio per packet, the last one flagged as final.
                step = SAMPLE_RATE * 2 // 5
                for offset in range(0, len(pcm), step):
                    chunk = pcm[offset:offset + step]
                    last = offset + step >= len(pcm)
                    await socket.send(_pack(
                        CLIENT_AUDIO_ONLY,
                        LAST_NO_SEQUENCE if last else NO_SEQUENCE,
                        chunk, is_json=False,
                    ))

                # The service closes the socket once it has acknowledged the
                # final packet, so a normal closure is the end of the answer,
                # not a failure.
                import websockets.exceptions as ws_errors

                while True:
                    try:
                        frame = _unpack(await socket.recv())
                    except ws_errors.ConnectionClosedOK:
                        break
                    except ws_errors.ConnectionClosed as exc:
                        if exc.rcvd is not None and exc.rcvd.code == 1000:
                            break
                        raise
                    if frame.message_type == SERVER_ERROR:
                        raise DoubaoASRError(
                            f"Doubao ASR error: "
                            f"{frame.payload.decode('utf-8', 'replace')[:200]}"
                        )
                    found = self._extract_text(frame.payload)
                    if found:
                        text = found
        except DoubaoASRError:
            raise
        except Exception as exc:
            raise DoubaoASRError(f"Doubao ASR request failed: {exc}") from exc

        return Transcript(
            text=text,
            language=self._language,
            duration_s=audio.size / SAMPLE_RATE,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def open_stream(self) -> "DoubaoStream":
        """A session fed while the person is still talking.

        Measured against the same recordings on 2026-09-14: sent in one burst
        after the recording, 1001-1553 ms to the answer, 840-1396 of it the
        service decoding; sent at the pace it was spoken, 115-135 ms after the
        last packet. Punctuation came back cleaner too — the burst produced
        "给我。讲一个。小笑话。吧？" for what streaming heard as "给我讲一个小笑话吧？".
        """
        return DoubaoStream(self)

    async def aclose(self) -> None:
        return None


#: Audio is buffered to this before a packet goes out. 20 ms frames arrive from
#: the robot; a packet each would be fifty round trips a second for nothing.
STREAM_PACKET_S = 0.1


class DoubaoStream:
    """One utterance, sent as it is heard.

    `feed` never waits: it queues. A background task connects — in the first
    moments of speech, so the ~140 ms handshake costs the person nothing —
    and drains the queue in packets as it goes. The last packet is held back
    until `finish`, because the protocol marks the end on a packet that
    carries audio.
    """

    def __init__(self, asr: DoubaoASR) -> None:
        import asyncio

        self._asr = asr
        self._queue: asyncio.Queue = asyncio.Queue()
        self._text = ""
        #: perf_counter of the last time the text changed, or None.
        self.changed_at: float | None = None
        self._partials = 0
        self._task = asyncio.ensure_future(self._run())
        self.fed_s = 0.0

    @property
    def text(self) -> str:
        """What has been recognised so far. Revised as more audio arrives."""
        return self._text

    def feed(self, audio: np.ndarray) -> None:
        if self._task.done():
            return                      # failed already; finish() will say so
        samples = np.asarray(audio, dtype=np.float32)
        self.fed_s += samples.size / SAMPLE_RATE
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        self._queue.put_nowait(pcm)

    async def finish(self) -> Transcript:
        import asyncio

        started = time.perf_counter()
        self._queue.put_nowait(None)
        try:
            await asyncio.wait_for(asyncio.shield(self._task), self._asr._timeout_s)
        except asyncio.TimeoutError:
            self._task.cancel()
            raise DoubaoASRError("Doubao ASR stream did not finish in time") from None
        self._task.result()             # re-raise a failure from the sender
        return Transcript(
            text=self._text,
            language=self._asr._language,
            duration_s=self.fed_s,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    async def abort(self) -> None:
        import asyncio

        if not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass

    async def _run(self) -> None:
        import asyncio

        import websockets
        import websockets.exceptions as ws_errors

        asr = self._asr
        try:
            async with websockets.connect(
                asr._endpoint,
                additional_headers=asr._headers(),
                open_timeout=asr._timeout_s,
                close_timeout=5,
                max_size=None,
                proxy=True if asr._network == "system" else None,
            ) as socket:
                await socket.send(asr._start_request())
                await socket.recv()                     # session acknowledgement

                async def read() -> None:
                    while True:
                        try:
                            frame = _unpack(await socket.recv())
                        except ws_errors.ConnectionClosedOK:
                            return
                        except ws_errors.ConnectionClosed as exc:
                            if exc.rcvd is not None and exc.rcvd.code == 1000:
                                return
                            raise
                        if frame.message_type == SERVER_ERROR:
                            raise DoubaoASRError(
                                "Doubao ASR error: "
                                + frame.payload.decode("utf-8", "replace")[:200]
                            )
                        found = asr._extract_text(frame.payload)
                        if found:
                            self._partials += 1
                            if found != self._text:
                                self.changed_at = time.perf_counter()
                            self._text = found

                reader = asyncio.ensure_future(read())
                packet_bytes = int(SAMPLE_RATE * STREAM_PACKET_S) * 2
                pending = b""
                held: bytes | None = None
                try:
                    while True:
                        item = await self._queue.get()
                        if item is None:
                            last = (held or b"") + pending
                            if not last:
                                last = bytes(640)      # 20 ms of silence to end on
                            await socket.send(_pack(
                                CLIENT_AUDIO_ONLY, LAST_NO_SEQUENCE, last, is_json=False,
                            ))
                            break
                        pending += item
                        while len(pending) >= packet_bytes:
                            packet, pending = pending[:packet_bytes], pending[packet_bytes:]
                            if held is not None:
                                await socket.send(_pack(
                                    CLIENT_AUDIO_ONLY, NO_SEQUENCE, held, is_json=False,
                                ))
                            held = packet
                    await reader
                finally:
                    if not reader.done():
                        reader.cancel()
        except DoubaoASRError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise DoubaoASRError(f"Doubao ASR stream failed: {exc}") from exc
