"""Doubao bidirectional streaming synthesis, over a WebSocket.

The unidirectional endpoint takes a finished sentence. This one takes text as
it arrives, which is the point: a model's answer exists a character at a time,
and waiting for the last one before starting to synthesise throws away the
head start. Measured on the vision model, the first characters arrive at about
half the time the whole answer takes.

Everything the client sends is a control frame carrying an event: open the
connection, open a session, push text as many times as there is text, close
the session. Audio comes back as TTSResponse frames whose payload is raw PCM.
CancelSession exists too, which is the seam an interruption will use.
Measured: a person talking over the robot is recognised even at full playback
volume, so the trigger is buildable — this is the protocol half of stopping
mid-sentence, waiting for it.

Sessions are cheap; connections are not. One connection is kept open and each
utterance is a session on it, so a sentence does not pay a TLS handshake.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator

import websockets
from websockets.exceptions import WebSocketException

from .framing import Event, Frame, MsgType, client_event

logger = logging.getLogger("reachy_claw.audio.tts.doubao_ws")

ENDPOINT = "wss://openspeech.bytedance.com/api/v3/tts/bidirection"
#: seed-tts-2.0 for the public voices, seed-icl-2.0 for cloned ones. They are
#: not interchangeable: a cloned speaker on the public resource is rejected.
RESOURCE_ID = "seed-tts-2.0"
CLONED_RESOURCE_ID = "seed-icl-2.0"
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

class DoubaoStreamTTSError(RuntimeError):
    """Raised with the vendor's own message, so the cause is visible."""


class DoubaoStreamTTS:
    def __init__(
        self,
        api_key: str = "",
        *,
        app_id: str = "",
        access_token: str = "",
        voice: str = "",
        speed: float = 1.0,
        endpoint: str = ENDPOINT,
        resource_id: str = RESOURCE_ID,
        timeout_s: float = 30.0,
        network: str = "direct",
    ) -> None:
        if not api_key and not (app_id and access_token):
            raise DoubaoStreamTTSError(
                "Doubao streaming TTS is not configured. Either set "
                "audio.doubao_api_key, or both audio.doubao_app_id and "
                "audio.doubao_access_token."
            )
        self._api_key = api_key
        self._app_id = app_id
        self._access_token = access_token
        self._voice = voice
        self._speed = speed
        self._endpoint = endpoint
        self._resource_id = resource_id
        self._timeout_s = timeout_s
        self._network = network
        self._socket = None
        self._lock = asyncio.Lock()
        self._session: str | None = None

    @property
    def name(self) -> str:
        return f"doubao-ws:{self._voice}" if self._voice else "doubao-ws"

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @property
    def channels(self) -> int:
        return 1

    def _headers(self) -> dict[str, str]:
        headers = {
            "X-Api-Resource-Id": self._resource_id,
            "X-Api-Connect-Id": str(uuid.uuid4()),
        }
        # One scheme, never both: sending both makes the service fall back to
        # legacy validation and reject a perfectly good API key.
        if self._api_key:
            headers["X-Api-Key"] = self._api_key
        else:
            headers["X-Api-App-Key"] = self._app_id
            headers["X-Api-Access-Key"] = self._access_token
        return headers

    def _session_payload(self, instruction: str, pitch: int) -> bytes:
        audio: dict[str, object] = {
            "format": "pcm",
            "sample_rate": SAMPLE_RATE,
            "speech_rate": _rate(self._speed),
        }
        params: dict[str, object] = {"audio_params": audio}
        if self._voice:
            params["speaker"] = self._voice
        if instruction:
            params["context_texts"] = [instruction]
        if pitch:
            params["post_process"] = {"pitch": max(-12, min(12, int(pitch)))}
        return json.dumps({"req_params": params}).encode()

    # -- connection ------------------------------------------------------
    async def _connect(self):
        if self._socket is not None and self._socket.state.name == "OPEN":
            return self._socket
        self._socket = await websockets.connect(
            self._endpoint,
            additional_headers=self._headers(),
            open_timeout=self._timeout_s,
            close_timeout=5,
            max_size=None,
            # Domestic endpoint; the machine's proxy is for reaching abroad.
            proxy=True if self._network == "system" else None,
        )
        await self._socket.send(client_event(Event.START_CONNECTION, b"{}"))
        opened = await self._expect(Event.CONNECTION_STARTED)
        logger.info("stream tts connection %s", opened.connect_id or "open")
        return self._socket

    async def _expect(self, event: Event) -> Frame:
        frame = await self._receive()
        if frame.event != event:
            raise DoubaoStreamTTSError(
                f"expected {event.name}, got {frame.event_name}: {_detail(frame)}"
            )
        return frame

    async def _receive(self) -> Frame:
        raw = await asyncio.wait_for(self._socket.recv(), self._timeout_s)
        if isinstance(raw, str):
            raise DoubaoStreamTTSError(f"expected a binary frame, got text: {raw[:200]}")
        frame = Frame.decode(raw)
        if frame.type is MsgType.ERROR or frame.event in (
            Event.CONNECTION_FAILED, Event.SESSION_FAILED
        ):
            raise DoubaoStreamTTSError(_detail(frame))
        return frame

    # -- synthesis -------------------------------------------------------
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
        """Whole sentence in, audio out. The degenerate case of stream_text."""
        async def one() -> AsyncIterator[str]:
            yield text

        async for chunk in self.stream_text(one(), instruction, pitch):
            yield chunk

    async def stream_text(
        self, chunks: AsyncIterator[str], instruction: str = "", pitch: int = 0
    ) -> AsyncIterator[bytes]:
        """Text as it arrives, audio as it is made.

        Text is pushed as soon as each piece exists; the session is only
        finished once the source is exhausted, so synthesis of the first
        clause overlaps the writing of the last.
        """
        async with self._lock:              # one session at a time per socket
            socket = await self._connect()
            session = uuid.uuid4().hex
            self._session = session
            emitted = 0
            finished = False
            try:
                await socket.send(client_event(
                    Event.START_SESSION, self._session_payload(instruction, pitch),
                    session,
                ))
                await self._expect(Event.SESSION_STARTED)

                pump = asyncio.ensure_future(
                    self._push(socket, chunks, session)
                )
                try:
                    while True:
                        frame = await self._receive()
                        if frame.event == Event.TTS_RESPONSE and frame.payload:
                            emitted += len(frame.payload)
                            yield frame.payload
                        elif frame.event == Event.SESSION_FINISHED:
                            finished = True
                            break
                finally:
                    if not pump.done():
                        pump.cancel()
                    try:
                        await pump
                    except (asyncio.CancelledError, Exception):
                        pass

                if not emitted:
                    raise DoubaoStreamTTSError(
                        "the session finished without producing any audio"
                    )
            except DoubaoStreamTTSError:
                raise
            except WebSocketException as exc:
                self._socket = None         # force a fresh connection next time
                raise DoubaoStreamTTSError(f"the connection failed: {exc}") from exc
            finally:
                self._session = None
                if not finished:
                    await self._abandon(socket, session)

    async def _push(self, socket, chunks: AsyncIterator[str], session: str) -> None:
        """Send each piece of text as it appears, then close the session."""
        sent = 0
        async for piece in chunks:
            if not piece:
                continue
            # The text has to be wrapped the same way the session's own
            # parameters are. Sent bare, the service accepts the request,
            # reports a sentence whose text is empty, and finishes the session
            # having produced no audio at all — no error anywhere.
            await socket.send(client_event(
                Event.TASK_REQUEST,
                json.dumps({"req_params": {"text": piece}}).encode(), session,
            ))
            sent += len(piece)
        if not sent:
            raise DoubaoStreamTTSError("there was no text to say")
        await socket.send(client_event(Event.FINISH_SESSION, b"{}", session))

    async def _abandon(self, socket, session: str) -> None:
        """Leave a half-read session without poisoning the next one.

        A consumer that stops iterating — an interruption, a timeout, an
        exception upstream — leaves the service still sending audio for a
        session nobody is reading. Those frames sit in the socket and the next
        utterance reads them as its own, which is how one abandoned stream
        turns into a broken one afterwards.

        So the session is cancelled and drained to its end. If that does not
        settle quickly the connection is dropped instead: reconnecting costs a
        handshake, and a socket in an unknown state costs correctness.
        """
        try:
            await socket.send(client_event(Event.CANCEL_SESSION, b"{}", session))
            deadline = asyncio.get_running_loop().time() + 2.0
            while asyncio.get_running_loop().time() < deadline:
                raw = await asyncio.wait_for(socket.recv(), self._timeout_s)
                frame = Frame.decode(raw)
                if frame.event in (
                    Event.SESSION_FINISHED, Event.SESSION_CANCELED,
                    Event.SESSION_FAILED,
                ):
                    return
        except Exception as exc:
            logger.info("dropping the connection after an abandoned session: %s", exc)
        else:
            logger.info("abandoned session did not settle in time; dropping")
        self._socket = None
        try:
            await socket.close()
        except Exception:
            pass

    async def cancel(self) -> bool:
        """Abandon the utterance being synthesised. Nothing triggers this yet.

        The trigger is buildable: measured, a person talking over the robot is
        recognised even at full playback volume. This is the protocol half of
        stopping, waiting for the half that notices.
        """
        session, socket = self._session, self._socket
        if session is None or socket is None:
            return False
        try:
            await socket.send(client_event(Event.CANCEL_SESSION, b"{}", session))
        except Exception as exc:
            logger.warning("could not cancel the session: %s", exc)
            return False
        return True

    async def aclose(self) -> None:
        socket, self._socket = self._socket, None
        if socket is None:
            return
        try:
            await socket.send(client_event(Event.FINISH_CONNECTION, b"{}"))
        except Exception:
            pass                            # closing anyway
        try:
            await socket.close()
        except Exception:
            pass


def _detail(frame: Frame) -> str:
    body = frame.payload.decode("utf-8", "replace")[:300] if frame.payload else ""
    code = f" (code {frame.error_code})" if frame.error_code else ""
    return f"{frame.event_name}{code}: {body}" if body else f"{frame.event_name}{code}"
