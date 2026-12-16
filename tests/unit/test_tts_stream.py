"""The bidirectional synthesis socket: framing, session lifecycle, failures."""

import asyncio
import json

import pytest

from reachy_claw.audio.tts.doubao_ws import DoubaoStreamTTS, DoubaoStreamTTSError
from reachy_claw.audio.tts.framing import (
    Compression, Event, Flags, Frame, MsgType, Serialization, client_event,
)


# -- framing ------------------------------------------------------------

def test_a_frame_survives_a_round_trip():
    out = Frame(
        type=MsgType.FULL_CLIENT, flags=Flags.WITH_EVENT,
        event=Event.START_SESSION, session_id="abc", payload=b'{"x":1}',
    )
    back = Frame.decode(out.encode())
    assert back.event == Event.START_SESSION
    assert back.session_id == "abc"
    assert back.payload == b'{"x":1}'
    assert back.serialization is Serialization.JSON
    assert back.compression is Compression.NONE


def test_connection_events_carry_no_session_id():
    """The field is absent, not empty. Writing a zero length there is already
    wrong, and every byte after it lands in the wrong place."""
    encoded = client_event(Event.START_CONNECTION, b"{}")
    # 4 header + 4 event + 4 payload length + 2 payload, and nothing else.
    assert len(encoded) == 4 + 4 + 4 + 2
    assert Frame.decode(encoded).payload == b"{}"


def test_a_session_event_does_carry_one():
    encoded = client_event(Event.TASK_REQUEST, b"{}", "s")
    assert len(encoded) == 4 + 4 + (4 + 1) + 4 + 2


def test_a_connection_reply_carries_a_connect_id_instead():
    frame = Frame(
        type=MsgType.FULL_SERVER, flags=Flags.WITH_EVENT,
        event=Event.CONNECTION_STARTED, connect_id="conn-7", payload=b"{}",
    )
    # Encoding writes no ids for a connection event; decoding a real server
    # frame has to read the connect id the server does send.
    raw = bytearray(frame.encode())
    body = b"conn-7"
    raw[8:8] = len(body).to_bytes(4, "big") + body
    back = Frame.decode(bytes(raw))
    assert back.connect_id == "conn-7"
    assert back.session_id == ""


def test_a_truncated_frame_says_where_it_ran_out():
    good = client_event(Event.TASK_REQUEST, b'{"text":"hello"}', "s")
    with pytest.raises(ValueError) as exc:
        Frame.decode(good[:-4])
    assert "ended early" in str(exc.value)


def test_a_header_shorter_than_a_header_is_rejected():
    with pytest.raises(ValueError):
        Frame.decode(b"\x11\x14")


# -- session lifecycle ---------------------------------------------------

class _Socket:
    """A stand-in that answers the protocol the way the service does."""

    def __init__(self, *, audio=(b"\x01\x02", b"\x03\x04"), fail=None):
        self.state = type("S", (), {"name": "OPEN"})()
        self.sent: list[Frame] = []
        self._audio = list(audio)
        self._fail = fail
        self._queue: list[bytes] = []
        self.closed = False

    async def send(self, data: bytes) -> None:
        frame = Frame.decode(data)
        self.sent.append(frame)
        if frame.event == Event.START_CONNECTION:
            self._reply(Event.CONNECTION_STARTED, b"{}")
        elif frame.event == Event.START_SESSION:
            if self._fail:
                self._reply(Event.SESSION_FAILED, self._fail, frame.session_id)
            else:
                self._reply(Event.SESSION_STARTED, b"{}", frame.session_id)
        elif frame.event == Event.CANCEL_SESSION:
            self._queue.clear()
            self._reply(Event.SESSION_CANCELED, b"{}", frame.session_id)
        elif frame.event == Event.FINISH_SESSION:
            for chunk in self._audio:
                self._reply(Event.TTS_RESPONSE, chunk, frame.session_id,
                            MsgType.AUDIO_ONLY_SERVER)
            self._reply(Event.SESSION_FINISHED, b"{}", frame.session_id)

    def _reply(self, event, payload, session="", kind=MsgType.FULL_SERVER):
        self._queue.append(Frame(
            type=kind, flags=Flags.WITH_EVENT, event=event,
            session_id=session, payload=payload,
        ).encode())

    async def recv(self) -> bytes:
        while not self._queue:
            await asyncio.sleep(0)
        return self._queue.pop(0)

    async def close(self) -> None:
        self.closed = True


def _provider(socket) -> DoubaoStreamTTS:
    tts = DoubaoStreamTTS("k", voice="v")
    tts._socket = socket
    return tts


@pytest.mark.asyncio
async def test_text_is_pushed_before_the_session_is_closed():
    """The whole point: synthesis of the first clause overlaps the writing of
    the last, so the session cannot be finished until the text runs out."""
    socket = _Socket()
    tts = _provider(socket)

    async def pieces():
        yield "第一句，"
        yield "第二句。"

    audio = b"".join([chunk async for chunk in tts.stream_text(pieces())])
    assert audio == b"\x01\x02\x03\x04"

    events = [f.event for f in socket.sent]
    assert events == [
        Event.START_SESSION, Event.TASK_REQUEST, Event.TASK_REQUEST,
        Event.FINISH_SESSION,
    ]
    said = [json.loads(f.payload)["req_params"]["text"] for f in socket.sent
            if f.event == Event.TASK_REQUEST]
    assert said == ["第一句，", "第二句。"]


@pytest.mark.asyncio
async def test_the_text_is_wrapped_the_way_the_session_parameters_are():
    """Found against the live service. Sent bare, the request is accepted, the
    sentence comes back with an empty text, and the session finishes having
    produced no audio — with no error reported anywhere."""
    socket = _Socket()

    async def pieces():
        yield "你好"

    async for _ in _provider(socket).stream_text(pieces()):
        pass

    push = next(f for f in socket.sent if f.event == Event.TASK_REQUEST)
    body = json.loads(push.payload)
    assert "text" not in body, "bare text is silently ignored"
    assert body["req_params"]["text"] == "你好"


@pytest.mark.asyncio
async def test_one_session_id_is_used_throughout():
    socket = _Socket()

    async def pieces():
        yield "你好"

    async for _ in _provider(socket).stream_text(pieces()):
        pass
    ids = {f.session_id for f in socket.sent if f.event != Event.START_CONNECTION}
    assert len(ids) == 1 and ids != {""}


@pytest.mark.asyncio
async def test_the_direction_and_pitch_go_in_the_session_not_each_push():
    """They describe the utterance, so repeating them per chunk would be
    asking the vendor to change its mind mid-sentence."""
    socket = _Socket()
    tts = _provider(socket)

    async def pieces():
        yield "一"
        yield "二"

    async for _ in tts.stream_text(pieces(), "[#用低落的语气说]", -4):
        pass

    start = next(f for f in socket.sent if f.event == Event.START_SESSION)
    params = json.loads(start.payload)["req_params"]
    assert params["context_texts"] == ["[#用低落的语气说]"]
    assert params["post_process"] == {"pitch": -4}
    assert params["audio_params"]["format"] == "pcm"

    for push in (f for f in socket.sent if f.event == Event.TASK_REQUEST):
        assert set(json.loads(push.payload)["req_params"]) == {"text"}


@pytest.mark.asyncio
async def test_a_session_that_makes_no_audio_is_a_failure():
    """Silence reaching the speaker looks like a broken robot, not a bad
    request, so it has to be reported as what it is."""
    socket = _Socket(audio=())

    async def pieces():
        yield "你好"

    with pytest.raises(DoubaoStreamTTSError) as exc:
        async for _ in _provider(socket).stream_text(pieces()):
            pass
    assert "without producing any audio" in str(exc.value)


@pytest.mark.asyncio
async def test_a_rejected_session_carries_the_vendor_message():
    socket = _Socket(fail=b'{"error":"speaker not enabled"}')

    async def pieces():
        yield "你好"

    with pytest.raises(DoubaoStreamTTSError) as exc:
        async for _ in _provider(socket).stream_text(pieces()):
            pass
    assert "speaker not enabled" in str(exc.value)


@pytest.mark.asyncio
async def test_cancel_is_harmless_with_nothing_in_flight():
    assert await DoubaoStreamTTS("k").cancel() is False


def test_a_cloned_voice_needs_its_own_resource():
    """Not interchangeable: a cloned speaker on the public resource is
    rejected, and the error talks about the speaker rather than the resource."""
    from reachy_claw.audio.tts.doubao_ws import CLONED_RESOURCE_ID, RESOURCE_ID

    assert RESOURCE_ID != CLONED_RESOURCE_ID
    tts = DoubaoStreamTTS("k", resource_id=CLONED_RESOURCE_ID)
    assert tts._headers()["X-Api-Resource-Id"] == CLONED_RESOURCE_ID


def test_only_one_auth_scheme_is_sent():
    both = DoubaoStreamTTS("key", app_id="a", access_token="t")
    assert "X-Api-Key" in both._headers()
    assert "X-Api-App-Key" not in both._headers()


@pytest.mark.asyncio
async def test_abandoning_a_stream_does_not_poison_the_next_one():
    """Found against the live service. A consumer that stops iterating leaves
    the service still sending audio nobody reads; those frames sit in the
    socket and the next utterance reads them as its own — the second call
    failed with 'expected SESSION_STARTED, got TTS_RESPONSE'."""
    socket = _Socket()
    tts = _provider(socket)

    async def pieces():
        yield "第一次"

    stream = tts.stream_text(pieces())
    await stream.__anext__()                 # take one chunk, then walk away
    await stream.aclose()

    cancelled = [f for f in socket.sent if f.event == Event.CANCEL_SESSION]
    assert cancelled, "the session it stopped reading has to be told"

    socket.sent.clear()

    async def more():
        yield "第二次"

    audio = b"".join([chunk async for chunk in tts.stream_text(more())])
    assert audio == b"\x01\x02\x03\x04", "the next utterance is unaffected"


def test_the_speaking_rate_is_sent_as_the_integer_the_vendor_accepts():
    """The setting that had never done anything, and would have broken speech.

    `speech_rate` is an integer and rejects anything else — 0.8 fails the
    whole request with "cannot unmarshal number 0.8 into Go struct field". The
    ratio this project stored was passed straight through: 1.0 worked only
    because Go accepts an integral float, and meant 1, which is normal speed.
    Anything a person would actually set from the page would have stopped the
    robot speaking altogether.
    """
    import json

    from reachy_claw.audio.tts.doubao import DoubaoTTS, _rate

    # Measured against the endpoint: audio length against rate.
    assert _rate(1.0) == 0
    assert _rate(0.8) == -20      # 1.20x the audio
    assert _rate(0.5) == -50      # 2.00x
    assert _rate(1.5) == 50       # 0.67x
    assert _rate(9.0) == 100 and _rate(0.01) == -50, "and it is clamped"

    tts = DoubaoTTS("k", speed=0.8)
    payload = tts._payload("你好")
    rate = payload["req_params"]["audio_params"]["speech_rate"]
    assert isinstance(rate, int) and not isinstance(rate, bool), (
        f"a float here fails the whole request; got {rate!r}"
    )
    assert rate == -20
    json.dumps(payload)      # and it has to survive serialisation as one
