"""Volcano Engine's binary speech protocol, the event-carrying variant.

The same family as the ASR socket, with one addition that matters: a message
can carry an *event* number and a session id ahead of its payload, which is
how a single connection hosts a sequence of synthesis sessions.

    byte 0   version (4 bits) | header size in 4-byte units (4 bits)
    byte 1   message type (4) | flags (4)
    byte 2   serialization (4) | compression (4)
    byte 3   reserved
    ...      event (int32), session id (uint32 length + utf-8)  [flags & 0b100]
    ...      sequence (int32)                                   [flags & 0b011]
    ...      payload (uint32 length + bytes)

Two details are easy to get wrong and expensive to debug, because both shift
everything after them and turn the rest of the frame into noise:

*The connection-level events carry no session id.* StartConnection and its
replies are about the socket, not a session, so the field is absent rather
than empty — writing a zero length there is already wrong.

*Reads and writes order the optional fields differently.* Going out, the
event and session id come first; coming back, a sequence number or error code
does. Only one arrangement is ever on the wire at a time, because a message
carrying an event does not also carry a sequence, but the reader has to expect
them in the vendor's order rather than the mirror of the writer's.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

VERSION = 1
HEADER_SIZE_UNITS = 1          # 4 bytes


class MsgType(IntEnum):
    FULL_CLIENT = 0b0001
    AUDIO_ONLY_CLIENT = 0b0010
    FULL_SERVER = 0b1001
    AUDIO_ONLY_SERVER = 0b1011
    FRONTEND_SERVER = 0b1100
    ERROR = 0b1111


class Flags(IntEnum):
    NO_SEQUENCE = 0b0000
    POSITIVE_SEQUENCE = 0b0001
    LAST_NO_SEQUENCE = 0b0010
    NEGATIVE_SEQUENCE = 0b0011
    WITH_EVENT = 0b0100


class Serialization(IntEnum):
    RAW = 0b0000
    JSON = 0b0001


class Compression(IntEnum):
    NONE = 0b0000
    GZIP = 0b0001


class Event(IntEnum):
    NONE = 0

    START_CONNECTION = 1
    FINISH_CONNECTION = 2

    CONNECTION_STARTED = 50
    CONNECTION_FAILED = 51
    CONNECTION_FINISHED = 52

    START_SESSION = 100
    CANCEL_SESSION = 101
    FINISH_SESSION = 102

    SESSION_STARTED = 150
    SESSION_CANCELED = 151
    SESSION_FINISHED = 152
    SESSION_FAILED = 153
    USAGE_RESPONSE = 154

    TASK_REQUEST = 200

    TTS_SENTENCE_START = 350
    TTS_SENTENCE_END = 351
    TTS_RESPONSE = 352
    TTS_ENDED = 359
    TTS_SUBTITLE = 364


#: Events about the socket rather than a session. These carry no session id.
_CONNECTION_EVENTS = frozenset({
    Event.START_CONNECTION, Event.FINISH_CONNECTION,
    Event.CONNECTION_STARTED, Event.CONNECTION_FAILED, Event.CONNECTION_FINISHED,
})

#: Replies about the socket carry a connect id where a session id would be.
_CONNECT_ID_EVENTS = frozenset({
    Event.CONNECTION_STARTED, Event.CONNECTION_FAILED, Event.CONNECTION_FINISHED,
})

_SEQUENCED = frozenset({Flags.POSITIVE_SEQUENCE, Flags.NEGATIVE_SEQUENCE})


@dataclass(slots=True)
class Frame:
    type: MsgType = MsgType.FULL_CLIENT
    flags: Flags = Flags.WITH_EVENT
    serialization: Serialization = Serialization.JSON
    compression: Compression = Compression.NONE
    event: int = Event.NONE
    session_id: str = ""
    connect_id: str = ""
    sequence: int = 0
    error_code: int = 0
    payload: bytes = b""

    def encode(self) -> bytes:
        out = bytearray([
            (VERSION << 4) | HEADER_SIZE_UNITS,
            (self.type << 4) | self.flags,
            (self.serialization << 4) | self.compression,
            0,
        ])
        if self.flags == Flags.WITH_EVENT:
            out += struct.pack(">i", int(self.event))
            if self.event not in _CONNECTION_EVENTS:
                encoded = self.session_id.encode()
                out += struct.pack(">I", len(encoded)) + encoded
        elif self.flags in _SEQUENCED:
            out += struct.pack(">i", self.sequence)
        out += struct.pack(">I", len(self.payload)) + self.payload
        return bytes(out)

    @classmethod
    def decode(cls, data: bytes) -> Frame:
        if len(data) < 4:
            raise ValueError(f"frame is {len(data)} bytes; the header alone is 4")

        header_units = data[0] & 0b1111
        frame = cls(
            type=MsgType(data[1] >> 4),
            flags=Flags(data[1] & 0b1111),
            serialization=Serialization(data[2] >> 4),
            compression=Compression(data[2] & 0b1111),
        )
        offset = 4 * max(header_units, 1)

        def take(n: int) -> bytes:
            nonlocal offset
            chunk = data[offset:offset + n]
            if len(chunk) != n:
                raise ValueError(
                    f"frame ended early: wanted {n} bytes at offset {offset}, "
                    f"got {len(chunk)} (total {len(data)})"
                )
            offset += n
            return chunk

        if frame.type is MsgType.ERROR:
            frame.error_code = struct.unpack(">I", take(4))[0]
        elif frame.flags in _SEQUENCED:
            frame.sequence = struct.unpack(">i", take(4))[0]

        if frame.flags == Flags.WITH_EVENT:
            frame.event = struct.unpack(">i", take(4))[0]
            if frame.event not in _CONNECTION_EVENTS:
                size = struct.unpack(">I", take(4))[0]
                frame.session_id = take(size).decode() if size else ""
            if frame.event in _CONNECT_ID_EVENTS:
                size = struct.unpack(">I", take(4))[0]
                frame.connect_id = take(size).decode() if size else ""

        size = struct.unpack(">I", take(4))[0]
        frame.payload = take(size) if size else b""
        return frame

    @property
    def event_name(self) -> str:
        try:
            return Event(self.event).name
        except ValueError:
            return f"EVENT_{self.event}"


def client_event(event: Event, payload: bytes, session_id: str = "") -> bytes:
    """One outgoing control frame. Everything the client sends is this shape."""
    return Frame(
        type=MsgType.FULL_CLIENT, flags=Flags.WITH_EVENT,
        event=event, session_id=session_id, payload=payload,
    ).encode()
