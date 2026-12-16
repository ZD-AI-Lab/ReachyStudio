"""Answers spoken while they are still being written.

The reply used to be one JSON object, and nothing in a JSON object can be said
until it closes. Streamed, the answer comes in two parts instead: a first line
with what the body needs — emotion, gestures, whether this is goodbye — and
then the sentence as plain text, which is said a sentence at a time as the
model writes it.

Measured on 2026-09-14 before building it, with the shipped persona and tools:
DeepSeek kept the two-part format 12/12, Doubao 9/12. So a reply that ignores
the format is ordinary rather than exceptional, and everything here is written
for the model that does something else:

* **Prose from the first character** — spoken as it is, in a neutral voice.
* **The old one-object reply** — its "text" is spoken; nothing is lost but the
  head start.
* **An object appended after the sentence** — held back and dropped, never
  read aloud. Braces coming out of the speaker were the first bug the JSON
  format ever had, and streaming must not bring it back.

Two pieces, both pure so they can be tested without a model or a speaker:
`HeadReader` decides where the first line ends; `Sentences` cuts the rest into
pieces worth sending to a synthesiser.
"""

from __future__ import annotations

import json
import re

from .actions import clean
from .base import Reply

#: Prose that does not start with an object is decided on after this many
#: characters or the end of its first sentence. Not at once: a model that
#: writes "好的，" and then calls a tool would otherwise have its sentence
#: spoken and its tool dropped — "光说好啊我唱而不调工具" all over again.
PROSE_DECIDE_CHARS = 20

#: An object that has not closed after this much is not a header.
MAX_HEAD_CHARS = 600

_ENDS = "。！？!?；;…\n"
#: Characters that belong to the sentence they follow.
_CLOSERS = "。！？!?；;…”’」』）)》】\"'"
_SOFT = "，,、：:"
_SILENT = set(_CLOSERS + _SOFT + " \t\r\n-—～~·*#`")


def speakable(text: str) -> bool:
    """Does this contain anything a voice would actually say?"""
    return any(ch not in _SILENT for ch in text)


#: A tool call announced in prose by a model that was handed the tools as
#: functions and used the answer instead. Measured 2026-09-18 on the DGX
#: Spark: qwen3.8:27b answered "帮我唱首歌吧" with "[调用工具 reachy_sing]:" and
#: nothing else — square brackets, where the brace filter does not reach, so
#: the machinery was read aloud and the song never played.
_PROSE_CALL = re.compile(
    r"[\[【]\s*(?:调用|call)?\s*(?:工具|tool|function)[\s:：]*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*[\]】][:：]?",
    re.I,
)

#: How an announcement can begin. An unclosed bracket followed by any prefix
#: of one of these is held back until the rest of it arrives — the deltas
#: arrive a few characters at a time, and "[调用" on its own must not be said.
_OPENERS = ("调用工具", "调用", "工具", "call", "tool", "function")


def tool_in_prose(text: str, known) -> str | None:
    """The tool a model named in prose instead of calling, if we have it.

    Only a name the loop can actually run counts. An announcement for
    something unknown is still not speech — `without_prose_call` takes it out
    either way — but inventing a call from it would run the wrong thing.
    """
    known = set(known or ())
    for match in _PROSE_CALL.finditer(text):
        if match.group(1) in known:
            return match.group(1)
    return None


def without_prose_call(text: str) -> str:
    """The same text with any announcement removed, so it is never spoken."""
    return _PROSE_CALL.sub("", text)


def prose_call_pending(text: str) -> bool:
    """True while an announcement may still be arriving, one piece at a time.

    Only an unclosed bracket whose contents so far could still grow into one
    holds speech back. 「【重要】今天很热」 is punctuation and goes straight out.
    """
    start = max(text.rfind("["), text.rfind("【"))
    if start < 0:
        return False
    tail = text[start + 1:]
    if "]" in tail or "】" in tail:
        return False
    body = tail.strip().lower()
    if not body:
        return True
    return any(word.startswith(body) or body.startswith(word) for word in _OPENERS)


def header_line(emotion: str, actions: list[str], farewell: bool = False,
                *, compact: bool = False) -> str:
    """The first line, as the model is asked to write it and as history replays it."""
    fields = {"emotion": emotion or "neutral"}
    if actions or not compact:
        fields["actions"] = list(actions or [])
    if farewell or not compact:
        fields["farewell"] = bool(farewell)
    return json.dumps(fields, ensure_ascii=False,
                      separators=(",", ":") if compact else None)


class _Braces:
    """Passes text through, minus anything inside {...} and ``` fences.

    String-aware for the same reason `direct._objects` is: a brace inside a
    quoted string does not close anything.
    """

    def __init__(self) -> None:
        self._depth = 0
        self._in_string = False
        self._escaped = False
        self._ticks = 0

    def feed(self, text: str) -> str:
        out = []
        for ch in text:
            if self._depth:
                if self._in_string:
                    if self._escaped:
                        self._escaped = False
                    elif ch == "\\":
                        self._escaped = True
                    elif ch == '"':
                        self._in_string = False
                elif ch == '"':
                    self._in_string = True
                elif ch == "{":
                    self._depth += 1
                elif ch == "}":
                    self._depth -= 1
                continue
            if ch == "{":
                self._depth = 1
                continue
            if ch == "`":
                self._ticks += 1
                continue
            if self._ticks:
                # A fence's language tag ("```json") is not speech either.
                if self._ticks >= 3 and ch.isalpha():
                    continue
                if self._ticks < 3:
                    out.append("`" * self._ticks)
                self._ticks = 0
            out.append(ch)
        return "".join(out)


class HeadReader:
    """Finds where the first line of a streamed answer ends.

    `feed` returns None while it cannot tell yet, and from the moment it can,
    the speakable text past the header — possibly empty — for this piece and
    every later one. `head` is set at the same moment.
    """

    def __init__(self) -> None:
        self._buffer = ""
        self._braces = _Braces()
        self.head: Reply | None = None
        #: The model ignored the format: no first line, all of it is speech.
        self.prose = False

    @property
    def decided(self) -> bool:
        return self.head is not None

    def feed(self, piece: str) -> str | None:
        if self.head is not None:
            return self._braces.feed(piece)
        self._buffer += piece
        return self._try(final=False)

    def finish(self) -> str:
        """The stream ended. Whatever is still undecided is decided now."""
        if self.head is not None:
            return ""
        return self._try(final=True) or ""

    # -----------------------------------------------------------------------
    def _try(self, *, final: bool) -> str | None:
        text = self._buffer.lstrip()
        if text.startswith("```"):
            newline = text.find("\n")
            if newline < 0:
                return self._undecided(final, text)
            text = text[newline + 1:].lstrip()
        if not text:
            return self._undecided(final, text)

        if not text.startswith("{"):
            if not final and len(text) < PROSE_DECIDE_CHARS and \
                    not any(ch in _ENDS for ch in text):
                return None
            self.prose = True
            return self._decide(Reply(), text)

        from .direct import _objects, parse

        whole = next(_objects(text), None)
        if whole is None:
            if final or len(text) > MAX_HEAD_CHARS:
                # A header that never closed. What `parse` salvages from a
                # truncated object is better than reading the braces out.
                reply = parse(text)
                self.prose = True
                return self._decide(Reply(emotion=reply.emotion), reply.text)
            return None
        rest = text[text.index(whole) + len(whole):]
        try:
            found = json.loads(whole)
        except json.JSONDecodeError:
            found = None
        if not isinstance(found, dict):
            return self._decide(Reply(), rest)
        head = Reply(
            emotion=str(found.get("emotion") or "neutral").strip().lower(),
            actions=clean(found.get("actions") if isinstance(found.get("actions"), list) else []),
            farewell=bool(found.get("farewell")),
        )
        if "text" in found:
            # The one-object reply, out of habit. Its sentence is in it.
            said = str(found.get("text") or "").strip()
            return self._decide(head, said + ("\n" if said else "") + rest)
        return self._decide(head, rest)

    def _decide(self, head: Reply, rest: str) -> str:
        self.head = head
        self._buffer = ""
        return self._braces.feed(rest.lstrip("\n"))

    def _undecided(self, final: bool, text: str) -> str | None:
        if final:
            return self._decide(Reply(), text)
        return None


class Sentences:
    """Cuts streamed text into pieces worth synthesising one at a time.

    Whole sentences rather than clauses. A voice reads a sentence with the
    rise and fall of a sentence; handed "北京今天晴，" on its own it ends the
    clause as if the sentence were over. Waiting for the full stop costs the
    time the model takes to write a dozen characters, a few hundred
    milliseconds, which is cheaper than a robot that sounds like it is reading
    a list. A clause break is used only when a sentence runs long without one.
    """

    def __init__(self, *, long_after: int = 40) -> None:
        self._long_after = long_after
        self._buffer = ""

    def feed(self, piece: str) -> list[str]:
        self._buffer += piece
        out: list[str] = []
        while True:
            cut = self._cut()
            if cut is None:
                return out
            sentence, self._buffer = self._buffer[:cut], self._buffer[cut:]
            if speakable(sentence):
                out.append(sentence.strip())
            elif out:
                out[-1] += sentence.strip()

    def flush(self) -> list[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if speakable(rest) else []

    def _cut(self) -> int | None:
        text = self._buffer
        for i, ch in enumerate(text):
            if ch in _ENDS or (ch == "." and i + 1 < len(text) and text[i + 1] in " \n"
                               and i > 0 and not text[i - 1].isdigit()):
                end = i + 1
                while end < len(text) and text[end] in _CLOSERS:
                    end += 1
                if end == len(text):
                    # "？" might be followed by "！" or a closing quote that has
                    # not arrived yet. One more piece settles it.
                    return None
                return end
            if ch in _SOFT and i >= self._long_after:
                return i + 1
        return None


_SPACES = re.compile(r"[ \t]+")


def tidy(text: str) -> str:
    """The sentence as history keeps it: one line, no doubled spaces."""
    return _SPACES.sub(" ", " ".join(part.strip() for part in text.splitlines())).strip()


async def sentences_of(pieces):
    """The sentences in a stream of text pieces, each yielded once it is whole.

    Closes the stream underneath when it is closed itself, so an interrupted
    answer stops the model writing it rather than leaving the request open.
    """
    splitter = Sentences()
    try:
        async for piece in pieces:
            for sentence in splitter.feed(piece):
                yield sentence
        for sentence in splitter.flush():
            yield sentence
    finally:
        closing = getattr(pieces, "aclose", None)
        if closing is not None:
            await closing()
