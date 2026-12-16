"""The music library's index.

The audio itself is a file; this table is what the robot searches. Every
track carries an emotion because that is how a track will eventually be
chosen — "play something cheerful" rather than "play track 3" — and tagging
on the way in costs nothing, while tagging afterwards means listening to
everything again.

The emotion vocabulary is deliberately the expression names the robot already
performs. A second, parallel set of moods would mean the agent asking for
"开心" and the library not knowing the word.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from .db import SettingsStore

logger = logging.getLogger("reachy_claw.store.music")


#: A greeting and a yawn are things the robot does, not moods a song has.
#: The expression presets keep them; the library does not.
_NOT_MOODS = frozenset({"greet", "sleepy"})

SONG = "song"       # the robot appears to be singing it
BGM = "bgm"         # it is just music playing


@dataclass(frozen=True, slots=True)
class Track:
    id: str
    title: str
    emotion: str
    kind: str
    seconds: float
    source: str
    added_at: float
    #: Which voice sang it. Empty means any voice may: an instrumental, or a
    #: recording nobody has to match. See core.config.VoiceConfig.
    voice: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id, "title": self.title, "emotion": self.emotion,
            "kind": self.kind, "seconds": round(self.seconds, 1),
            "source": self.source, "voice": self.voice,
        }


def emotions() -> tuple[str, ...]:
    """The moods a track can carry.

    The expressions the robot performs, minus the two that are not moods.
    Sharing the vocabulary is the point: the agent asking for 开心 and the
    library have to be using one word, not two.
    """
    from ..motion.presets import AGENT_MOTIONS, PRESETS, Category

    return tuple(
        name for name in AGENT_MOTIONS
        if PRESETS[name].category is Category.EXPRESSION
        and name not in _NOT_MOODS
    )


def kinds() -> tuple[tuple[str, str], ...]:
    """Singing and background music are two different requests.

    "唱首歌" and "放点音乐" want different tracks and different behaviour —
    the robot announces one and not the other. Recording which is which on
    the way in costs nothing; deciding afterwards means listening again.
    """
    return ((SONG, "歌曲（它自己唱的）"), (BGM, "背景音乐"))


class MusicLibrary:
    def __init__(self, store: SettingsStore) -> None:
        self._store = store

    def add(self, *, title: str, emotion: str, seconds: float, source: str,
            kind: str = SONG, voice: str = "") -> Track:
        track = Track(
            id=uuid.uuid4().hex[:12], title=title.strip() or source or "未命名",
            emotion=emotion, kind=kind, seconds=seconds, source=source,
            added_at=time.time(), voice=voice,
        )
        with self._store.lock:
            self._store.connection.execute(
                "INSERT INTO music (id, title, emotion, kind, seconds, source,"
                " added_at, voice) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (track.id, track.title, track.emotion, track.kind, track.seconds,
                 track.source, track.added_at, track.voice),
            )
            self._store.connection.commit()
        logger.info(
            "added %s %s (%s, %.1fs)", track.kind, track.title, track.emotion, seconds
        )
        return track

    def all(self) -> list[Track]:
        return self._select("SELECT * FROM music ORDER BY added_at DESC", ())

    def choose(self, *, emotion: str = "", kind: str = "",
               voice: str = "") -> list[Track]:
        """Everything matching, for the caller to pick from at random.

        `voice` asks for what that voice may sing: its own songs and the ones
        tagged with no voice at all. It is not an equality filter — a song
        nobody claimed is singable by whoever is speaking.
        """
        where, args = [], []
        if emotion:
            where.append("emotion = ?"); args.append(emotion)
        if kind:
            where.append("kind = ?"); args.append(kind)
        if voice:
            where.append("(voice = ? OR voice = '')"); args.append(voice)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        return self._select(
            f"SELECT * FROM music{clause} ORDER BY added_at DESC", tuple(args)
        )

    def by_emotion(self, emotion: str) -> list[Track]:
        return self.choose(emotion=emotion)

    def get(self, track_id: str) -> Track | None:
        found = self._select("SELECT * FROM music WHERE id = ?", (track_id,))
        return found[0] if found else None

    def remove(self, track_id: str) -> bool:
        with self._store.lock:
            cursor = self._store.connection.execute(
                "DELETE FROM music WHERE id = ?", (track_id,)
            )
            self._store.connection.commit()
        return cursor.rowcount > 0

    def _select(self, sql: str, args: tuple) -> list[Track]:
        with self._store.lock:
            rows = self._store.connection.execute(sql, args).fetchall()
        return [
            Track(r["id"], r["title"], r["emotion"], r["kind"], r["seconds"],
                  r["source"], r["added_at"], r["voice"])
            for r in rows
        ]
