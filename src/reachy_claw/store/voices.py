"""The voices this robot can be, and the recordings they are cloned from.

A local voice is not a setting, it is a recording plus what that recording
says. Zero-shot cloning needs both: the audio to copy the person from, and the
transcript to line the sounds up against. A page that asks only for the file
gets a voice that mumbles, which is the failure this table exists to make
impossible — `said` is not optional.

Kept beside the songs, in the same shape and for the same reasons: the audio
is a file because a WAV does not belong in a database whose promise is "copy
this one file and the machine is configured", and the row is what the console
lists.

A voice is also what binds the library together. Songs carry the voice that
sang them, and only the current voice's songs are ever played — so changing
voices is not a preference, it changes what the robot can sing. See
`core.config.VoiceConfig`.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from .db import SettingsStore

logger = logging.getLogger("reachy_claw.store.voices")

#: Long enough to carry a person's timbre, short enough that the services
#: accept it — Fish refuses past 15s, and CosyVoice's own examples are 3-10s.
#: Below this the clone is measurably thinner; the console says so rather than
#: letting somebody wonder why their voice came out wrong.
MIN_SECONDS = 3.0
MAX_SECONDS = 15.0
FAST_REFERENCE_SECONDS = 3.5


@dataclass(frozen=True, slots=True)
class Voice:
    id: str
    name: str
    #: What the recording says, word for word. Cloning needs it.
    said: str
    seconds: float
    source: str
    added_at: float
    #: Zero keeps the complete acoustic context. 3.5 opts into the faster
    #: flow reference; the source recording and full speaker identity remain.
    reference_seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {"id": self.id, "name": self.name, "said": self.said,
                "seconds": round(self.seconds, 1), "source": self.source,
                "reference_seconds": self.reference_seconds}


class VoiceLibrary:
    """The index. The recordings themselves live beside the songs."""

    def __init__(self, store: SettingsStore) -> None:
        self._store = store

    def add(self, *, name: str, said: str, seconds: float,
            source: str = "") -> Voice:
        voice = Voice(
            id=uuid.uuid4().hex[:12], name=name.strip() or source or "未命名",
            said=said.strip(), seconds=seconds, source=source,
            added_at=time.time(),
        )
        with self._store.lock:
            self._store.connection.execute(
                "INSERT INTO voices (id, name, said, seconds, source, added_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (voice.id, voice.name, voice.said, voice.seconds, voice.source,
                 voice.added_at),
            )
            self._store.connection.commit()
        logger.info("added voice (%.1fs)", seconds)
        return voice

    def _select(self, sql: str, args: tuple) -> list[Voice]:
        with self._store.lock:
            rows = self._store.connection.execute(sql, args).fetchall()
        return [Voice(id=row["id"], name=row["name"], said=row["said"],
                      seconds=row["seconds"], source=row["source"],
                      added_at=row["added_at"],
                      reference_seconds=row["reference_seconds"]) for row in rows]

    def set_reference_seconds(self, voice_id: str, seconds: float) -> Voice | None:
        if seconds not in (0.0, FAST_REFERENCE_SECONDS):
            raise ValueError("reference mode must be full or fast")
        with self._store.lock:
            self._store.connection.execute(
                "UPDATE voices SET reference_seconds = ? WHERE id = ?", (seconds, voice_id))
        return self.get(voice_id)

    def all(self) -> list[Voice]:
        return self._select("SELECT * FROM voices ORDER BY added_at DESC", ())

    def get(self, voice_id: str) -> Voice | None:
        found = self._select("SELECT * FROM voices WHERE id = ?", (voice_id,))
        return found[0] if found else None

    def remove(self, voice_id: str) -> bool:
        with self._store.lock:
            cursor = self._store.connection.execute(
                "DELETE FROM voices WHERE id = ?", (voice_id,)
            )
            self._store.connection.commit()
        return cursor.rowcount > 0
