"""Configuration storage.

The Bridge is developed on one machine and moved to others, so the whole
configuration has to travel as a single file: copy ``reachy-claw.db`` and the
new machine is configured. That rules out scattering state across a YAML file,
a dotenv and a keychain.

Two rules follow from the same portability goal:

* **An old database must work with a newer build.** Settings are stored as
  ``section.key`` overrides on top of the dataclasses in ``core.config``, which
  remain the definition of what exists. Adding a field needs no migration;
  removing one leaves a row this module reports rather than silently ignores.
* **Nothing is silently dropped.** A key nobody recognises is surfaced. The
  worst configuration bug is the one where the user believes a setting applied.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .private import prepare_database

logger = logging.getLogger("reachy_claw.store")

DEFAULT_DB_NAME = "reachy-claw.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,          -- JSON encoded
    secret     INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS music (
    id         TEXT PRIMARY KEY,       -- also the audio file's name
    title      TEXT NOT NULL,
    emotion    TEXT NOT NULL,          -- one of motion.presets' expressions
    kind       TEXT NOT NULL DEFAULT 'song',   -- 'song' or 'bgm'
    seconds    REAL NOT NULL,
    source     TEXT NOT NULL DEFAULT '',   -- the uploaded file's name
    added_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS music_by_emotion ON music (emotion);
CREATE TABLE IF NOT EXISTS voices (
    id         TEXT PRIMARY KEY,       -- also the reference recording's name
    name       TEXT NOT NULL,          -- what a person calls this voice
    said       TEXT NOT NULL,          -- what the recording says, word for word
    seconds    REAL NOT NULL,
    source     TEXT NOT NULL DEFAULT '',   -- the uploaded file's name
    added_at   REAL NOT NULL,
    reference_seconds REAL NOT NULL DEFAULT 0
);
"""

#: Bumped only for changes this module cannot handle by itself. Adding or
#: removing settings is not such a change.
SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Setting:
    key: str
    value: Any
    secret: bool
    updated_at: float


class SettingsStore:
    """A key/value store for ``section.key`` configuration overrides."""

    def __init__(self, path: str | Path = DEFAULT_DB_NAME) -> None:
        self.path = Path(path)
        prepare_database(self.path)
        # The web server and the robot controller live in the same process but
        # not always on the same thread, so the connection is shared and every
        # access is serialised behind a lock rather than opened per thread.
        self._connection = sqlite3.connect(
            self.path, isolation_level=None, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        #: Columns this build added to an older file. Reported by the CLI.
        self.migrations: list[str] = []
        with self._lock:
            self._connection.executescript(_SCHEMA)
            self._connection.commit()
        self._ensure_version()
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Bring an older file up to date without a migration file.

        The same promise the settings table makes: a database written by an
        older build keeps working. A column added here is one this module can
        fill with its own default, so there is nothing for the user to do.
        """
        wanted = {
            "voices": {
                "reference_seconds": "REAL NOT NULL DEFAULT 0",
            },
            "music": {
                "kind": "TEXT NOT NULL DEFAULT 'song'",
                # Empty means "any voice may sing it". New rows say which
                # voice sang them; the rows already here are backfilled below,
                # because they were all sung by the voice in use at the time
                # and letting a new voice inherit them is the bug this column
                # exists to prevent.
                "voice": "TEXT NOT NULL DEFAULT ''",
            },
        }
        with self._lock:
            for table, columns in wanted.items():
                have = {
                    row["name"] for row in
                    self._connection.execute(f"PRAGMA table_info({table})")
                }
                for name, declaration in columns.items():
                    if name in have:
                        continue
                    self._connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"
                    )
                    self.migrations.append(f"{table}.{name}")
                    if (table, name) == ("music", "voice"):
                        self._claim_existing_songs()
            self._connection.commit()
        # Not logged here: the store is opened before logging is configured,
        # so a message at this point goes nowhere. Changing the shape of the
        # user's database silently is exactly what this project does not do,
        # so the caller reports it once it can.
        for change in self.migrations:
            logger.info("added column %s", change)

    def _claim_existing_songs(self) -> None:
        """Tag the songs already in the library with the voice that sang them.

        The column's default is "any voice", which is right for a song added
        from now on with nobody saying whose it is — and wrong for these,
        recorded in one particular cloud voice. Left at the default they would
        follow the robot into its next voice and sing in the old one.
        """
        from ..core.config import LEGACY_VOICE

        cursor = self._connection.execute(
            "UPDATE music SET voice = ? WHERE voice = ''", (LEGACY_VOICE,)
        )
        if cursor.rowcount:
            self.migrations.append(f"{cursor.rowcount} song(s) → {LEGACY_VOICE}")

    @property
    def lock(self) -> threading.RLock:
        """Held around every statement: the web server and the controller do
        not share a thread, and sqlite3 objects are not thread-safe."""
        return self._lock

    @property
    def connection(self) -> sqlite3.Connection:
        return self._connection

    def _ensure_version(self) -> None:
        with self._lock:
            row = self._connection.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
        if row is None:
            with self._lock:
                self._connection.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            return
        found = int(row["value"])
        if found > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} was written by a newer build (schema {found}, "
                f"this build understands {SCHEMA_VERSION}). Update the Bridge."
            )

    # -- reading --------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._connection.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return default if row is None else json.loads(row["value"])

    def all(self) -> dict[str, Setting]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT key, value, secret, updated_at FROM settings"
            ).fetchall()
        return {
            row["key"]: Setting(
                key=row["key"],
                value=json.loads(row["value"]),
                secret=bool(row["secret"]),
                updated_at=row["updated_at"],
            )
            for row in rows
        }

    def secrets(self) -> set[str]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT key FROM settings WHERE secret = 1"
            ).fetchall()
        return {row["key"] for row in rows}

    # -- writing --------------------------------------------------------
    def set(self, key: str, value: Any, *, secret: bool = False) -> None:
        with self._lock:
            self._connection.execute(
                "INSERT INTO settings (key, value, secret, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET "
                "  value = excluded.value, "
                "  secret = excluded.secret, "
                "  updated_at = excluded.updated_at",
                (key, json.dumps(value, ensure_ascii=False), int(secret), time.time()),
            )

    def set_many(self, values: dict[str, Any], *, secrets: set[str] = frozenset()) -> None:
        with self._lock:
            for key, value in values.items():
                self.set(key, value, secret=key in secrets)

    def delete(self, key: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                "DELETE FROM settings WHERE key = ?", (key,)
            )
        return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SettingsStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[str]:
        return iter(self.all())
