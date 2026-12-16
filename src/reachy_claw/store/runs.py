"""What happened, kept so it can be asked about tomorrow.

Reported: a whole morning where anything through a model was slow, and by the
time anybody asked, nothing had recorded it. The numbers lived in memory and
the stop button threw them away; there were no log files. The only evidence
left was a memory of waiting, which is not something you can debug.

**A separate file, on purpose.** Three reasons, all learned rather than
guessed:

* ``update-intel.sh`` overwrites ``reachy-claw.db`` when a machine is updated.
  A log kept in there would be replaced by the development machine's copy —
  destroying exactly the exhibition-day data somebody wanted.
* The settings database travels on a USB stick because it carries the API
  keys. Transcripts of what strangers said at a stand should not travel with
  it.
* ``reachy-claw.db``'s stated promise is "copy this one file and the machine
  is configured". A log that grows all day is not configuration.

Writing must never cost a turn. Every call here is wrapped so a failure is
logged and dropped: a robot that stops talking because its diary is full
would be a worse bug than the one this exists to solve.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .private import prepare_database

logger = logging.getLogger("reachy_claw.store.runs")

DEFAULT_RUNS_NAME = "reachy-claw-runs.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    at       REAL NOT NULL,          -- wall clock, so "this morning" is a query
    session  TEXT NOT NULL,          -- one id per conversation
    brain    TEXT NOT NULL DEFAULT '',
    asr      TEXT NOT NULL DEFAULT '',   -- which recogniser heard this turn
    tts      TEXT NOT NULL DEFAULT '',   -- and which voice said it
    heard    TEXT NOT NULL DEFAULT '',
    said     TEXT NOT NULL DEFAULT '',
    asr_ms   REAL, brain_ms REAL, cover_ms REAL, tool_ms REAL, tts_ms REAL,
    total_ms REAL,
    slowest  TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS turns_at ON turns(at);
"""


class RunLog:
    """One row per turn, in its own file."""

    def __init__(self, path: str | Path = DEFAULT_RUNS_NAME) -> None:
        self.path = Path(path)
        prepare_database(self.path)
        self._connection = sqlite3.connect(
            self.path, isolation_level=None, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._connection.executescript(_SCHEMA)
        self._add_missing_columns()
        self.session = new_session()
        #: Counted rather than inferred, so "it is not recording" is visible.
        self.written = 0
        self.failed = 0

    def _add_missing_columns(self) -> None:
        """A log written by an older build keeps working.

        Same promise the settings database makes, for the same reason: this
        file is the only record of an exhibition day, and a build that could
        not read yesterday's rows would be a build that threw them away.
        """
        wanted = {
            "asr": "TEXT NOT NULL DEFAULT ''",
            "tts": "TEXT NOT NULL DEFAULT ''",
        }
        try:
            with self._lock:
                have = {
                    row["name"] for row in
                    self._connection.execute("PRAGMA table_info(turns)")
                }
                for name, declaration in wanted.items():
                    if name not in have:
                        self._connection.execute(
                            f"ALTER TABLE turns ADD COLUMN {name} {declaration}"
                        )
                        logger.info("added column turns.%s", name)
        except Exception as exc:          # pragma: no cover - a log, not a turn
            logger.warning("could not bring the run log up to date: %s", exc)

    def start_session(self) -> str:
        """Begin a new conversation. Rows carry it so turns can be grouped."""
        self.session = new_session()
        return self.session

    def record(self, turn: Any, brain: str = "", *, keep_text: bool = False,
               asr: str = "", tts: str = "") -> None:
        """Save one turn. Never raises.

        `keep_text` off stores the timings and the lengths but not the words,
        for a machine that is left in a public place.
        """
        timing = getattr(turn, "timing", None)
        heard, said = turn.heard or "", turn.said or ""
        if keep_text is not True:
            heard = f"（{len(heard)} 字）" if heard else ""
            said = f"（{len(said)} 字）" if said else ""
        row = (
            getattr(turn, "at", 0.0) or time.time(), self.session, brain,
            asr, tts, heard, said,
            getattr(timing, "asr_ms", None), getattr(timing, "brain_ms", None),
            getattr(timing, "cover_ms", None), getattr(timing, "tool_ms", None),
            getattr(timing, "tts_ms", None), getattr(timing, "total_ms", None),
            timing.slowest() if timing is not None else "",
        )
        try:
            with self._lock:
                self._connection.execute(
                    "INSERT INTO turns (at, session, brain, asr, tts, heard, "
                    "said, asr_ms, brain_ms, cover_ms, tool_ms, tts_ms, "
                    "total_ms, slowest) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    row,
                )
            self.written += 1
        except Exception as exc:
            self.failed += 1
            # Once, not per turn: a disk that is full stays full, and a log
            # that repeats itself every few seconds is a log nobody reads.
            if self.failed == 1:
                logger.warning("could not record the turn: %s", exc)

    def recent(self, limit: int = 50, since: float | None = None) -> list[dict]:
        """Newest first, because the question is almost always about today."""
        sql = "SELECT * FROM turns"
        args: list[Any] = []
        if since is not None:
            sql += " WHERE at >= ?"
            args.append(since)
        sql += " ORDER BY at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            return [dict(r) for r in self._connection.execute(sql, args)]

    def summary(self, since: float | None = None) -> dict[str, Any]:
        """Medians per segment over a window, and which one dominated.

        Medians rather than means: one turn where the network stalled should
        not become the description of the afternoon.
        """
        rows = self.recent(limit=100000, since=since)
        if not rows:
            return {"turns": 0}

        def middle(column: str) -> int | None:
            values = sorted(r[column] for r in rows if r[column] is not None)
            return round(values[len(values) // 2]) if values else None

        totals = {
            name: sum(r[f"{name}_ms"] or 0.0 for r in rows)
            for name in ("asr", "brain", "cover", "tool", "tts")
        }
        # Named from the median, not the sum. One 65-second song makes `tool`
        # the largest total while its median stays 0, and the first version of
        # this printed "工具 0ms ← 最耗时", which is nonsense on its face. Worse
        # than nonsense: a song is *supposed* to take a minute, so pointing at
        # it sends somebody to fix the one segment that is working. The median
        # says what a typical turn costs, which is the thing worth fixing; the
        # totals are still returned, so the song is visible rather than hidden.
        medians = {
            name: middle(f"{name}_ms") or 0
            for name in ("asr", "brain", "cover", "tool", "tts")
        }
        worst = max(medians, key=lambda k: medians[k])
        return {
            "turns": len(rows),
            "from": min(r["at"] for r in rows),
            "to": max(r["at"] for r in rows),
            "asr_ms": middle("asr_ms"), "brain_ms": middle("brain_ms"),
            "cover_ms": middle("cover_ms"), "tool_ms": middle("tool_ms"),
            "tts_ms": middle("tts_ms"), "total_ms": middle("total_ms"),
            "totals": {f"{k}_ms": round(v) for k, v in totals.items()},
            "slowest": worst if medians[worst] > 0 else "",
        }

    def close(self) -> None:
        with self._lock:
            self._connection.close()


def new_session() -> str:
    return uuid.uuid4().hex[:12]
