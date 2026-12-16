"""Songs belong to the voice that sang them.

The six songs in the library were sung by the cloud voice in use when they
were made. The robot is going to be given a new voice — a licensed human
recording, cloned into both the cloud and the local provider — and on that day
a library that hands out the old recordings makes the robot speak as one
person and sing as another.

So the binding lands first, and an old database has to walk into it on its
own: the column is added, and the songs already there are claimed by the voice
that actually sang them rather than inheriting the next one.
"""

from __future__ import annotations

import sqlite3

import pytest

from reachy_claw.core.config import LEGACY_VOICE, Config
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.music import SONG, MusicLibrary

#: The music table as it was before this column existed.
_OLD_SCHEMA = """
CREATE TABLE music (
    id         TEXT PRIMARY KEY,
    title      TEXT NOT NULL,
    emotion    TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'song',
    seconds    REAL NOT NULL,
    source     TEXT NOT NULL DEFAULT '',
    added_at   REAL NOT NULL
);
"""


def _old_database(path, *titles: str) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(_OLD_SCHEMA)
    for index, title in enumerate(titles):
        connection.execute(
            "INSERT INTO music (id, title, emotion, kind, seconds, source,"
            " added_at) VALUES (?,?,?,?,?,?,?)",
            (f"id{index}", title, "happy", SONG, 60.0, f"{title}.mp3", 1.0),
        )
    connection.commit()
    connection.close()


def test_an_old_library_gains_the_column_by_itself(tmp_path):
    path = tmp_path / "old.db"
    _old_database(path, "旧歌一", "旧歌二")

    store = SettingsStore(path)

    assert "music.voice" in store.migrations
    assert {t.voice for t in MusicLibrary(store).all()} == {LEGACY_VOICE}


def test_the_songs_already_there_do_not_follow_the_robot_to_a_new_voice(tmp_path):
    """The whole point. Left at the column default they would be singable by
    anyone, which is how the robot ends up singing in a voice it does not have.
    """
    path = tmp_path / "old.db"
    _old_database(path, "旧歌一")
    store = SettingsStore(path)
    library = MusicLibrary(store)

    assert library.choose(kind=SONG, voice="new-human") == []
    assert len(library.choose(kind=SONG, voice=LEGACY_VOICE)) == 1


def test_the_backfill_is_reported_rather_than_silent(tmp_path):
    path = tmp_path / "old.db"
    _old_database(path, "旧歌一", "旧歌二", "旧歌三")

    store = SettingsStore(path)

    assert any("3 song(s)" in change for change in store.migrations)


def test_opening_the_same_file_twice_changes_nothing_more(tmp_path):
    path = tmp_path / "old.db"
    _old_database(path, "旧歌一")
    SettingsStore(path)

    again = SettingsStore(path)

    assert again.migrations == []


def test_a_song_with_no_voice_is_sung_by_whoever_is_speaking(tmp_path):
    """An instrumental, or a recording nobody has to match."""
    store = SettingsStore(tmp_path / "new.db")
    library = MusicLibrary(store)
    library.add(title="伴奏", emotion="happy", seconds=30.0, source="x.mp3",
                kind=SONG, voice="")

    assert len(library.choose(kind=SONG, voice="anybody")) == 1


def test_a_new_song_belongs_to_the_voice_it_was_added_for(tmp_path):
    store = SettingsStore(tmp_path / "new.db")
    library = MusicLibrary(store)
    library.add(title="新歌", emotion="happy", seconds=30.0, source="y.mp3",
                kind=SONG, voice="new-human")

    assert library.choose(kind=SONG, voice=LEGACY_VOICE) == []
    assert [t.title for t in library.choose(kind=SONG, voice="new-human")] == ["新歌"]


def test_the_voice_is_visible_to_the_page():
    from reachy_claw.store.music import Track

    track = Track("id", "歌", "happy", SONG, 1.0, "s.mp3", 0.0, "new-human")

    assert track.to_dict()["voice"] == "new-human"


def test_the_default_profile_is_the_one_the_old_songs_were_moved_to():
    """Otherwise the first start after this change would silence the library."""
    assert Config().voice.profile == LEGACY_VOICE


@pytest.mark.parametrize("attribute", ["reference_audio", "reference_text"])
def test_a_profile_carries_what_local_cloning_needs(attribute):
    """Zero-shot cloning takes the reference audio *and* its transcript."""
    assert hasattr(Config().voice, attribute)


# -- the tool that actually sings ---------------------------------------
async def test_the_robot_says_it_cannot_sing_rather_than_using_another_voice(tmp_path):
    """Measured cost of the alternative: the robot speaks as one person and
    sings as another, which is worse than not singing."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.tools.registry import build_registry

    store = SettingsStore(tmp_path / "s.db")
    MusicLibrary(store).add(title="旧歌", emotion="happy", seconds=30.0,
                            source="a.mp3", kind=SONG, voice=LEGACY_VOICE)
    store.set_many({"voice.profile": "new-human"}, secrets=set())

    controller = ReachyController(Config(), FakeBackend())
    sing = next(t for t in build_registry(controller, store=store)
                if t.name == "reachy_sing")
    result = await sing(mood="")

    assert result["ok"] is False
    assert "another voice" in result["error"]["message"]
    assert "new-human" in result["error"]["message"]


async def test_a_song_for_the_current_voice_is_still_sung(tmp_path):
    """The check must not become a reason never to sing."""
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.tools.registry import build_registry

    store = SettingsStore(tmp_path / "s.db")
    store.set_many({"voice.profile": "new-human",
                    "music.directory": str(tmp_path)}, secrets=set())
    MusicLibrary(store).add(title="新歌", emotion="happy", seconds=1.0,
                            source="b.mp3", kind=SONG, voice="new-human")

    controller = ReachyController(Config(), FakeBackend())
    sung: dict = {}

    async def fake_sing(path, **kwargs):
        sung["title"] = kwargs.get("title")

        class _Result:
            @staticmethod
            def to_dict() -> dict:
                return {"ok": True}

        return _Result()

    controller.sing = fake_sing
    sing = next(t for t in build_registry(controller, store=store)
                if t.name == "reachy_sing")

    result = await sing(mood="")

    assert result == {"ok": True}
    assert sung["title"] == "新歌"


# -- which provider served the turn -------------------------------------
def test_an_old_run_log_gains_the_provider_columns(tmp_path):
    """The log is the only record of an exhibition day. A build that could not
    read yesterday's rows would be a build that threw them away."""
    from reachy_claw.store.runs import RunLog

    path = tmp_path / "runs.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL "
        "NOT NULL, session TEXT NOT NULL, brain TEXT NOT NULL DEFAULT '', "
        "heard TEXT NOT NULL DEFAULT '', said TEXT NOT NULL DEFAULT '', "
        "asr_ms REAL, brain_ms REAL, cover_ms REAL, tool_ms REAL, tts_ms REAL,"
        " total_ms REAL, slowest TEXT NOT NULL DEFAULT '');"
        "INSERT INTO turns (at, session, brain, heard) VALUES (1.0, 's', 'b', '你好');"
    )
    connection.commit()
    connection.close()

    log = RunLog(path)

    assert log.recent()[0]["heard"] == "你好", "yesterday's rows survive"
    assert log.recent()[0]["asr"] == ""


def test_the_turn_records_who_heard_it_and_who_said_it(tmp_path):
    from reachy_claw.agent.base import Turn
    from reachy_claw.store.runs import RunLog

    log = RunLog(tmp_path / "runs.db")
    log.record(Turn(heard="你好", said="你好呀"), "ollama:qwen3.8:27b",
               asr="sherpa:zipformer", tts="cosyvoice3")

    row = log.recent()[0]
    assert row["asr"] == "sherpa:zipformer"
    assert row["tts"] == "cosyvoice3"
    assert row["brain"] == "ollama:qwen3.8:27b"


def test_a_turn_recorded_without_providers_still_works(tmp_path):
    """Every existing caller passes neither."""
    from reachy_claw.agent.base import Turn
    from reachy_claw.store.runs import RunLog

    log = RunLog(tmp_path / "runs.db")
    log.record(Turn(heard="你好", said="嗨"), "brain")

    assert log.recent()[0]["asr"] == ""
