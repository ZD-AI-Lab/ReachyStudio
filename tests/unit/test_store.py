"""Configuration storage and resolution.

The store exists so the whole configuration travels as one file between
machines. Two properties matter more than the rest: an old database must work
with a newer build, and nothing may be silently dropped — the worst config bug
is the one where the user believes a setting applied.
"""

import json

import pytest

from reachy_claw.core.config import Config, ConfigError
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.settings import resolve


@pytest.fixture
def store(tmp_path):
    with SettingsStore(tmp_path / "t.db") as s:
        yield s


def test_settings_survive_a_reopen(tmp_path):
    """Copying the file to another machine is the whole point."""
    path = tmp_path / "t.db"
    with SettingsStore(path) as s:
        s.set("robot.host", "10.0.0.9")
        s.set("audio.doubao_api_key", "sk-1234567890", secret=True)

    with SettingsStore(path) as s:
        assert s.get("robot.host") == "10.0.0.9"
        assert s.secrets() == {"audio.doubao_api_key"}


def test_a_newer_build_reads_an_older_database(store):
    """Adding settings must not need a migration."""
    store.set("robot.host", "10.0.0.9")
    resolved = resolve(store)
    assert resolved.config.robot.host == "10.0.0.9"
    assert resolved.unknown == []


def test_a_setting_this_build_does_not_know_is_reported_not_ignored(store):
    """Silently ignoring it leaves the user believing it applied."""
    store.set("audio.removed_option", "x")
    resolved = resolve(store)
    assert resolved.unknown == ["audio.removed_option"]


def test_a_stored_value_of_the_wrong_type_is_rejected_not_coerced_blindly(store):
    store.set("robot.port", "not-a-number")
    resolved = resolve(store)
    assert "robot.port" in resolved.unknown
    assert resolved.config.robot.port == Config().robot.port      # default kept


def test_precedence_is_environment_over_database_over_default(store, monkeypatch):
    assert resolve(store).sources["robot.host"].source == "default"

    store.set("robot.host", "10.0.0.9")
    assert resolve(store).sources["robot.host"].source == "database"

    monkeypatch.setenv("REACHY_CLAW_HOST", "10.0.0.99")
    resolved = resolve(store)
    assert resolved.config.robot.host == "10.0.0.99"
    assert resolved.sources["robot.host"].source == "environment"


def test_every_value_reports_where_it_came_from(store):
    """"I configured that and it is not taking effect" is a routine question
    after moving the database; the answer is usually a stale env var."""
    resolved = resolve(store)
    assert all(r.source in ("default", "database", "environment")
               for r in resolved.sources.values())


def test_secrets_are_masked_for_the_api(store):
    store.set("audio.doubao_api_key", "sk-abcdef123456", secret=True)
    row = next(r for r in resolve(store).public() if r["key"] == "audio.doubao_api_key")

    assert "abcdef" not in json.dumps(row)
    assert row["value"] == "••••"
    assert row["is_set"] is True


def test_an_unset_secret_is_reported_as_unset(store):
    row = next(r for r in resolve(store).public() if r["key"] == "audio.doubao_api_key")
    assert row["is_set"] is False


def test_apply_rejects_unknown_keys():
    config = Config()
    with pytest.raises(ConfigError) as exc:
        config.apply("robot.hostnmae", "x")
    assert "Valid keys" in str(exc.value)


def test_flatten_covers_every_field():
    flat = Config().flatten()
    assert "robot.host" in flat and "audio.tts_provider" in flat
    assert all("." in key for key in flat)


def test_a_database_from_a_newer_build_is_refused(tmp_path):
    path = tmp_path / "t.db"
    with SettingsStore(path) as s:
        s._connection.execute("UPDATE meta SET value = '999' WHERE key='schema_version'")

    with pytest.raises(RuntimeError, match="newer build"):
        SettingsStore(path)


def test_an_older_database_gains_the_columns_this_build_needs(tmp_path):
    """A database written by an older build has to keep working, and the
    change has to be visible: silently reshaping the user's file is the one
    thing this store promises not to do."""
    import sqlite3

    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE music (id TEXT PRIMARY KEY, title TEXT NOT NULL,"
        " emotion TEXT NOT NULL, seconds REAL NOT NULL,"
        " source TEXT NOT NULL DEFAULT '', added_at REAL NOT NULL);"
        "INSERT INTO music VALUES ('a', '老曲子', 'happy', 30.0, 'a.mp3', 1.0);"
    )
    connection.commit()
    connection.close()

    from reachy_claw.store.db import SettingsStore
    from reachy_claw.store.music import MusicLibrary

    store = SettingsStore(path)
    assert store.migrations[:2] == ["music.kind", "music.voice"]
    assert any("1 song(s)" in change for change in store.migrations), \
        "and a row the build rewrote is reported too, not just the column"

    kept = MusicLibrary(store).all()
    assert [t.title for t in kept] == ["老曲子"]
    assert kept[0].kind == "song", "and the new column has a usable default"
    store.close()

    again = SettingsStore(path)
    assert again.migrations == [], "reported once, not on every open"
    again.close()


def test_a_checkbox_from_the_web_form_is_understood():
    """Settings arrive from a form, where every value is a string."""
    from reachy_claw.core.config import Config

    config = Config()
    config.apply("audio.vad_enabled", "false")
    assert config.audio.vad_enabled is False

    config.apply("audio.vad_enabled", "true")
    assert config.audio.vad_enabled is True


def test_other_spellings_of_true_are_refused():
    """"yes", "1" and "on" all mean true to somebody, and guessing which is
    how a setting ends up meaning the opposite of what was typed."""
    import pytest as _pytest

    from reachy_claw.core.config import Config, ConfigError

    for spelling in ("yes", "1", "on", "开", "是"):
        with _pytest.raises(ConfigError):
            Config().apply("audio.vad_enabled", spelling)

    # Case and stray whitespace are the same word, not another one.
    for spelling in ("TRUE", " true ", "False"):
        Config().apply("audio.vad_enabled", spelling)
