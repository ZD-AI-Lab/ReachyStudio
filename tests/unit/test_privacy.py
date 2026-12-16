"""Exercise privacy defaults without real recordings, credentials or hardware."""
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest
from starlette.testclient import TestClient

from reachy_claw.agent import session
from reachy_claw.agent.base import Turn
from reachy_claw.agent.fake import FakeBrain
from reachy_claw.agent.loop import ConversationLoop
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.obs.trace import setup_logging
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.runs import RunLog
from reachy_claw.web.app import create_app
from .test_agent_loop import _controller


@pytest.mark.parametrize("store_type", [SettingsStore, RunLog])
def test_private_database_creation_and_upgrade(tmp_path, store_type):
    path = tmp_path / "local.db"
    old = os.umask(0)
    try:
        db = store_type(path)
        db._connection.execute("PRAGMA journal_mode=WAL")
        db._connection.execute("CREATE TABLE privacy_test (value)")
        assert (tmp_path / "local.db-wal").exists()
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in tmp_path.iterdir())
        db.close()
        path.chmod(0o644)
        db = store_type(path)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        db.close()
    finally:
        os.umask(old)


def test_database_does_not_change_link_target(tmp_path):
    target = tmp_path / "other"
    target.touch()
    target.chmod(0o644)
    link = tmp_path / "link.db"
    link.symlink_to(target)
    with pytest.raises(PermissionError):
        SettingsStore(link)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


def test_init_is_private_and_never_overwrites(tmp_path):
    path = tmp_path / "init.db"
    script = Path(__file__).resolve().parents[2] / "scripts/init_config.py"
    command = [sys.executable, str(script), "--db", str(path)]
    subprocess.run(command, check=True, umask=0)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    before = path.read_bytes()
    assert subprocess.run(command).returncode != 0
    assert path.read_bytes() == before


def test_retention_changes_without_restarting_console(tmp_path, monkeypatch):
    assert Config().agent.keep_transcripts is False
    sessions = []
    original = session.TalkSession

    def capture(*args, **kwargs):
        sessions.append(original(*args, **kwargs))
        return sessions[-1]

    monkeypatch.setattr(session, "TalkSession", capture)
    with SettingsStore(tmp_path / "local.db") as store:
        controller = ReachyController(Config(), FakeBackend())
        with TestClient(create_app(store, controller, config_only=True)) as client:
            talk = sessions[0]
            key = "agent.keep_transcripts"
            cfg = client.get("/api/config").json()
            assert cfg["database"] == "local.db"
            assert any(field["key"] == key for card in cfg["cards"] for field in card["fields"])
            turn = Turn(heard="private input", said="private reply")
            for value, enabled in [(None, False), ("true", True), ("false", False)]:
                if value is not None:
                    response = client.put("/api/config", json={"settings": {key: value}})
                    assert response.status_code == 200
                turn.at += 1
                talk._write_down(turn)
                row = talk._runs.recent()[0]
                assert (row["heard"] == turn.heard) is enabled
                assert (row["said"] == turn.said) is enabled


def test_run_log_requires_explicit_consent(tmp_path):
    log = RunLog(tmp_path / "runs.db")
    log.record(Turn(heard="private input", said="private reply"))
    assert "private" not in str(log.recent())
    log.close()


@pytest.mark.asyncio
async def test_standard_logs_do_not_contain_dialogue(caplog):
    caplog.set_level(logging.INFO, logger="reachy_claw")
    async with _controller("测试对话隐私标记") as controller:
        loop = ConversationLoop(controller, FakeBrain(), max_turns=1, cover_wait=False)
        await loop.prepare()
        await loop.run()
        turn = loop.history[0]
        assert turn.heard and turn.said
        assert turn.heard not in caplog.text
        assert turn.said not in caplog.text
        assert "characters" in caplog.text


@pytest.mark.parametrize("structured", [False, True])
def test_exception_messages_are_private(structured, capsys):
    logger = logging.getLogger("reachy_claw")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    try:
        setup_logging("DEBUG", structured)
        try:
            raise ValueError("private text from a provider")
        except ValueError as exc:
            logger.warning("failed: %s", exc)
            logger.exception("cannot complete request")
        output = capsys.readouterr().err
        assert "private text" not in output
        assert "ValueError" in output
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate


def test_config_roundtrip_hides_even_short_keys(tmp_path):
    from reachy_claw.core.config import SECRET_KEYS

    with SettingsStore(tmp_path / "private.db") as store:
        controller = ReachyController(Config(), FakeBackend())
        with TestClient(create_app(store, controller, config_only=True)) as client:
            values = {k: "private-" + k for k in SECRET_KEYS}
            values["agent.openai_api_key"] = "tiny"
            assert client.put("/api/config", json={"settings": values}).is_success
            public = client.get("/api/config").json()["settings"]
            masked = {k: public[k]["value"] for k in values}
            assert set(masked.values()) == {"••••"}
            assert client.put("/api/config", json={"settings": masked}).is_success
            assert all(store.get(k) == v for k, v in values.items())
