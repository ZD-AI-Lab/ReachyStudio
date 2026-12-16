"""The command line.

These are the commands a person actually runs, and `doctor` in particular is
the first thing anyone is told to try when something looks broken. Its exit
code is a contract: scripts and CI branch on it.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from reachy_claw.cli import main as cli
from reachy_claw.core import preflight as pf
from reachy_claw.core.config import Config


def _check(name: str, severity: pf.Severity, remedy: str | None = None) -> pf.Check:
    return pf.Check(name, severity, f"{name} detail", remedy)


def test_doctor_exits_zero_when_everything_passes(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "run_preflight", lambda *a, **k: [_check("python", pf.Severity.PASS)]
    )
    assert cli.main(["doctor", "--offline", "--skip-gst"]) == 0
    assert "Ready" in capsys.readouterr().out


def test_doctor_exits_nonzero_on_a_blocking_problem(monkeypatch, capsys):
    """Scripts branch on this; a failing check must not exit 0."""
    monkeypatch.setattr(cli, "run_preflight", lambda *a, **k: [
        _check("proxy", pf.Severity.FAIL, 'export NO_PROXY="..."'),
    ])
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "NO_PROXY" in out, "the fixing command must be shown, not just the fault"


def test_doctor_shows_remedies_for_warnings_too(monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_preflight", lambda *a, **k: [
        _check("gstreamer", pf.Severity.WARN, "warm the registry"),
    ])
    assert cli.main(["doctor"]) == 0        # a warning does not block
    assert "warm the registry" in capsys.readouterr().out


def test_doctor_offline_skips_the_robot_checks(monkeypatch):
    seen = {}

    def _capture(cfg, **kwargs):
        seen.update(kwargs)
        return [_check("python", pf.Severity.PASS)]

    monkeypatch.setattr(cli, "run_preflight", _capture)
    cli.main(["doctor", "--offline", "--skip-gst"])
    assert seen == {"include_robot": False, "include_gstreamer": False}


def test_demo_with_a_fake_backend_moves_nothing_and_exits_zero(capsys):
    code = cli.main(["demo", "--fake", "--hold", "0", "nod", "look_left"])
    out = capsys.readouterr().out
    assert code == 0
    assert "FakeBackend" in out
    assert "nod" in out and "look_left" in out
    assert "acknowledge" in out


def test_demo_reports_a_failed_connection_instead_of_crashing(monkeypatch, capsys, tmp_path):
    class _Boom:
        def __init__(self, *a, **k): ...

    async def _fail(self):
        raise ConnectionError("robot unplugged")

    monkeypatch.setattr(cli, "ReachyBackend", _Boom)
    monkeypatch.setattr(cli.ReachyController, "start", _fail)
    monkeypatch.setattr(cli, "DEFAULT_LOCK", str(tmp_path / "t.pid"))
    assert cli.main(["demo", "--hold", "0"]) == 1
    assert "robot unplugged" in capsys.readouterr().out


def test_a_second_bridge_is_refused(monkeypatch, capsys, tmp_path):
    """Guarding only one command left serve and web able to run together,
    which is the contention that makes results untrustworthy."""
    lock_path = tmp_path / "t.pid"
    monkeypatch.setattr(cli, "DEFAULT_LOCK", str(lock_path))

    first = cli.claim_robot(str(lock_path))
    assert first is not None

    assert cli.claim_robot(str(lock_path)) is None
    assert "already running" in capsys.readouterr().out

    first.release()
    assert cli.claim_robot(str(lock_path)) is not None


def test_unknown_command_is_rejected():
    with pytest.raises(SystemExit):
        cli.main(["teleport"])


def test_every_subcommand_is_reachable():
    for command in ("doctor", "demo", "serve", "listen"):
        completed = subprocess.run(
            [str(Path(sys.executable).with_name("reachystudio")), command, "--help"],
            capture_output=True, text=True, timeout=60,
        )
        assert completed.returncode == 0, f"{command} --help failed"
        assert "usage:" in completed.stdout


# -- the serve gate -----------------------------------------------------
def test_serve_refuses_to_start_on_a_blocking_preflight_failure(monkeypatch):
    """Failing loudly here beats mysterious tool errors later."""
    from reachy_claw.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server, "run_preflight", lambda *a, **k: [
        _check("daemon", pf.Severity.FAIL, "power on the robot"),
    ])
    with pytest.raises(SystemExit) as exc:
        mcp_server.check_environment(Config())

    message = str(exc.value)
    assert "daemon" in message
    assert "power on the robot" in message, "the fix must be in the message"


def test_serve_starts_when_only_warnings_are_present(monkeypatch):
    from reachy_claw.mcp import server as mcp_server

    monkeypatch.setattr(mcp_server, "run_preflight", lambda *a, **k: [
        _check("sdk", pf.Severity.WARN, "version drift"),
    ])
    mcp_server.check_environment(Config())      # must not raise


def test_config_only_mode_does_not_claim_the_robot(monkeypatch, tmp_path):
    """Configuring should not require the robot to be free — or to exist.

    It may be busy with a soak run, or not built yet, and the settings still
    need filling in.
    """
    claimed = []
    monkeypatch.setattr(cli, "claim_robot", lambda *a, **k: claimed.append(1) or object())

    parser_args = ["web", "--config-only", "--db", str(tmp_path / "t.db")]

    served = {}

    class _Server:
        def __init__(self, config):
            served["config"] = config

        async def serve(self):
            return None

    monkeypatch.setattr("uvicorn.Server", _Server)
    monkeypatch.setattr("uvicorn.Config", lambda *a, **k: None)

    assert cli.main(parser_args) == 0
    assert claimed == [], "config-only must not take the robot lock"


def test_talk_is_offered_and_says_what_it_needs():
    """The command exists, and its help says the recording window is a
    setting — because there is no wake word to end a turn: the microphone is
    suppressed while the robot speaks, so a turn is given, not taken."""
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "reachy_claw.cli.main", "talk", "--help"],
        capture_output=True, text=True, cwd="src",
    )
    assert result.returncode == 0
    assert "--seconds" in result.stdout
    assert "--fake" in result.stdout


def test_settings_come_from_the_database_unless_a_file_is_named(tmp_path, monkeypatch):
    """A file left in the working directory used to outrank the settings page.

    `--config` defaulted to "config.yaml", so `doctor`, `demo` and `listen`
    read whatever was lying there while `web`, `serve` and `find` read the
    database. After the robot moved onto a cable, the self-check — the tool
    built to say whether the robot is reachable, for a machine where nobody
    can read a log — went on checking the address it had used the day before.
    """
    import argparse

    from reachy_claw.cli.main import _config
    from reachy_claw.store.db import SettingsStore

    db = tmp_path / "t.db"
    store = SettingsStore(str(db))
    store.set("robot.host", "192.0.2.20")
    store.close()

    stale = tmp_path / "config.yaml"
    stale.write_text("robot:\n  host: 198.51.100.193\n")
    monkeypatch.chdir(tmp_path)

    args = argparse.Namespace(config="", db=str(db))
    assert _config(args).robot.host == "192.0.2.20", (
        "a file nobody asked for outranked the settings page"
    )

    named = argparse.Namespace(config=str(stale), db=str(db))
    assert _config(named).robot.host == "198.51.100.193", (
        "naming a file explicitly must still work"
    )
