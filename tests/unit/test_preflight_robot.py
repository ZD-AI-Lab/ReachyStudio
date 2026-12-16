"""Preflight's robot-facing checks.

Preflight is the Bridge's only defence against an environment fault presenting
as a hardware fault — every trap found in Sprint 0 looked like "the robot is
broken". A check that silently passes when it should fail is therefore worse
than no check at all, so each one is exercised against both outcomes.
"""

import platform
import subprocess
import sys

import pytest
import requests

from reachy_claw.core import preflight as pf
from reachy_claw.core.config import Config, VERIFIED_DAEMON_VERSION


class _Response:
    def __init__(self, payload, status: int = 200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _Session:
    """Answers by URL suffix; anything unmapped raises, as a dead robot would."""

    def __init__(self, routes: dict, error: Exception | None = None):
        self.routes = routes
        self.error = error
        self.trust_env = True
        self.requests: list[str] = []

    def get(self, url, **_kw):
        self.requests.append(url)
        if self.error is not None:
            raise self.error
        for suffix, payload in self.routes.items():
            if url.endswith(suffix):
                return _Response(payload)
        raise requests.ConnectionError(f"no route for {url}")


@pytest.fixture
def cfg() -> Config:
    return Config()


def _install(monkeypatch, session, *, signalling_up: bool = True) -> None:
    monkeypatch.setattr(pf, "_session", lambda _timeout: session)
    # The media check opens a socket to the robot's signalling port. Without
    # this the suite reaches the real network — which is the one thing every
    # test here is built not to do, and it fails or passes depending on
    # whether a robot happens to be plugged in.
    monkeypatch.setattr(pf, "_listening", lambda *_a, **_k: signalling_up)


# -- daemon reachability ------------------------------------------------
def test_daemon_check_passes_on_the_verified_baseline(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/daemon/status": {"version": VERIFIED_DAEMON_VERSION, "state": "running"},
    }))
    check = pf.check_daemon(cfg)
    assert check.severity is pf.Severity.PASS
    assert VERIFIED_DAEMON_VERSION in check.detail


def test_daemon_version_drift_warns_without_blocking(monkeypatch, cfg):
    """A mismatch is worth knowing about but must not stop the Bridge."""
    _install(monkeypatch, _Session({
        "/api/daemon/status": {"version": "9.9.9", "state": "running"},
    }))
    check = pf.check_daemon(cfg)
    assert check.severity is pf.Severity.WARN
    assert VERIFIED_DAEMON_VERSION in check.detail


def test_unreachable_daemon_fails_and_says_ping_will_not_help(monkeypatch, cfg):
    """ICMP is blocked on this robot; telling a user to ping wastes an hour."""
    _install(monkeypatch, _Session({}, error=requests.ConnectionError("refused")))
    check = pf.check_daemon(cfg)
    assert check.severity is pf.Severity.FAIL
    assert "ping does not work" in check.remedy
    assert cfg.robot.host in check.remedy


# -- contention ---------------------------------------------------------
def test_a_held_robot_fails_with_the_holder_named(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/daemon/robot-app-lock-status": {"state": "held", "holder_name": "demo_app"},
    }))
    check = pf.check_robot_free(cfg)
    assert check.severity is pf.Severity.FAIL
    assert "demo_app" in check.detail
    assert check.remedy


def test_a_free_robot_passes(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/daemon/robot-app-lock-status": {"state": "free", "holder_name": None},
    }))
    assert pf.check_robot_free(cfg).severity is pf.Severity.PASS


# -- contention ---------------------------------------------------------
def test_a_second_bridge_is_a_blocking_failure(monkeypatch):
    """Two Bridges make motions report errors while visibly happening, and
    speech report success while nothing is heard."""
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pgrep")

    class _Found:
        returncode = 0
        stderr = ""

        def __init__(self, stdout: str):
            self.stdout = stdout

    def run(argv, **_kw):
        # pgrep reports the other Bridge; ps is the ancestor walk, which must
        # not be answered with the same pid or the check would exclude it.
        return _Found("37372\n" if argv and argv[0] == "pgrep" else "")

    monkeypatch.setattr(subprocess, "run", run)
    check = pf.check_other_bridge()
    assert check.severity is pf.Severity.FAIL
    assert "37372" in check.detail
    assert "never heard" in check.detail
    assert check.remedy


def test_no_other_bridge_passes(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pgrep")

    class _None:
        returncode = 1
        stdout = ""
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _None())
    assert pf.check_other_bridge().severity is pf.Severity.PASS


# -- motors -------------------------------------------------------------
def test_disabled_motors_are_reported(monkeypatch, cfg):
    """Preflight said "Ready" while the robot physically could not move."""
    _install(monkeypatch, _Session({"/api/motors/status": {"mode": "disabled"}}))
    check = pf.check_motors(cfg)
    assert check.severity is pf.Severity.WARN
    assert "move for none of them" in check.detail
    assert "set_mode/enabled" in check.remedy


def test_enabled_motors_pass(monkeypatch, cfg):
    _install(monkeypatch, _Session({"/api/motors/status": {"mode": "enabled"}}))
    assert pf.check_motors(cfg).severity is pf.Severity.PASS


# -- media ownership ----------------------------------------------------
def test_released_media_fails_with_the_reacquire_command(monkeypatch, cfg):
    """WebRTC has no source while the daemon has released the devices."""
    _install(monkeypatch, _Session({
        "/api/media/status": {"available": False, "released": True, "no_media": False},
    }))
    check = pf.check_media(cfg)
    assert check.severity is pf.Severity.FAIL
    assert "/api/media/acquire" in check.remedy


def test_daemon_without_media_fails(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/media/status": {"available": False, "released": False, "no_media": True},
    }))
    assert pf.check_media(cfg).severity is pf.Severity.FAIL


def test_media_owned_by_the_daemon_passes(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/media/status": {"available": True, "released": False, "no_media": False},
    }))
    assert pf.check_media(cfg).severity is pf.Severity.PASS


def test_media_fails_when_the_signalling_server_is_down(monkeypatch, cfg):
    """Every field the daemon reports says healthy; no client can reach it.

    This is what a power cycle left behind, and the check that only asked the
    daemon how it felt was green through the whole of it.
    """
    _install(monkeypatch, _Session({
        "/api/media/status": {"available": True, "released": False, "no_media": False},
    }), signalling_up=False)
    check = pf.check_media(cfg)
    assert check.severity is pf.Severity.FAIL
    assert "media/release" in check.remedy


# -- microphone ---------------------------------------------------------
def test_a_quiet_room_is_never_reported_as_a_broken_microphone(monkeypatch, cfg):
    """Silence is the normal state. Treating it as a fault would report a
    broken mic every time nobody is speaking."""
    _install(monkeypatch, _Session({
        "/api/state/doa": {"angle": 1.48, "speech_detected": False},
    }))
    check = pf.check_microphone(cfg)
    assert check.severity is pf.Severity.PASS
    assert "no voice right now" in check.detail


def test_a_voice_being_heard_is_reported(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/state/doa": {"angle": 2.65, "speech_detected": True},
    }))
    check = pf.check_microphone(cfg)
    assert check.severity is pf.Severity.PASS
    assert "a voice is being heard" in check.detail


def test_an_unreadable_microphone_parameter_warns_but_does_not_block(monkeypatch, cfg):
    _install(monkeypatch, _Session({}, error=requests.ConnectionError("nope")))
    assert pf.check_microphone(cfg).severity is pf.Severity.WARN


# -- session hygiene ----------------------------------------------------
def test_preflight_never_uses_the_ambient_proxy():
    """The trap that cost Sprint 0 the most time: a LAN call tunnelled into
    a local HTTP proxy fails with a misleading handshake error."""
    assert pf._session(5.0).trust_env is False


# -- aggregate ----------------------------------------------------------
def test_run_preflight_includes_the_robot_checks_when_asked(monkeypatch, cfg):
    _install(monkeypatch, _Session({
        "/api/daemon/status": {"version": VERIFIED_DAEMON_VERSION, "state": "running"},
        "/api/daemon/robot-app-lock-status": {"state": "free", "holder_name": None},
        "/api/motors/status": {"mode": "enabled"},
        "/api/media/status": {"available": True, "released": False, "no_media": False},
        "/api/state/doa": {"angle": 1.48, "speech_detected": False},
    }))
    monkeypatch.setattr(pf, "check_gstreamer", lambda *a, **k: pf.Check(
        "gstreamer", pf.Severity.PASS, "stubbed"))
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)

    monkeypatch.setattr(pf, "check_other_bridge", lambda: pf.Check(
        "other_bridge", pf.Severity.PASS, "stubbed"))
    names = [c.name for c in pf.run_preflight(cfg)]
    assert names == [
        "python", "proxy", "sdk", "control_app", "other_bridge", "local_asr",
        "gstreamer",
        "daemon", "robot_lock", "motors", "media", "media path", "microphone",
    ]


def test_a_cold_gstreamer_registry_warns_with_a_warmup_command(monkeypatch):
    """The first Gst.init() takes ~197s; without this the Bridge looks hung."""
    def _timeout(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="python", timeout=20)

    monkeypatch.setattr(subprocess, "run", _timeout)
    check = pf.check_gstreamer(timeout_s=0.1)
    assert check.severity is pf.Severity.WARN
    assert "197s" in check.detail
    assert check.remedy


def test_a_warm_gstreamer_registry_passes(monkeypatch):
    class _Done:
        returncode = 0
        stdout = "257 True"        # plugin count, and webrtcsrc is there
        stderr = ""

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _Done())
    check = pf.check_gstreamer()
    assert check.severity is pf.Severity.PASS
    assert "257" in check.detail
