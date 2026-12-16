"""Acceptance #5: contention must be reported in seconds, not minutes.

Sprint 0 lost a long stretch to the Reachy Mini Control app holding the robot
while the SDK simply hung. Preflight must name that cause immediately.
"""

import subprocess
import time

from reachy_claw.core.config import Config
from reachy_claw.core.preflight import Severity, check_control_app, run_preflight


class _FakeCompleted:
    def __init__(self, returncode: int, stdout: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ""


def test_running_control_app_is_a_blocking_failure_with_a_remedy(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pgrep")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeCompleted(0, "1040\n"))

    check = check_control_app()

    assert check.severity is Severity.FAIL
    assert "1040" in check.detail
    assert "quit app" in check.remedy
    assert "Closing its window is not enough" in check.detail


def test_contention_is_detected_within_three_seconds(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pgrep")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeCompleted(0, "1040\n"))
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)

    started = time.perf_counter()
    checks = run_preflight(Config(), include_robot=False, include_gstreamer=False)
    elapsed = time.perf_counter() - started

    assert elapsed < 3.0, f"preflight took {elapsed:.2f}s"
    assert any(c.name == "control_app" and c.severity is Severity.FAIL for c in checks)


def test_no_control_app_running_passes(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/pgrep")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: _FakeCompleted(1, ""))
    assert check_control_app().severity is Severity.PASS
