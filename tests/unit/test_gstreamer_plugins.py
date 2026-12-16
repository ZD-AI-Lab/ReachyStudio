"""The Rust GStreamer plugins the SDK needs on Linux.

Missing webrtcsrc cost an afternoon on the DGX Spark: the daemon answered,
preflight passed, and every connection died with a message about the robot's
signalling server. These tests hold the two halves of the fix — the Bridge
finds the plugins for its own process, and preflight says so plainly when it
cannot.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from reachy_claw.core.gstreamer import ensure_rust_plugins
from reachy_claw.core.preflight import Severity, check_gstreamer

_PLUGIN = "libgstrswebrtc.so"


def _plugin_dir(root: Path) -> Path:
    directory = root / "gstreamer-1.0"
    directory.mkdir(parents=True)
    (directory / _PLUGIN).write_bytes(b"not really a plugin")
    return directory


def _linux(monkeypatch) -> None:
    monkeypatch.setattr("platform.system", lambda: "Linux")


def test_the_plugin_directory_is_added_for_this_process(tmp_path, monkeypatch):
    _linux(monkeypatch)
    monkeypatch.delenv("GST_PLUGIN_PATH", raising=False)
    found = _plugin_dir(tmp_path)

    added = ensure_rust_plugins(search=[tmp_path / "nowhere", found])

    assert added == found
    assert str(found) in os.environ["GST_PLUGIN_PATH"]


def test_an_existing_entry_is_left_alone(tmp_path, monkeypatch):
    """doctor twice, or a console started from a shell that exports it, must
    not keep appending the same directory."""
    _linux(monkeypatch)
    found = _plugin_dir(tmp_path)
    monkeypatch.setenv("GST_PLUGIN_PATH", str(found))

    assert ensure_rust_plugins(search=[found]) is None
    assert os.environ["GST_PLUGIN_PATH"] == str(found)


def test_other_entries_are_kept(tmp_path, monkeypatch):
    _linux(monkeypatch)
    found = _plugin_dir(tmp_path)
    monkeypatch.setenv("GST_PLUGIN_PATH", "/somewhere/else")

    ensure_rust_plugins(search=[found])

    assert os.environ["GST_PLUGIN_PATH"].split(os.pathsep) == [
        "/somewhere/else", str(found)
    ]


def test_nothing_found_changes_nothing(tmp_path, monkeypatch):
    _linux(monkeypatch)
    monkeypatch.delenv("GST_PLUGIN_PATH", raising=False)

    assert ensure_rust_plugins(search=[tmp_path / "nowhere"]) is None
    assert "GST_PLUGIN_PATH" not in os.environ


def test_macos_carries_its_own_copy_inside_the_sdk(tmp_path, monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    monkeypatch.delenv("GST_PLUGIN_PATH", raising=False)
    found = _plugin_dir(tmp_path)

    assert ensure_rust_plugins(search=[found]) is None
    assert "GST_PLUGIN_PATH" not in os.environ


def _gst_reports(monkeypatch, stdout: str) -> None:
    def fake_run(*_args, **_kwargs):
        return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)


def test_preflight_fails_loudly_when_webrtcsrc_is_missing(monkeypatch):
    _linux(monkeypatch)
    monkeypatch.setattr("reachy_claw.core.gstreamer.ensure_rust_plugins", lambda: None)
    _gst_reports(monkeypatch, "274 False")

    check = check_gstreamer()

    assert check.severity is Severity.FAIL, "a media pipeline cannot be built at all"
    assert "webrtcsrc" in check.detail
    assert "gst-plugins-rs" in check.remedy


def test_preflight_passes_when_webrtcsrc_is_there(monkeypatch):
    _linux(monkeypatch)
    _gst_reports(monkeypatch, "274 True")

    check = check_gstreamer()

    assert check.severity is Severity.PASS
    assert "274 plugins" in check.detail
