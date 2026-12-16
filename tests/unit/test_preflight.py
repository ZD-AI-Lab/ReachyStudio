"""Preflight turns Sprint 0's traps into checks that name their own fix."""

from reachy_claw.core.config import Config
from reachy_claw.core.preflight import Severity, check_proxy, check_python, run_preflight


def _cfg(host="198.51.100.193") -> Config:
    cfg = Config()
    cfg.robot.host = host
    return cfg


def test_proxy_without_no_proxy_entry_is_repaired_and_warned_about(monkeypatch):
    """It is no longer blocking: the Bridge exempts the robot itself.

    It stays a WARN because the shell is still wrong for every other tool,
    curl included, which is how this trap gets rediscovered.
    """
    import os

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1,.local")
    monkeypatch.delenv("no_proxy", raising=False)

    check = check_proxy(_cfg())

    assert check.severity is Severity.WARN
    assert "198.51.100.193" in check.remedy
    assert "NO_PROXY" in check.remedy
    assert "198.51.100.193" in os.environ["NO_PROXY"], "and it is actually fixed"
    assert "198.51.100.193" in os.environ["no_proxy"]


def test_a_repaired_proxy_check_passes_on_the_second_run(monkeypatch):
    """doctor twice in a row must not keep reporting the same warning."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("NO_PROXY", "localhost")
    monkeypatch.delenv("no_proxy", raising=False)

    assert check_proxy(_cfg()).severity is Severity.WARN
    assert check_proxy(_cfg()).severity is Severity.PASS


def test_proxy_with_the_robot_excluded_passes(monkeypatch):
    """Both spellings, which is what the remedy tells the operator to export.

    Covering only NO_PROXY is not covered: websockets reads the lowercase one,
    so the Bridge still has to repair the environment and still warns.
    """
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("NO_PROXY", "localhost,198.51.100.193")
    monkeypatch.setenv("no_proxy", "localhost,198.51.100.193")
    assert check_proxy(_cfg()).severity is Severity.PASS


def test_no_proxy_configured_passes(monkeypatch):
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY"):
        monkeypatch.delenv(var, raising=False)
    assert check_proxy(_cfg()).severity is Severity.PASS


def test_python_check_matches_the_pinned_baseline():
    assert check_python().severity is Severity.PASS


def test_offline_preflight_needs_no_robot(monkeypatch):
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    checks = run_preflight(_cfg(), include_robot=False, include_gstreamer=False)
    assert {c.name for c in checks} == {
        "python", "proxy", "sdk", "control_app", "other_bridge", "local_asr",
    }


def test_the_shell_that_launched_us_is_not_another_bridge(monkeypatch):
    """`pgrep -f` matches command lines, and a shell that ran "reachy-claw
    serve" has that string in its own. Starting the Bridge from a script
    reported the script as a competing Bridge and refused to start."""
    import os

    from reachy_claw.core import preflight as pf

    _fake_ps(monkeypatch, pgrep=f"{os.getpid()} {os.getppid()}\n")
    assert pf.check_other_bridge().severity is pf.Severity.PASS


def test_a_real_second_bridge_is_still_blocking(monkeypatch):
    from reachy_claw.core import preflight as pf

    _fake_ps(monkeypatch, pgrep="999999\n")
    check = pf.check_other_bridge()
    assert check.severity is pf.Severity.FAIL
    assert "999999" in check.detail


def _fake_ps(monkeypatch, *, pgrep: str):
    """pgrep answers with the given pids; ps walks a real parent chain."""
    import os
    import subprocess as real

    from reachy_claw.core import preflight as pf

    class _Result:
        def __init__(self, stdout: str):
            self.stdout = stdout

    def run(argv, **_kw):
        if argv and argv[0] == "pgrep":
            return _Result(pgrep)
        return _Result(str(os.getppid()) if os.getppid() > 1 else "")

    monkeypatch.setattr(pf.subprocess, "run", run)
    monkeypatch.setattr(pf.shutil, "which", lambda _name: "/usr/bin/pgrep")


def test_media_fails_when_the_signalling_server_is_not_listening(monkeypatch):
    """The check that was green through the whole of a real failure.

    After a power cycle the daemon reported its media available, not released,
    no_media false — and the WebRTC signalling server it hands every client to
    was not listening. Asking the daemon how it feels was not enough; the port
    has to be asked directly.
    """
    from reachy_claw.core import preflight
    from reachy_claw.core.config import Config

    class _Resp:
        @staticmethod
        def json():
            return {"available": True, "released": False, "no_media": False}

    class _Session:
        def get(self, *_a, **_k):
            return _Resp()

    monkeypatch.setattr(preflight, "_session", lambda *_a, **_k: _Session())
    monkeypatch.setattr(preflight, "_listening", lambda *_a, **_k: False)

    check = preflight.check_media(Config())
    assert check.severity is preflight.Severity.FAIL
    assert "signalling" in check.detail
    # And the remedy has to be the one that actually worked.
    assert "media/release" in check.remedy and "media/acquire" in check.remedy

    monkeypatch.setattr(preflight, "_listening", lambda *_a, **_k: True)
    assert preflight.check_media(Config()).severity is preflight.Severity.PASS


class TestLocalRecognition:
    """A local recogniser configured but not installed fails in two different
    silences: as the provider nothing is heard at all, and as the fallback
    everything works until the network goes — which is exactly what `whisper`
    was doing on the Linux machine, configured everywhere, installed nowhere.
    """

    @staticmethod
    def _cfg(tmp_path, *, provider="sherpa", fallback="", model=None):
        cfg = Config()
        cfg.audio.asr_provider = provider
        cfg.audio.asr_fallback = fallback
        cfg.audio.sherpa_model = str(model) if model else str(tmp_path / "nowhere")
        cfg.audio.sherpa_refine_model = "off"
        return cfg

    @staticmethod
    def _model(tmp_path):
        directory = tmp_path / "streaming-paraformer"
        directory.mkdir()
        for name in ("encoder.onnx", "decoder.onnx", "tokens.txt"):
            (directory / name).touch()
        return directory

    def test_a_missing_model_blocks_startup_when_it_is_the_provider(self, tmp_path):
        from reachy_claw.core.preflight import check_local_asr

        got = check_local_asr(self._cfg(tmp_path))
        assert got.severity is Severity.FAIL
        assert got.remedy

    def test_a_missing_model_warns_when_it_is_only_the_fallback(self, tmp_path):
        """A warning and not a failure: the robot hears fine today. It is the
        day the network goes that this is about."""
        from reachy_claw.core.preflight import check_local_asr

        cfg = self._cfg(tmp_path, provider="doubao", fallback="sherpa")
        assert check_local_asr(cfg).severity is Severity.WARN

    def test_nothing_is_said_when_local_recognition_is_not_in_use(self, tmp_path):
        from reachy_claw.core.preflight import check_local_asr

        cfg = self._cfg(tmp_path, provider="doubao", fallback="whisper")
        got = check_local_asr(cfg)
        assert got.severity is Severity.PASS
        assert "not configured" in got.detail

    def test_turning_the_second_pass_off_is_a_decision_not_a_warning(self, tmp_path):
        from reachy_claw.core.preflight import check_local_asr

        cfg = self._cfg(tmp_path, model=self._model(tmp_path))
        got = check_local_asr(cfg)
        assert got.severity is Severity.PASS
        assert "38%" in got.detail          # what it costs, said out loud

    def test_a_model_without_its_refiner_warns_about_the_accuracy(self, tmp_path):
        from reachy_claw.core.preflight import check_local_asr

        cfg = self._cfg(tmp_path, model=self._model(tmp_path))
        cfg.audio.sherpa_refine_model = str(tmp_path / "no-sensevoice-here")
        assert check_local_asr(cfg).severity is Severity.WARN
