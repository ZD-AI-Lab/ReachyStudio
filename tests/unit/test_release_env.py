"""The release checker is usable before a robot or cloud credentials are available."""
import json
import shutil
import sqlite3
import sys

import pytest

from scripts import check_env, check_release


def test_demo_template_does_not_contact_services(monkeypatch):
    monkeypatch.setattr(check_env, "fetch", lambda *_: pytest.fail("unexpected request"))
    monkeypatch.setattr(sys, "argv", ["check_env.py"])
    assert check_env.main() == 0


def test_missing_working_db_is_not_created(tmp_path, monkeypatch):
    filename = tmp_path / "missing.db"
    monkeypatch.setattr(sys, "argv", ["check_env.py", "--db", str(filename)])
    assert check_env.main() == 1
    assert not filename.exists()


def test_cloud_requires_credentials_and_never_prints_values(monkeypatch, capsys):
    monkeypatch.delenv("DOUBAO_TTS_API_KEY", raising=False)
    monkeypatch.setattr(check_env, "fetch", lambda *_: pytest.fail("cloud request"))
    cfg, _ = check_env.read_config(None, "cloud")
    report = check_env.Report()
    check_env.cloud(report, cfg)
    assert report.failures == 4
    sentinel = "only-for-this-test"
    cfg.audio.doubao_api_key = cfg.audio.doubao_asr_api_key = cfg.model.api_key = sentinel
    report = check_env.Report()
    check_env.cloud(report, cfg)
    assert report.failures == 0
    assert sentinel not in capsys.readouterr().out


@pytest.mark.parametrize("address", ["http://example.com:8020", "http://key@localhost:8020",
                                    "http://localhost:8020?token=test", "http://127.0.0.1:bad"])
def test_only_local_addresses_without_credentials(address):
    assert check_env.local_origin(address, "") is None


def test_local_checks_real_model_files_and_capability(tmp_path, monkeypatch):
    cfg, _ = check_env.read_config(None, "local")
    cfg.audio.sherpa_model = str(tmp_path)
    cfg.audio.sherpa_refine_model = "off"
    for name in ["tokens.txt", "encoder.onnx", "decoder.onnx"]:
        (tmp_path / name).write_bytes(b"fixture")
    info = {"details": {"format": "gguf"}, "capabilities": ["completion"]}
    monkeypatch.setattr(check_env, "fetch", lambda url, body=None:
                        info if body else {"ok": True, "cuda": True})
    report = check_env.Report()
    check_env.local(report, cfg)
    assert report.failures == 1
    info["capabilities"].append("vision")
    report = check_env.Report()
    check_env.local(report, cfg)
    assert report.failures == 0
    (tmp_path / "decoder.onnx").unlink()
    cfg.agent.fallback = "direct"
    report = check_env.Report()
    check_env.local(report, cfg)
    assert report.failures == 2


def test_private_comparison_rejects_credential_in_binary(tmp_path, monkeypatch, capsys):
    root = tmp_path / "public"
    root.mkdir()
    for folder in ("examples", "music", "voices", "tests/fixtures/wake"):
        shutil.copytree(check_env.ROOT / folder, root / folder)
    private = tmp_path / "private.db"
    shutil.copyfile(check_env.SEED, private)
    sentinel = "private-test-marker-no-key-prefix"
    with sqlite3.connect(private) as db:
        db.execute("UPDATE settings SET value=?, secret=0 WHERE key='agent.openai_api_key'",
                   (json.dumps(sentinel),))
    monkeypatch.setattr(check_release, "ROOT", root)
    assert not check_release.check(private)
    (root / "image.bin").write_bytes(b"\0"+sentinel.encode())
    assert check_release.check(private)
    assert sentinel not in capsys.readouterr().out


def test_release_blocks_unreviewed_media_and_changed_wake_samples(tmp_path, monkeypatch):
    for folder in ("examples", "music", "voices", "tests/fixtures/wake"):
        shutil.copytree(check_env.ROOT / folder, tmp_path / folder)
    monkeypatch.setattr(check_release, "ROOT", tmp_path)
    assert not check_release.check()
    movie = tmp_path / "capture.MOV"
    movie.touch()
    assert check_release.check()
    movie.unlink()
    next((tmp_path / "tests/fixtures/wake").glob("*.wav")).write_bytes(b"replacement")
    assert check_release.check()
