"""The voices this robot can be.

A local voice is a recording plus what that recording says. Cloning lines the
audio up against its transcript; given the wrong words it copies a timbre and
mumbles the rhythm, which is a failure nobody can diagnose by listening. So
the transcript is not optional anywhere in this path.

The other thing these tests hold on to is that a voice is not only a sound:
songs are tagged with the voice that sang them, so changing voices changes
what the robot can sing. Somebody who switches has to be told that, at the
moment they switch, rather than finding out when the robot refuses to sing.
"""

from __future__ import annotations

import shutil
import wave

import numpy as np
import pytest
from starlette.testclient import TestClient

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import LEGACY_VOICE, Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.voices import VoiceLibrary
from reachy_claw.web.app import create_app

HAS_FFMPEG = shutil.which("ffmpeg") is not None


def _wav(seconds: float, rate: int = 24000) -> bytes:
    """A tone, as a WAV file, for uploading."""
    import io

    tone = (np.sin(np.linspace(0, seconds * 440 * 2 * np.pi,
                               int(rate * seconds))) * 8000).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(tone.tobytes())
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path):
    store = SettingsStore(tmp_path / "t.db")
    store.set_many({"voice.directory": str(tmp_path / "voices"),
                    "music.directory": str(tmp_path / "music")}, secrets=set())
    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    with TestClient(create_app(store, controller)) as c:
        c.portal.call(controller.start)
        c.store = store
        yield c
        c.portal.call(controller.stop)
    store.close()


# -- the library ---------------------------------------------------------

def test_a_voice_remembers_what_its_recording_says(tmp_path):
    """The transcript is half the input to cloning, so it lives in the row
    rather than in somebody's memory of which file was which."""
    store = SettingsStore(tmp_path / "t.db")
    library = VoiceLibrary(store)
    voice = library.add(name="小智", said="希望你以后能够做的比我还好呦。",
                        seconds=4.2, source="ref.wav")

    got = library.get(voice.id)
    assert got is not None
    assert got.said == "希望你以后能够做的比我还好呦。"
    assert [v.id for v in library.all()] == [voice.id]
    assert library.remove(voice.id) is True
    assert library.get(voice.id) is None
    store.close()


def test_an_older_database_gains_the_table(tmp_path):
    """The promise every table here makes: a file written by an older build
    keeps working, and nothing is asked of the person holding it."""
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL,"
                " secret INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL)")
    old.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    old.commit()
    old.close()

    store = SettingsStore(path)
    assert VoiceLibrary(store).all() == []
    store.close()


def test_the_builtin_cosyvoice_voice_can_be_restored_without_deleting_a_clone(client):
    clone = VoiceLibrary(client.store).add(
        name="试验音色", said="用来克隆的参考句", seconds=5.0,
    )
    client.store.set_many({"voice.profile": clone.id}, secrets=set())

    listed = client.get("/api/voices").json()
    assert listed["default"]["id"] == "robot"
    assert not listed["default"]["current"]

    switched = client.post("/api/voices/robot/use").json()
    assert switched["ok"] is True
    assert client.get("/api/config").json()["settings"]["voice.profile"]["value"] == "robot"
    assert VoiceLibrary(client.store).get(clone.id) is not None
    assert client.get("/api/voices").json()["default"]["current"]


def test_legacy_profile_uses_the_builtin_cosyvoice_voice_when_clones_exist():
    from reachy_claw.mcp.server import _one_tts

    config = Config()
    config.voice.profile = LEGACY_VOICE
    assert _one_tts(config, "cosyvoice").name == "cosyvoice:robot"


def test_fast_reference_can_be_enabled_and_restored_without_changing_voice_identity(client, monkeypatch):
    import httpx

    voice = VoiceLibrary(client.store).add(name="声音", said="原录音全文", seconds=15)
    sent = []

    async def register(_client, url, *, json):
        sent.append(json)
        return httpx.Response(200, json={"ok": True,
            "reference_seconds": json.get("reference_seconds", 0)})

    monkeypatch.setattr(httpx.AsyncClient, "post", register)
    reply = client.post(f"/api/voices/{voice.id}/use", json={"reference_seconds": 3.5})
    assert reply.json()["ok"] is True
    assert sent[-1]["reference_seconds"] == 3.5
    assert sent[-1]["said"] == voice.said
    assert VoiceLibrary(client.store).get(voice.id).reference_seconds == 3.5
    assert client.get("/api/voices").json()["current"] == voice.id

    restored = client.post(f"/api/voices/{voice.id}/use", json={"reference_seconds": 0})
    assert restored.json()["ok"] is True
    assert sent[-1].get("reference_seconds", 0) == 0
    assert VoiceLibrary(client.store).get(voice.id).reference_seconds == 0


def test_fast_reference_is_not_saved_when_an_older_service_ignores_it(client, monkeypatch):
    import httpx

    voice = VoiceLibrary(client.store).add(name="声音", said="原录音全文", seconds=15)

    async def old_service(_client, url, *, json):
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx.AsyncClient, "post", old_service)
    reply = client.post(f"/api/voices/{voice.id}/use", json={"reference_seconds": 3.5})
    assert reply.json()["ok"] is False
    assert "不支持快速参考" in reply.json()["error"]["message"]
    assert VoiceLibrary(client.store).get(voice.id).reference_seconds == 0
    assert client.get("/api/voices").json()["current"] != voice.id


def test_reference_mode_survives_reopening_an_old_voice_database(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE voices (id TEXT PRIMARY KEY, name TEXT, said TEXT, "
               "seconds REAL, source TEXT, added_at REAL)")
    db.execute("INSERT INTO voices VALUES ('old', '声音', '录音全文', 15, 'ref.wav', 1)")
    db.commit()
    db.close()
    with SettingsStore(path) as store:
        library = VoiceLibrary(store)
        assert library.get("old").reference_seconds == 0
        library.set_reference_seconds("old", 3.5)
    with SettingsStore(path) as store:
        restored = VoiceLibrary(store).get("old")
        assert restored.reference_seconds == 3.5
        assert restored.said == "录音全文" and restored.seconds == 15


# -- the page ------------------------------------------------------------

@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_a_recording_without_its_words_is_refused(client):
    """The mistake this catches is the one everybody makes: upload the audio,
    skip the text. It cannot be caught later — the clone simply comes out
    wrong, and nothing says why."""
    reply = client.post("/api/voices", files={"file": ("ref.wav", _wav(5.0))},
                        data={"name": "小智"})
    assert reply.json()["ok"] is False
    assert "说的是什么" in reply.json()["error"]


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_a_recording_too_short_to_clone_from_is_refused(client):
    """Said at upload rather than discovered at playback: a two-second clip
    produces a thin, wrong voice, and the person who recorded it would have no
    reason to suspect the length."""
    reply = client.post("/api/voices", files={"file": ("ref.wav", _wav(1.2))},
                        data={"name": "太短", "said": "你好"})
    assert reply.json()["ok"] is False
    assert "太短" in reply.json()["error"]


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_a_voice_arrives_with_its_recording_beside_it(client, tmp_path):
    reply = client.post("/api/voices", files={"file": ("ref.wav", _wav(5.0))},
                        data={"name": "小智", "said": "希望你以后能够做的比我还好呦。"})
    payload = reply.json()
    assert payload["ok"] is True
    voice = payload["voice"]
    assert voice["said"] == "希望你以后能够做的比我还好呦。"
    assert (tmp_path / "voices" / f"{voice['id']}.wav").exists(), (
        "the row was written and the recording was not")

    listed = client.get("/api/voices").json()
    assert [v["id"] for v in listed["voices"]] == [voice["id"]]
    assert listed["voices"][0]["current"] is False


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_switching_to_a_voice_the_service_never_heard_of_is_refused(client):
    """Half-applying this would point the robot at a voice the synthesiser
    cannot produce, and the next thing anybody would hear is the fallback
    voice with no explanation. The profile moves only after the service has
    the recording."""
    uploaded = client.post(
        "/api/voices", files={"file": ("ref.wav", _wav(5.0))},
        data={"name": "小智", "said": "希望你以后能够做的比我还好呦。"}).json()["voice"]

    # The synthesis service is a container this test does not have, which is
    # the case worth pinning: what happens when it is not there.
    reply = client.post(f"/api/voices/{uploaded['id']}/use")
    got = reply.json()
    # Without a service the switch is refused rather than half-applied: the
    # robot must not be pointed at a voice the synthesiser has never heard of.
    assert got["ok"] is False
    assert client.get("/api/config").json()["settings"]["voice.profile"]["value"] \
        != uploaded["id"], "the profile changed while the service was unreachable"


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_the_voice_in_use_cannot_be_deleted(client):
    uploaded = client.post(
        "/api/voices", files={"file": ("ref.wav", _wav(5.0))},
        data={"name": "小智", "said": "希望你以后能够做的比我还好呦。"}).json()["voice"]
    client.store.set_many({"voice.profile": uploaded["id"]}, secrets=set())

    refused = client.delete(f"/api/voices/{uploaded['id']}").json()
    assert refused["ok"] is False
    assert "现在的声音" in refused["error"]


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_the_song_upload_offers_the_voices_a_song_can_belong_to(client):
    """Reported from the console: uploading a song had no voice field at all,
    so every upload was silently stamped with whatever voice happened to be
    in use. That made two ordinary things impossible — filing an instrumental
    under no voice, and uploading for a voice other than the current one."""
    uploaded = client.post(
        "/api/voices", files={"file": ("ref.wav", _wav(5.0))},
        data={"name": "小智", "said": "希望你以后能够做的比我还好呦。"}).json()["voice"]

    offered = client.get("/api/music").json()["voices"]
    by_id = {v["id"]: v for v in offered}
    assert uploaded["id"] in by_id, "a cloned voice can be sung for"
    assert LEGACY_VOICE in by_id, (
        "the voice in use has no row of its own, and it is the common answer")
    assert by_id[LEGACY_VOICE]["current"] is True


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_a_song_can_be_filed_under_a_voice_that_is_not_the_current_one(client, tmp_path):
    """Uploading for a voice before switching to it: the songs have to be
    there when the switch happens, or the first thing the new voice does is
    refuse to sing."""
    other = client.post(
        "/api/voices", files={"file": ("ref.wav", _wav(5.0))},
        data={"name": "小智", "said": "希望你以后能够做的比我还好呦。"}).json()["voice"]

    mine = client.post("/api/music", files={"file": ("a.wav", _wav(1.0, 16000))},
                       data={"emotion": "happy", "kind": "song",
                             "voice": other["id"]}).json()
    assert mine["ok"] is True, mine
    anyones = client.post("/api/music", files={"file": ("b.wav", _wav(1.0, 16000))},
                          data={"emotion": "happy", "kind": "bgm",
                                "voice": ""}).json()
    assert anyones["ok"] is True, anyones

    filed = {t["id"]: t["voice"] for t in client.get("/api/music").json()["tracks"]}
    assert filed[mine["track"]["id"]] == other["id"]
    assert filed[anyones["track"]["id"]] == "", "an instrumental belongs to nobody"


@pytest.mark.skipif(not HAS_FFMPEG, reason="uploading decodes with ffmpeg")
def test_a_song_cannot_be_filed_under_a_voice_nobody_has(client):
    """A song tagged with a voice that does not exist simply never plays, and
    nothing in the library says why. Refuse at the upload instead."""
    refused = client.post("/api/music", files={"file": ("a.wav", _wav(1.0, 16000))},
                          data={"emotion": "happy", "kind": "song",
                                "voice": "nobody"}).json()
    assert refused["ok"] is False
    assert "nobody" in refused["error"]
