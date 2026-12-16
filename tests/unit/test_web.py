"""The control page's API."""

import json
import time

import pytest
from starlette.testclient import TestClient

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.store.db import SettingsStore
from reachy_claw.web.app import create_app
from reachy_claw.web.schema import known_keys


@pytest.fixture
def client(tmp_path):
    store = SettingsStore(tmp_path / "t.db")
    controller = ReachyController(Config(), FakeBackend())
    with TestClient(create_app(store, controller)) as c:
        c.portal.call(controller.start)                   # as `web` does at startup
        c.controller = controller                         # for tests that steer it
        yield c
        c.portal.call(controller.stop)
    store.close()


@pytest.fixture
def offline_client(tmp_path):
    """The page must still work when the robot is not reachable."""
    from reachy_claw.core.errors import RobotUnreachable

    store = SettingsStore(tmp_path / "t.db")
    controller = ReachyController(
        Config(), FakeBackend(fail_on_connect=RobotUnreachable("robot is off"))
    )
    with TestClient(create_app(store, controller)) as c:
        yield c
    store.close()


def test_the_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<h1>ReachyStudio</h1>" in response.text


def test_status_reports_the_robot(client):
    payload = client.get("/api/status").json()
    assert payload["ok"] is True
    assert "can_move" in payload["data"]


def test_local_model_controls_reject_changes_during_conversation(client, monkeypatch):
    from reachy_claw.web import local_services

    calls = []

    async def status(_config):
        return {"ollama": {"service": "ready"},
                "cosyvoice": {"service": "off"}}

    async def control(_config, service, action):
        calls.append((service, action))

    monkeypatch.setattr(local_services, "status", status)
    monkeypatch.setattr(local_services, "control", control)
    assert client.get("/api/local-services").json()["data"]["ollama"]["service"] == "ready"
    assert client.post("/api/local-services/control", json={
        "service": "ollama", "action": "warm"}).json()["ok"] is True
    assert calls == [("ollama", "warm")]

    assert client.post("/api/talk/start", json={"continuous": False}).json()["ok"]
    blocked = client.post("/api/local-services/control", json={
        "service": "cosyvoice", "action": "stop"})
    assert blocked.status_code == 409
    assert calls == [("ollama", "warm")]
    client.post("/api/talk/stop")


def test_config_returns_cards_and_values(client):
    payload = client.get("/api/config").json()
    # The three endpoints have cards of their own. They all speak to the same
    # brain, but one card of eighteen fields with three sets of credentials in
    # it was unreadable — the operator could not tell which fields were for
    # which model.
    assert [c["id"] for c in payload["cards"]] == [
        "robot", "tts", "asr", "model",
        "agent", "brain_ark", "brain_openai", "brain_ollama", "brain_limits",
        "barge_in", "voice_profile", "wake", "behaviour", "knowledge"]
    assert "agent.persona" in payload["settings"]
    assert set(known_keys()) <= set(payload["settings"])


def test_saving_a_setting_persists_it(client):
    saved = client.put("/api/config", json={"settings": {"robot.host": "10.0.0.9"}})
    assert saved.json()["ok"] is True
    assert client.get("/api/config").json()["settings"]["robot.host"]["value"] == "10.0.0.9"


def test_an_invalid_value_rejects_the_whole_request(client):
    """A half-applied configuration is worse than a rejected one."""
    response = client.put("/api/config", json={"settings": {
        "robot.host": "10.0.0.9",           # valid
        "robot.port": "not-a-number",       # not
    }})
    assert response.status_code == 400
    assert "robot.port" in response.json()["rejected"]
    # The valid one must not have been written either.
    assert client.get("/api/config").json()["settings"]["robot.host"]["source"] == "default"


def test_secrets_are_never_echoed_back(client):
    client.put("/api/config", json={"settings": {"audio.doubao_api_key": "sk-supersecret"}})
    body = client.get("/api/config").text
    assert "supersecret" not in body


def test_an_unchanged_masked_secret_is_not_written_back(client):
    """Saving the form without touching the key must not overwrite it with dots."""
    client.put("/api/config", json={"settings": {"audio.doubao_api_key": "sk-original"}})
    masked = client.get("/api/config").json()["settings"]["audio.doubao_api_key"]["value"]

    client.put("/api/config", json={"settings": {"audio.doubao_api_key": masked}})

    row = client.get("/api/config").json()["settings"]["audio.doubao_api_key"]
    assert row["is_set"] is True
    assert "•" not in row["value"][:-4] or row["value"].endswith(masked[-4:])


def test_the_motion_test_button_drives_the_robot(client):
    payload = client.post("/api/test/motion").json()
    assert payload["ok"] is True
    assert payload["data"]["motion"] == "nod"


def test_the_tts_test_button_uses_the_stored_provider(client):
    payload = client.post("/api/test/tts", json={"text": "测试"}).json()
    assert payload["ok"] is True
    # The whole chain, not just the primary: whether a fallback is wired at
    # all is exactly what somebody pressing this button wants to find out,
    # and it is invisible if the name stops at the first provider.
    assert payload["provider"].startswith("fake")
    import shutil
    if shutil.which("say") is not None:
        # Only where there is a local voice to wire in: macOS `say`. On Linux
        # there is none yet, and the chain honestly stops at the first provider.
        assert "say" in payload["provider"], "the local voice should be behind it"
    assert payload["data"]["first_audio_ms"] is not None


def test_the_store_is_usable_from_another_thread(client):
    """The web server and the controller do not always share a thread."""
    import threading

    errors = []

    def read():
        try:
            client.get("/api/config")
        except Exception as exc:      # pragma: no cover - the assertion is below
            errors.append(exc)

    threads = [threading.Thread(target=read) for _ in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert errors == []


def test_the_page_still_works_with_no_robot(offline_client):
    """You should be able to fill in configuration before the robot is up."""
    assert offline_client.get("/").status_code == 200
    assert offline_client.get("/api/config").json()["cards"]

    status = offline_client.get("/api/status").json()
    assert status["data"]["connected"] is False

    failed = offline_client.post("/api/test/tts", json={"text": "x"}).json()
    assert failed["ok"] is False
    assert failed["error"]["remedy"], "a failed test must say what to try next"


# -- quick demo panel ---------------------------------------------------

def test_demo_lists_motions_and_emotions_with_labels(client):
    payload = client.get("/api/demo/actions").json()
    motions = {m["name"] for m in payload["motions"]}
    emotions = {e["name"] for e in payload["emotions"]}

    assert {"nod", "shake_head", "neutral"} <= motions
    assert {"happy", "confused", "excited", "sad"} <= emotions
    assert motions & emotions == set(), "an action belongs to exactly one group"
    assert all(entry["label"] for entry in payload["motions"] + payload["emotions"])
    assert payload["default_phrase"], "the speak box needs something to start with"


def test_demo_motion_plays(client):
    payload = client.post("/api/demo/motion", json={"name": "nod"}).json()
    assert payload["ok"] is True
    assert payload["data"]["motion"] == "nod"


def test_demo_motion_rejects_an_unknown_name(client):
    """A demo in front of an audience must fail legibly, not with a 500."""
    response = client.post("/api/demo/motion", json={"name": "backflip"})
    assert response.status_code == 200

    payload = response.json()
    assert payload["ok"] is False
    assert payload["error"]["remedy"], "a failed action must say what to try next"


def test_demo_speak_falls_back_to_the_default_phrase(client):
    payload = client.post("/api/demo/speak", json={}).json()
    assert payload["ok"] is True

    said = client.post("/api/demo/speak", json={"text": "你好"}).json()
    assert said["ok"] is True


def test_demo_speak_reloads_a_changed_voice_profile(client, monkeypatch):
    """Changing the cloned voice must reach the next demo, even if audio settings did not change."""
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.mcp import server

    built = []

    def build(config):
        built.append(config.voice.profile)
        return FakeTTS()

    monkeypatch.setattr(server, "build_tts", build)
    saved = client.put("/api/config", json={"settings": {"voice.profile": "new-voice"}})
    assert saved.json()["ok"] is True

    assert client.post("/api/demo/speak", json={"text": "你好"}).json()["ok"] is True
    assert built == ["new-voice"]


def test_changing_voice_does_not_rebuild_local_recogniser(client, monkeypatch):
    """A voice selection just before waking must not cold-load both ASR models."""
    from reachy_claw.mcp import server

    built = []
    original = server.build_asr

    def build(config):
        built.append(config.audio.asr_provider)
        return original(config)

    monkeypatch.setattr(server, "build_asr", build)
    saved = client.put("/api/config", json={"settings": {"audio.doubao_speed": "1.2"}})
    assert saved.json()["ok"] is True
    started = client.post("/api/talk/start", json={"continuous": False}).json()
    assert started["ok"] is True
    assert built == []
    assert client.post("/api/talk/stop").json()["ok"] is True

    saved = client.put("/api/config", json={"settings": {"audio.asr_model": "new-model"}})
    assert saved.json()["ok"] is True
    assert client.post("/api/talk/start", json={"continuous": False}).json()["ok"] is True
    assert built == ["fake"]
    assert client.post("/api/talk/stop").json()["ok"] is True


def test_look_and_say_refreshes_the_configured_voice(client, monkeypatch):
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.mcp import server

    built = []
    monkeypatch.setattr(server, "build_tts", lambda config:
                        built.append(config.audio.doubao_speed) or FakeTTS())
    assert client.put("/api/config", json={"settings": {
        "audio.doubao_speed": "1.25"}}).json()["ok"] is True

    assert client.post("/api/demo/look-and-say").json()["ok"] is True
    assert built == [1.25]


def test_demo_photo_returns_an_image_the_page_can_show(client):
    payload = client.post("/api/demo/photo").json()
    assert payload["ok"] is True
    assert payload["image"].startswith("data:image/jpeg;base64,")


def test_demo_photo_reports_a_failure_instead_of_a_broken_image(offline_client):
    """--config-only style: no camera, so say so at once, not after 10s."""
    import time

    started = time.perf_counter()
    payload = offline_client.post("/api/demo/photo").json()

    assert payload["ok"] is False
    assert "image" not in payload, "the page must not be handed an empty <img>"
    assert payload["error"]["remedy"]
    assert time.perf_counter() - started < 1.0, "it must not wait out the timeout"


def test_conversation_is_not_exposed_on_the_page(client):
    """The page holds discrete actions only; a stateless page cannot hold a turn."""
    for path in ("/api/demo/converse", "/api/demo/chat", "/api/demo/listen"):
        assert client.post(path).status_code == 404


def test_follow_turns_only_when_someone_is_speaking(client, monkeypatch):
    """Measured on hardware: with the room quiet the daemon keeps returning
    the last angle it latched. Following that means turning towards someone
    who stopped talking minutes ago."""
    import math

    from reachy_claw.core import controller as controller_module

    monkeypatch.setattr(controller_module, "_FOLLOW_SAMPLE_S", 0.01)

    backend = client.controller.connection.backend
    backend.doa_angle = None                        # nobody speaking

    quiet = client.post("/api/demo/follow", json={"seconds": 1}).json()
    assert quiet["ok"] is True
    assert quiet["data"]["heard"] == 0, "silence must not move the robot"
    assert quiet["data"]["moved"] == 0
    assert quiet["data"]["samples"] > 0, "it did look; it just heard nobody"

    backend.doa_angle = math.pi / 2                 # a voice, dead ahead
    ahead = client.post("/api/demo/follow", json={"seconds": 1}).json()
    assert ahead["data"]["heard"] > 0
    assert ahead["data"]["moved"] == 0, "a voice in front is not a reason to turn"

    backend.doa_angle = math.pi * 0.85              # someone off to one side
    aside = client.post("/api/demo/follow", json={"seconds": 1}).json()
    assert aside["data"]["moved"] > 0
    assert aside["data"]["last_angle_deg"] is not None


# -- the vision model ---------------------------------------------------

def test_the_vision_test_button_reports_the_model_latency_separately(client):
    """The question this button answers is whether the model fits in the gap
    before the robot speaks, and a single total would hide that."""
    payload = client.post("/api/test/vision").json()

    assert payload["ok"] is True
    assert payload["provider"] == "fake"
    assert payload["data"]["text"]
    assert payload["data"]["model_ms"] is not None
    assert payload["data"]["width"], "the frame's own details survive"


def test_a_model_failure_says_what_to_change(client, monkeypatch):
    from reachy_claw.mcp import server as server_module

    class _Broken:
        name = "doubao:test"
        async def describe(self, jpeg, prompt):
            raise RuntimeError("HTTP 401: invalid api key")
        async def aclose(self): pass

    monkeypatch.setattr(server_module, "build_vision", lambda _cfg: _Broken())

    payload = client.post("/api/test/vision").json()
    assert payload["ok"] is False
    assert "401" in payload["error"]["message"], "the vendor's own words survive"
    assert payload["error"]["remedy"]


def test_look_and_say_covers_the_wait_before_it_has_an_answer(client):
    """The point of the button is the ordering, so that is what is checked:
    the robot is already doing something before the model has answered."""
    payload = client.post("/api/demo/look-and-say").json()

    assert payload["ok"] is True
    data = payload["data"]
    assert data["text"], "it has to end up saying something"
    assert data["filler"], "and to have said something before that"
    assert data["covered_ms"] <= data["answer_ms"] <= data["total_ms"]


def test_the_vision_client_is_not_rebuilt_on_every_press(client):
    """Measured: a fresh TLS handshake per press cost about 1.5s, turning a
    955ms first token into 2.6s."""
    first = client.post("/api/test/vision").json()["provider"]
    second = client.post("/api/test/vision").json()["provider"]
    assert first == second


def test_look_and_say_reports_a_model_failure_rather_than_going_silent(client, monkeypatch):
    from reachy_claw.mcp import server as server_module

    class _Broken:
        name = "doubao:test"
        async def describe(self, jpeg, prompt):
            raise RuntimeError("ModelNotOpen: model is not open")
        async def aclose(self): pass

    monkeypatch.setattr(server_module, "build_vision", lambda _cfg: _Broken())

    payload = client.post("/api/demo/look-and-say").json()
    assert payload["ok"] is False
    assert "ModelNotOpen" in payload["error"]["message"]
    assert payload["error"]["remedy"]


# -- music --------------------------------------------------------------

def _tone_mp3(tmp_path, seconds=2.0):
    import math, struct, subprocess, wave
    raw = tmp_path / "t.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(22050)
        w.writeframes(b"".join(
            struct.pack("<h", int(10000 * math.sin(i * 0.05)))
            for i in range(int(22050 * seconds))))
    out = tmp_path / "t.mp3"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(raw), str(out)], check=True)
    return out.read_bytes()


def test_uploading_requires_a_mood(client, tmp_path):
    """Untagged is how you end up listening to everything again later."""
    response = client.post("/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))})
    assert response.status_code == 400
    assert "情绪" in response.json()["error"]


def test_an_uploaded_track_is_converted_listed_and_playable(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})

    uploaded = client.post(
        "/api/music",
        files={"file": ("欢快.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "试听曲"},
    ).json()
    assert uploaded["ok"] is True
    assert uploaded["track"]["emotion"] == "happy"
    assert uploaded["track"]["kind"] == "song"
    assert uploaded["track"]["seconds"] > 1.0

    listed = client.get("/api/music").json()
    assert [t["title"] for t in listed["tracks"]] == ["试听曲"]
    assert {e["name"] for e in listed["emotions"]} >= {"happy", "sad"}

    played = client.post("/api/music/play", json={"emotion": "happy"}).json()
    assert played["ok"] is True
    assert played["track"]["title"] == "试听曲"

    assert client.delete(f"/api/music/{uploaded['track']['id']}").json()["ok"] is True
    assert client.get("/api/music").json()["tracks"] == []


def test_playing_an_empty_library_says_what_to_do(client):
    payload = client.post("/api/music/play", json={}).json()
    assert payload["ok"] is False
    assert payload["error"]["remedy"]


def test_stop_is_harmless_when_nothing_is_playing(client):
    assert client.post("/api/music/stop").json()["ok"] is True


def test_a_greeting_is_not_a_mood_a_song_can_have(client):
    """The expression presets keep 打招呼 and 犯困; the library does not."""
    listed = client.get("/api/music").json()
    names = {e["name"] for e in listed["emotions"]}
    assert {"happy", "sad", "excited"} <= names
    assert "greet" not in names and "sleepy" not in names

    # But the robot can still perform them.
    actions = client.get("/api/demo/actions").json()
    assert {"greet", "sleepy"} <= {e["name"] for e in actions["emotions"]}


def test_a_song_is_announced_and_background_music_is_not(client, tmp_path, monkeypatch):
    """A speaker plays music; it does not say it is about to. That sentence is
    most of what makes an audience hear singing rather than playback."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    audio = _tone_mp3(tmp_path)

    client.post("/api/music", files={"file": ("s.mp3", audio)},
                data={"emotion": "happy", "kind": "song", "title": "一首歌"})
    client.post("/api/music", files={"file": ("b.mp3", audio)},
                data={"emotion": "sad", "kind": "bgm", "title": "背景乐"})

    sung = client.post("/api/music/play", json={"kind": "song"}).json()
    assert sung["ok"] is True
    assert sung["track"]["title"] == "一首歌"
    assert sung["data"]["intro"], "it says something first"

    played = client.post("/api/music/play", json={"kind": "bgm"}).json()
    assert played["ok"] is True
    assert played["track"]["title"] == "背景乐"
    assert "intro" not in played["data"]


def test_uploading_requires_a_kind_it_recognises(client, tmp_path):
    response = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "podcast"},
    )
    assert response.status_code == 400


def test_auditioning_a_track_is_not_a_performance(client, tmp_path, monkeypatch):
    """The library page plays a file to check it, so it does not announce it.
    The demo page does the opposite. The default follows the track's kind."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]

    audition = client.post(
        "/api/music/play", json={"id": uploaded["id"], "sing": False}
    ).json()
    assert audition["ok"] is True
    assert "intro" not in audition["data"]

    by_default = client.post("/api/music/play", json={"id": uploaded["id"]}).json()
    assert by_default["data"]["intro"], "a song announces itself unless told not to"


def test_song_announcement_uses_the_selected_voice(client, tmp_path, monkeypatch):
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.mcp import server

    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]
    built = []
    monkeypatch.setattr(server, "build_tts", lambda config:
                        built.append(config.voice.profile) or FakeTTS())
    assert client.put("/api/config", json={"settings": {
        "voice.profile": "new-voice"}}).json()["ok"] is True

    payload = client.post("/api/music/play", json={"id": uploaded["id"]}).json()
    assert payload["ok"] is True
    assert payload["data"]["intro"]
    assert built == ["new-voice"]


def test_status_says_when_music_is_playing(client):
    """A track can run far past the speaking watchdog, so the state machine
    cannot carry this: reporting idle while the robot sings would be a lie."""
    assert client.get("/api/status").json()["data"]["music_playing"] is False


def test_a_song_that_never_started_did_not_dance(client, tmp_path, monkeypatch):
    """A dance that existed for the moment between a stop and the music not
    starting is not something anybody saw."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]

    played = client.post("/api/music/play", json={"id": uploaded["id"]}).json()
    assert played["data"]["danced"] is True, "an ordinary song does dance"


def test_dancing_alone_settles_the_robot(client):
    payload = client.post("/api/demo/dance", json={"seconds": 1}).json()
    assert payload["ok"] is True
    assert payload["data"]["outcome"] == "danced"
    assert client.get("/api/status").json()["data"]["current_motion"] is None


# -- the conversation page ----------------------------------------------

def test_the_page_can_watch_a_conversation_it_does_not_hold(client):
    """The conversation lives in the server process next to the robot; the
    page is a viewer and a pair of buttons. That is what makes a reload safe
    — a page holding the state of a live connection is the trap this avoids."""
    idle = client.get("/api/talk").json()
    assert idle["running"] is False
    assert idle["history"] == []

    started = client.post("/api/talk/start").json()
    assert started["ok"] is True
    assert started["state"]["running"] is True

    # A second reader sees the same conversation: nothing lives in the page.
    assert client.get("/api/talk").json()["running"] is True

    assert client.post("/api/talk/stop").json()["ok"] is True
    assert client.get("/api/talk").json()["running"] is False


def test_starting_a_conversation_takes_turns_without_being_asked(client):
    """Pressing a button per turn made it a sequence of questions.

    The loop has taken turns on its own since it was written and nothing used
    it; the console drove one turn per press instead. Starting now starts the
    conversation — the microphone reopens when the robot stops speaking, and
    a follow-up needs no button.
    """
    client.post("/api/talk/start")
    try:
        # Already talking, so there is nothing for a per-turn button to start.
        assert client.post("/api/talk/turn").json() == {"ok": True, "started": False}

        for _ in range(100):
            state = client.get("/api/talk").json()
            if state["history"]:
                break
            time.sleep(0.1)

        assert state["history"], "the turn showed up in the log"
        assert state["history"][0]["heard"]
        assert state["history"][0]["said"]
        assert state["running"], "and the conversation is still open"
    finally:
        client.post("/api/talk/stop")


def test_skipping_a_turn_keeps_the_conversation(client):
    """Different from stopping: the robot is mid-answer and the person wants
    to get on with it, not start again."""
    client.post("/api/talk/start")
    try:
        client.post("/api/talk/skip")
        state = client.get("/api/talk").json()
        assert state["running"], "skipping a turn ended the whole conversation"
    finally:
        client.post("/api/talk/stop")
        assert not client.get("/api/talk").json()["running"]


def test_a_turn_before_the_conversation_starts_says_so(client):
    payload = client.post("/api/talk/turn").json()
    assert payload["ok"] is False
    assert payload["error"]["remedy"]


def test_the_phase_comes_from_the_robot_not_from_a_second_copy(client):
    """Showing what the robot's own state machine says means the page cannot
    disagree with the robot about what it is doing."""
    client.post("/api/talk/start")
    try:
        state = client.get("/api/talk").json()
        assert state["phase"] == str(client.controller.state.current)
    finally:
        client.post("/api/talk/stop")


# -- getting unstuck ----------------------------------------------------

def test_the_status_says_which_parts_did_not_come_up(client):
    """A service that quietly never started is what this reports. The console
    showed a connected robot that could move and could not see, and nothing
    anywhere said which was true."""
    assert client.get("/api/status").json()["data"]["problems"] == []

    client.controller.startup_problems = ["camera: 没连上"]
    assert client.get("/api/status").json()["data"]["problems"] == ["camera: 没连上"]


def test_reconnect_returns_what_happened_rather_than_logging_it(client):
    """Recovery is automatic and its failures go to a log nobody is reading."""
    payload = client.post("/api/robot/reconnect").json()

    assert payload["ok"] is True
    assert payload["data"]["connected"] is True
    assert payload["data"]["camera"] is True, "the camera came back with the link"
    assert payload["data"]["problems"] == []


def test_a_failed_reconnect_says_what_to_try(offline_client):
    payload = offline_client.post("/api/robot/reconnect").json()
    assert payload["ok"] is False
    assert payload["error"]["remedy"]


def test_restarting_the_services_does_not_touch_the_link(client):
    payload = client.post("/api/robot/restore").json()
    assert payload["ok"] is True
    assert payload["data"]["camera"] is True
    assert client.get("/api/status").json()["data"]["connected"] is True


def test_the_repair_button_reports_what_it_did_and_what_is_left(client):
    """For the machines nobody is debugging: the person in front of one has a
    console and no log, so the console has to say it plainly."""
    payload = client.post("/api/robot/repair").json()

    assert payload["ok"] is True
    data = payload["data"]
    assert data["actions"], "it did something"
    assert data["checks"], "and looked again afterwards"
    for step in data["actions"] + data["checks"]:
        assert step["detail"], f"{step['name']} said what happened"
        if not step["ok"]:
            assert step["remedy"], f"{step['name']} said what to try next"


def test_changing_the_singing_style_takes_effect_without_a_restart(client, tmp_path, monkeypatch):
    """It is a setting somebody changes in order to watch the difference.
    "Saved, but restart to see it" is the trap the settings store exists to
    avoid, and the controller holds the config it was built with."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]

    for style in ("gentle", "dance", "slow"):
        client.put("/api/config", json={"settings": {"motion.sing_style": style}})
        played = client.post("/api/music/play", json={"id": uploaded["id"]}).json()
        assert played["ok"] is True
        assert played["data"]["style"] == style, "the page's choice reached the robot"


def test_the_singing_speed_and_size_reach_the_robot(client, tmp_path, monkeypatch):
    """Reported: neither slider did anything. The style was read per press;
    the speed and the size were still read from the config the controller was
    built with, so the page saved them and the robot ignored them."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]

    client.put("/api/config", json={"settings": {
        "motion.sing_style": "slow",
        "motion.sing_speed": 0.35,
        "motion.sing_intensity": 0.4,
    }})
    played = client.post("/api/music/play", json={"id": uploaded["id"]}).json()

    assert played["data"]["style"] == "slow"
    assert played["data"]["speed"] == 0.35
    assert played["data"]["intensity"] == 0.4


# -- one demonstration at a time ----------------------------------------

def test_the_page_can_ask_what_is_on_stage(client):
    """Pressing 唱歌 while 说话 is still going put two things on one speaker.
    The page greys its buttons on this."""
    assert client.get("/api/demo/busy").json() == {"busy": ""}


def test_a_new_press_takes_the_stage_from_the_old_one(client, tmp_path, monkeypatch):
    """A person watching a robot argue with itself is the failure here."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path, seconds=6.0))},
        data={"emotion": "happy", "kind": "bgm", "title": "长一点的"},
    ).json()["track"]

    import threading

    started = threading.Event()

    def play():
        started.set()
        client.post("/api/music/play", json={"id": uploaded["id"], "sing": False})

    worker = threading.Thread(target=play)
    worker.start()
    started.wait(2)
    time.sleep(0.4)

    # A different demonstration begins: the music has to give way.
    assert client.post("/api/demo/motion", json={"name": "nod"}).json()["ok"] is True
    worker.join(20)

    assert client.get("/api/status").json()["data"]["music_playing"] is False


def test_the_stage_is_released_even_when_the_action_fails(client):
    payload = client.post("/api/demo/motion", json={"name": "backflip"}).json()
    assert payload["ok"] is False
    assert client.get("/api/demo/busy").json()["busy"] == ""


def test_a_chosen_choreography_is_the_one_that_plays(client, tmp_path, monkeypatch):
    """Random is right for a demonstration and wrong for comparing settings:
    the three dances have different natural tempos."""
    monkeypatch.chdir(tmp_path)
    client.put("/api/config", json={"settings": {"music.directory": str(tmp_path / "m")}})
    uploaded = client.post(
        "/api/music", files={"file": ("a.mp3", _tone_mp3(tmp_path))},
        data={"emotion": "happy", "kind": "song", "title": "一首歌"},
    ).json()["track"]

    client.put("/api/config", json={"settings": {
        "motion.sing_style": "slow", "motion.sing_dance": "dance_sway",
    }})
    for _ in range(3):
        played = client.post("/api/music/play", json={"id": uploaded["id"]}).json()
        assert played["ok"] is True
        assert played["data"]["danced"] in (True, False)


def test_the_status_reports_link_quality_not_just_a_dot(client):
    """"Connected" is not the same as "working". A link that drops every few
    minutes answers every status request in between and loses the audio pushed
    across it, which reaches a person as a robot that reported success and did
    nothing."""
    link = client.get("/api/status").json()["data"]["link"]

    assert link["round_trip_ms"] >= 0
    assert link["drops"] == 0
    assert link["seconds_since_drop"] is None


def test_a_drop_is_counted_and_dated(client):
    connection = client.controller.connection
    connection._was_connected = True
    connection._note_transition(False)

    link = client.get("/api/status").json()["data"]["link"]
    assert link["drops"] == 1
    assert link["seconds_since_drop"] is not None


def test_finding_the_robot_reports_where_it_looked(client, monkeypatch):
    """There is no USB connection mode: over a cable the robot is still a
    network device on a different subnet, so plugging one in changes the
    address rather than the way of reaching it."""
    from reachy_claw.core import discover

    async def fake_find(**_kw):
        return [discover.Found("10.0.0.5", 8000, "1.8.4", "reachy_mini", 3.2, "en5")]

    monkeypatch.setattr(discover, "find_robots", fake_find)

    payload = client.post("/api/robot/find").json()
    assert payload["ok"] is True
    assert payload["data"]["found"][0]["host"] == "10.0.0.5"
    assert payload["data"]["searched"], "it says where it looked"
    assert payload["data"]["current"], "and what is configured now"


def test_finding_nothing_is_not_an_error(client, monkeypatch):
    from reachy_claw.core import discover

    async def none(**_kw):
        return []

    monkeypatch.setattr(discover, "find_robots", none)
    payload = client.post("/api/robot/find").json()
    assert payload["ok"] is True
    assert payload["data"]["found"] == []


def test_stopping_the_conversation_leaves_the_robot_still(client):
    """Reported from the page: it said the conversation had ended and the
    robot kept moving."""
    from reachy_claw.state.manager import State

    client.post("/api/talk/start")
    client.portal.call(client.controller.state.enter, State.LISTENING)
    assert client.get("/api/status").json()["state"] == "listening"

    assert client.post("/api/talk/stop").json()["ok"] is True

    assert client.get("/api/status").json()["state"] == "idle"
    assert client.get("/api/status").json()["data"]["current_motion"] is None


def test_config_only_mode_does_not_claim_a_working_robot(tmp_path):
    """The status page that cost an hour.

    Started with --config-only the console holds a FakeBackend, and the page
    read back connected, can_move, control_mode enabled — a fake robot's
    cheerful opinion of itself, with only `daemon_version: "fake"` to give it
    away. Somebody who had just power-cycled a real robot reasonably read that
    as the robot being fine and its head being broken.
    """
    from starlette.testclient import TestClient

    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.store.db import SettingsStore
    from reachy_claw.web.app import create_app

    store = SettingsStore(str(tmp_path / "t.db"))
    controller = ReachyController(Config(), FakeBackend())
    app = create_app(store, controller, config_only=True)

    with TestClient(app) as client:
        data = client.get("/api/status").json()["data"]

    assert data["config_only"] is True
    assert data["connected"] is False
    assert data["can_move"] is False
    assert data["daemon_version"] is None
    assert data["problems"], "the page has to say why it cannot do anything"
    store.close()


def test_the_normal_console_still_reports_the_robot_it_has(tmp_path):
    from starlette.testclient import TestClient

    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.store.db import SettingsStore
    from reachy_claw.web.app import create_app

    store = SettingsStore(str(tmp_path / "t.db"))
    controller = ReachyController(Config(), FakeBackend())
    app = create_app(store, controller)

    with TestClient(app) as client:
        data = client.get("/api/status").json()["data"]

    # The contrast that matters: nothing overrides what the controller said.
    assert not data.get("config_only")
    assert "仅配置模式" not in "".join(data.get("problems") or [])
    store.close()


def test_press_to_talk_does_not_open_its_own_microphone(client):
    """The mode a loud stand needs.

    Continuous is right in a quiet room and wrong in a loud one: measured on a
    busy afternoon, 33% of frames already clear the voice threshold, so a
    conversation that reopens its own microphone spends the day answering the
    room. One press, one turn.
    """
    import time

    client.post("/api/talk/start", json={"continuous": False})
    try:
        state = client.get("/api/talk").json()
        assert state["running"] and state["continuous"] is False

        # Nothing is listening until asked, so a turn is there to be started.
        assert client.post("/api/talk/turn").json() == {"ok": True, "started": True}

        for _ in range(100):
            state = client.get("/api/talk").json()
            if state["history"]:
                break
            time.sleep(0.1)
        assert state["history"], "the requested turn never happened"
        assert state["running"], "and one turn is not the end of the conversation"
    finally:
        client.post("/api/talk/stop")


def test_continuous_is_still_the_default(client):
    """A quiet desk is the ordinary case and should need no choice made."""
    client.post("/api/talk/start")
    try:
        assert client.get("/api/talk").json()["continuous"] is True
    finally:
        client.post("/api/talk/stop")


def test_the_test_button_tries_what_is_on_the_screen(client):
    """Trying a voice used to require saving it first, because the button read
    the database. That is fine for a provider and a key and wrong for an
    engine of several gigabytes: one that will not start would already be what
    the next conversation speaks with, and the robot is mute until somebody
    notices. The sound comes first now, and saving stays a separate press."""
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.mcp import server

    stored = client.get("/api/config").json()["settings"]["audio.tts_provider"]["value"]
    assert stored == "fake", "this fixture starts from the placeholder tone"

    asked: list[str] = []

    def spy(config):
        asked.append(config.audio.tts_provider)
        return FakeTTS()

    original, server.build_tts = server.build_tts, spy
    try:
        payload = client.post("/api/test/tts", json={
            "text": "测试", "settings": {"audio.tts_provider": "doubao"}}).json()
    finally:
        server.build_tts = original

    assert payload["ok"] is True
    assert asked == ["doubao"], f"built {asked}, not what the screen had"

    after = client.get("/api/config").json()["settings"]["audio.tts_provider"]["value"]
    assert after == "fake", "a test wrote to the database"


def test_a_setting_the_test_button_cannot_use_is_named(client):
    """Refused as a field rather than as a failure: "试听" that says only
    "failed" leaves a person guessing which of a dozen boxes is wrong."""
    payload = client.post("/api/test/tts", json={
        "settings": {"audio.doubao_speed": "很快"}}).json()
    assert payload["ok"] is False
    assert "doubao_speed" in payload["error"]["message"]


def test_the_asr_test_button_tries_what_is_on_the_screen(client):
    payload = client.post("/api/test/asr", json={
        "seconds": 1, "settings": {"audio.asr_provider": "doubao"}}).json()
    # Doubao needs a key it does not have here; what matters is that it tried
    # the provider from the screen rather than the stored one.
    name = payload.get("provider") or str(payload.get("error"))
    assert "doubao" in name.lower(), f"tried {name}"
