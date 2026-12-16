"""Changing the voice or the recogniser has to reach the running robot.

The brain and the vision model were already rebuilt per conversation; the two
that people hear were not. Somebody selected the local voice in the console,
saved it, talked to the robot, and heard the cloud voice — with nothing
anywhere saying a restart was needed, which made it look like the provider was
broken rather than not yet in use.
"""

import asyncio

import pytest
from starlette.testclient import TestClient

from reachy_claw.audio.asr.fake import FakeASR
from reachy_claw.audio.listen import ListenService
from reachy_claw.audio.source import AudioSource
from reachy_claw.audio.speech import SpeechService
from reachy_claw.audio.tts.fake import FakeTTS
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.store.db import SettingsStore
from reachy_claw.web.app import create_app


class _SlowEar(FakeASR):
    """A recogniser that wants a different rate from the one before it."""

    @property
    def sample_rate(self) -> int:
        return 8000


# -- the services -------------------------------------------------------

async def test_the_prepared_lines_do_not_outlive_the_voice_that_made_them():
    """Filler audio is PCM one voice produced. Keeping it across a swap would
    leave "让我看看" in the old voice and everything else in the new one —
    which is what a setting that half-applied sounds like."""
    from reachy_claw.audio.sink import AudioSink

    first = FakeTTS()
    speech = SpeechService(AudioSink(FakeBackend()), first)
    await speech.prewarm(["让我看看"])
    assert speech.prepared == ("让我看看",)

    second = FakeTTS()
    assert speech.use(second) is first, "the old provider comes back to be closed"
    assert speech.prepared == (), "the old voice's audio went with it"
    assert speech._tts is second


async def test_background_voice_prewarm_yields_to_foreground_speech():
    from reachy_claw.audio.sink import AudioSink

    voice = FakeTTS()
    speech = SpeechService(AudioSink(FakeBackend()), voice)
    async with speech._lock:
        assert await speech.prewarm(["我瞅瞅啊", "让我看看"]) == 0
    assert speech.prepared == ()


async def test_a_new_recogniser_retunes_the_microphone():
    """The source resamples to whatever the recogniser asked for. Left at the
    old rate, a 16k model is fed 8k audio and transcribes nonsense."""
    source = AudioSource(FakeBackend(), target_rate=16000)
    listening = ListenService(source, FakeASR())
    listening.use(_SlowEar())
    assert source.target_rate == 8000


# -- the controller -----------------------------------------------------

async def test_swapping_the_voice_closes_the_one_it_replaced():
    old, new = FakeTTS(), FakeTTS()
    controller = ReachyController(Config(), FakeBackend(speed=0.0), tts=old)
    async with controller:
        controller.use_voice(new)
        for _ in range(50):                      # the close is a background job
            if old.closed:
                break
            await asyncio.sleep(0.02)
        assert old.closed, "the replaced voice was left holding its connection"
        assert controller.speech._tts is new


async def test_swapping_to_the_same_voice_does_nothing():
    """Called at the start of every conversation, so the common case — nothing
    changed — must not close a live provider or resynthesise the fillers."""
    same = FakeTTS()
    controller = ReachyController(Config(), FakeBackend(speed=0.0), tts=same)
    async with controller:
        await controller.speech.prewarm(["让我看看"])
        controller.use_voice(same)
        await asyncio.sleep(0.05)
        assert not same.closed
        # Startup prepares its own fillers alongside; what matters is that the
        # swap did not throw the prepared audio away.
        assert "让我看看" in controller.speech.prepared


async def test_swapping_the_recogniser_closes_the_one_it_replaced():
    old, new = FakeASR(), FakeASR()
    controller = ReachyController(Config(), FakeBackend(speed=0.0), asr=old)
    async with controller:
        controller.use_ear(new)
        for _ in range(50):
            if old.closed:
                break
            await asyncio.sleep(0.02)
        assert old.closed
        assert controller.listening._asr is new


# -- the console --------------------------------------------------------

@pytest.fixture
def client(tmp_path):
    store = SettingsStore(tmp_path / "t.db")
    controller = ReachyController(Config(), FakeBackend(speed=0.0),
                                  tts=FakeTTS(), asr=FakeASR())
    with TestClient(create_app(store, controller)) as c:
        c.portal.call(controller.start)
        c.controller = controller
        yield c
        c.portal.call(controller.stop)
    store.close()


def test_choosing_a_voice_applies_to_the_next_conversation(client, monkeypatch):
    from reachy_claw.mcp import server

    chosen = FakeTTS()
    built: list[str] = []

    def fake_build_tts(config):
        built.append(config.audio.tts_provider)
        return chosen

    monkeypatch.setattr(server, "build_tts", fake_build_tts)

    assert client.put("/api/config", json={
        "settings": {"audio.tts_provider": "piper"}}).json()["ok"] is True
    assert client.post("/api/talk/start").json()["ok"] is True
    try:
        assert built == ["piper"], "the console never rebuilt the voice"
        assert client.controller.speech._tts is chosen, (
            "the robot is still speaking with the voice it started with")
    finally:
        client.post("/api/talk/stop")


def test_choosing_a_recogniser_applies_to_the_next_conversation(client, monkeypatch):
    from reachy_claw.mcp import server

    chosen = _SlowEar()
    monkeypatch.setattr(server, "build_asr", lambda config: chosen)

    assert client.put("/api/config", json={
        "settings": {"audio.asr_provider": "sherpa"}}).json()["ok"] is True
    assert client.post("/api/talk/start").json()["ok"] is True
    try:
        assert client.controller.listening._asr is chosen
        assert client.controller.listening.source.target_rate == 8000
    finally:
        client.post("/api/talk/stop")


def test_an_unchanged_setting_rebuilds_nothing(client, monkeypatch):
    """Rebuilding the local recogniser means loading its models again. Every
    conversation start passes through here, so "nothing changed" has to be
    free — otherwise the fix for a stale voice becomes a two second pause in
    front of every person who says the robot's name."""
    from reachy_claw.mcp import server

    def refuse(config):
        raise AssertionError("rebuilt a provider that nobody changed")

    monkeypatch.setattr(server, "build_tts", refuse)
    monkeypatch.setattr(server, "build_asr", refuse)

    assert client.post("/api/talk/start").json()["ok"] is True
    client.post("/api/talk/stop")
