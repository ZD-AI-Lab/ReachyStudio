"""The status page controls only its fixed local runtimes."""

import httpx
import pytest

from reachy_claw.core.config import Config
from reachy_claw.web import local_services


@pytest.mark.asyncio
async def test_status_separates_ollama_service_model_and_cosy_gpu(monkeypatch):
    config = Config()
    config.agent.ollama_model = "qwen3.8:27b"
    seen = []

    def answer(request):
        seen.append(str(request.url))
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [
                {"name": "qwen3.8:27b", "size_vram": 1234}]})
        return httpx.Response(200, json={"ok": True, "cuda": True})

    original = httpx.AsyncClient
    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(local_services.httpx, "AsyncClient", lambda **kwargs:
                        original(transport=transport, **kwargs))

    async def unit(*args):
        return 0, "active"

    monkeypatch.setattr(local_services, "_unit", unit)
    result = await local_services.status(config)
    assert result["ollama"]["service"] == "ready"
    assert result["ollama"]["loaded"] == [
        {"name": "qwen3.8:27b", "size_vram": 1234}]
    assert result["cosyvoice"]["ready"] and result["cosyvoice"]["cuda"]
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_only_the_configured_ollama_model_can_be_warmed_or_unloaded(monkeypatch):
    config = Config()
    config.agent.ollama_model = "qwen3.8:27b"
    bodies = []

    def answer(request):
        bodies.append(request.read().decode())
        return httpx.Response(200, json={"done": True})

    original = httpx.AsyncClient
    monkeypatch.setattr(local_services.httpx, "AsyncClient", lambda **kwargs:
                        original(transport=httpx.MockTransport(answer), **kwargs))
    await local_services.control(config, "ollama", "warm")
    await local_services.control(config, "ollama", "unload")
    assert '"model":"qwen3.8:27b"' in bodies[0]
    assert '"keep_alive":-1' in bodies[0]
    assert '"keep_alive":0' in bodies[1]
    with pytest.raises(ValueError, match="未知"):
        await local_services.control(config, "shell", "start")


@pytest.mark.parametrize("address", ["", "http://127.0.0.1:8020", "http://127.0.0.1:8020/"])
async def test_local_profile_can_manage_published_port(address, monkeypatch):
    config = Config()
    config.audio.cosyvoice_url = address
    assert local_services._cosy_url(config) == "http://127.0.0.1:8020"
    calls = []

    async def unit(action):
        calls.append(action)
        return 1, "test stop"

    monkeypatch.setattr(local_services, "_unit", unit)
    with pytest.raises(ValueError, match="test stop"):
        await local_services.control(config, "cosyvoice", "stop")
    assert calls == ["stop"]


@pytest.mark.parametrize("address", ["http://127.0.0.1:18020", "http://example.org:8020"])
async def test_custom_cosyvoice_cannot_control_local_unit(address, monkeypatch):
    config = Config()
    config.audio.cosyvoice_url = address
    monkeypatch.setattr(local_services, "_unit", lambda *_: pytest.fail("unit invoked"))
    with pytest.raises(ValueError, match="自定义"):
        await local_services.control(config, "cosyvoice", "start")
