"""Small, explicit controls for the two local model runtimes on Spark.

The console stays available while either model is off. Only the fixed
CosyVoice user unit and the configured Ollama model may be controlled; no
request data is ever passed to a shell.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlsplit

import httpx

from ..audio.tts.cosyvoice import DEFAULT_URL as COSYVOICE_URL

COSYVOICE_UNIT = "reachy-cosyvoice.service"
OLLAMA_URL = "http://127.0.0.1:11434"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


async def _unit(*args: str) -> tuple[int, str]:
    try:
        process = await asyncio.create_subprocess_exec(
            "systemctl", "--user", *args, COSYVOICE_UNIT,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 20)
        return process.returncode or 0, (stdout or stderr).decode(errors="replace").strip()
    except (OSError, asyncio.TimeoutError) as exc:
        return 1, str(exc)


def _local_ollama(base_url: str) -> bool:
    address = urlsplit(base_url)
    return address.hostname in LOCAL_HOSTS and address.port in (None, 11434)


def _cosy_url(config) -> str:
    return (config.audio.cosyvoice_url or COSYVOICE_URL).rstrip("/")


async def status(config) -> dict:
    """Report service reachability separately from model residency/readiness."""
    model = config.agent.ollama_model.strip()
    managed_ollama = _local_ollama(config.agent.ollama_base_url)
    ollama = {
        "service": "off", "configured_model": model, "loaded": [],
        "managed": managed_ollama, "error": "",
    }
    if not managed_ollama:
        ollama["error"] = "当前对话使用的是自定义 Ollama 地址；此页只管理本机服务"
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=1.5) as client:
            response = await client.get(f"{OLLAMA_URL}/api/ps")
            response.raise_for_status()
            ollama["service"] = "ready"
            ollama["loaded"] = [
                {"name": row.get("name") or row.get("model", ""),
                 "size_vram": row.get("size_vram", 0)}
                for row in response.json().get("models", [])
            ]
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        ollama["error"] = str(exc) if managed_ollama else ollama["error"]

    code, unit_state = await _unit("is-active")
    cosy = {
        "service": "off" if code else "starting", "unit": unit_state,
        "ready": False, "cuda": False, "managed": _cosy_url(config) == COSYVOICE_URL,
        "configured": config.audio.tts_provider.lower() in ("cosyvoice", "cosy"),
        "error": "",
    }
    if not cosy["managed"]:
        cosy["error"] = "当前使用自定义 CosyVoice 地址；此页只管理本机服务"
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=1.5) as client:
            response = await client.get(f"{_cosy_url(config)}/healthz")
            response.raise_for_status()
            health = response.json()
            cosy["ready"] = bool(health.get("ok"))
            cosy["cuda"] = bool(health.get("cuda"))
            cosy["service"] = "ready" if cosy["ready"] else "error"
            if cosy["ready"] and code != 0 and cosy["managed"]:
                cosy["managed"] = False
                cosy["error"] = "服务由控制台之外启动；先将它迁移到 reachy-cosyvoice.service"
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        if code == 0:
            cosy["error"] = f"服务已启动但尚未就绪：{exc}"
        elif unit_state not in ("inactive", "failed", "unknown"):
            cosy["error"] = unit_state
    return {"ollama": ollama, "cosyvoice": cosy}


async def control(config, service: str, action: str) -> None:
    """Start/stop one fixed runtime. Raises ValueError with a useful message."""
    if service == "cosyvoice":
        if _cosy_url(config) != COSYVOICE_URL:
            raise ValueError("当前配置使用自定义 CosyVoice 地址，不能从此页启停")
        if action not in ("start", "stop"):
            raise ValueError("CosyVoice 只支持启动或停止")
        code, output = await _unit(action)
        if code:
            raise ValueError(f"CosyVoice {action} 失败：{output[:300]}")
        if action == "start":
            # systemctl start only means the process was launched. The model
            # still has to load and report CUDA before the button can say yes.
            for _ in range(45):
                await asyncio.sleep(2)
                current = (await status(config))["cosyvoice"]
                if current["ready"] and current["unit"] == "active":
                    if not current["cuda"]:
                        raise ValueError("CosyVoice 已启动，但没有使用 GPU")
                    return
                if current["unit"] == "failed":
                    break
            raise ValueError("CosyVoice 未在 90 秒内就绪；查看 reachy-cosyvoice.service 日志")
        current = (await status(config))["cosyvoice"]
        if current["ready"]:
            raise ValueError("CosyVoice 服务单元已停止，但合成进程仍在运行")
        return

    if service == "ollama":
        if not _local_ollama(config.agent.ollama_base_url):
            raise ValueError("当前配置使用自定义 Ollama 地址，不能从此页管理模型")
        model = config.agent.ollama_model.strip()
        if not model:
            raise ValueError("先在对话设置里填写本机模型 ID")
        if action not in ("warm", "unload"):
            raise ValueError("Ollama 只支持预热或卸载配置的模型")
        try:
            async with httpx.AsyncClient(
                trust_env=False, timeout=120 if action == "warm" else 30
            ) as client:
                response = await client.post(
                    f"{OLLAMA_URL}/api/generate",
                    json={"model": model, "prompt": "", "stream": False,
                          "keep_alive": -1 if action == "warm" else 0},
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ValueError(f"Ollama {action} 失败：{exc}") from exc
        return
    raise ValueError("未知的本地服务")
