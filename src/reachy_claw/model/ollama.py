"""A vision model on this machine, served by Ollama.

Same job as the cloud provider — one sentence about what is in front of the
robot — with three differences that come from the model living here:

*No key.* There is nobody to authenticate to. Refusing to start without one
would make the offline provider the one thing that cannot run offline.

*Thinking is the whole latency story.* The models worth using here (qwen3.8
and its relatives) reason by default, and on this machine that is the
difference between a usable feature and an unusable one. Measured 2026-09-18
on the GB10 over one camera frame: left alone, 9.1s; `reasoning_effort: none`,
1.4–2.9s — the same ballpark as the cloud provider's 2.3s. `low` is not a
middle setting, it costs the full 10.2s. So off is the default here, mapped
from the console's existing 深度思考 switch rather than a second one.

What reasoning does arrive comes back either in a `reasoning` field or wrapped
in <think> tags inside the content. Left alone it is read aloud: seconds of
deliberation in the robot's voice. It is stripped, and the fact that the model
thought is reported, because it explains the wait.

*The first call pays for the load.* A model that is not resident costs tens of
seconds before its first token. `OLLAMA_KEEP_ALIVE=-1` on the server is what
keeps that out of a conversation; this provider only reports the latency it
sees, so a slow first call is visible rather than mysterious.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any

import httpx

from .base import Description

logger = logging.getLogger("reachy_claw.model.ollama")

BASE_URL = "http://localhost:11434/v1"
#: Whatever is pulled on this machine. Empty on purpose: a wrong default here
#: fails at the first press with "model not found", which reads like a bug in
#: the Bridge rather than a setting nobody filled in.
DEFAULT_MODEL = ""

_THINK = re.compile(r"<think>.*?</think>\s*", re.S | re.I)


class OllamaVisionError(RuntimeError):
    """Raised with the server's own message, so the cause is visible."""


class OllamaVision:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = BASE_URL,
        thinking: str = "disabled",
        max_tokens: int = 200,
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not model:
            raise OllamaVisionError(
                "本机视觉模型没有填模型 ID（model.ollama_model）。"
                "先 ollama pull 一个带 vision 的模型，再把名字填进来。"
            )
        if thinking not in ("disabled", "enabled", "auto"):
            raise OllamaVisionError(
                f"model.thinking must be disabled, enabled or auto, not {thinking!r}"
            )
        self._thinking = thinking
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._max_tokens = max_tokens
        # Never through a proxy: this is a socket on this machine, and a
        # proxy in the environment would send a local request to Hong Kong.
        self._client = client or httpx.AsyncClient(timeout=timeout_s, trust_env=False)
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    async def describe(self, jpeg: bytes, prompt: str) -> Description:
        if not jpeg:
            raise OllamaVisionError("there is no image to describe")

        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64,"
                               + base64.b64encode(jpeg).decode(),
                    }},
                    {"type": "text", "text": prompt},
                ],
            }],
        }
        # "none" is the only setting that makes this fast; "low" costs as much
        # as thinking freely. "auto" sends nothing and takes what the model
        # does by default.
        if self._thinking == "disabled":
            payload["reasoning_effort"] = "none"
        elif self._thinking == "enabled":
            payload["reasoning_effort"] = "high"

        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions", json=payload,
            )
        except httpx.HTTPError as exc:
            text = str(exc).strip() or type(exc).__name__
            raise OllamaVisionError(
                f"{text} — 连不上本机 Ollama（{self._base_url}）。"
                "服务在跑吗：systemctl status ollama"
            ) from exc
        latency_ms = (time.perf_counter() - started) * 1000

        if response.status_code >= 400:
            raise OllamaVisionError(_message(response))
        try:
            body = response.json()
            message = body["choices"][0]["message"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError):
            raise OllamaVisionError(
                f"the reply had no answer in it: {response.text[:300]}"
            ) from None

        thought = bool(message.get("reasoning") or message.get("reasoning_content"))
        raw = str(message.get("content") or "")
        if "<think>" in raw.lower():
            thought = True
        text = _THINK.sub("", raw).strip()
        if not text:
            raise OllamaVisionError(
                "模型返回了空回答" + ("（token 全花在思考上了）" if thought else "")
            )

        usage = body.get("usage") or {}
        return Description(
            text=text,
            model=body.get("model") or self._model,
            latency_ms=latency_ms,
            # Not streamed: the whole answer arrives at once, so the only
            # honest first-token number is the one that is not measured.
            first_token_ms=None,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            thought=thought,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _message(response: httpx.Response) -> str:
    """The server's complaint, in the shape Ollama actually sends it."""
    try:
        body = response.json()
    except json.JSONDecodeError:
        return f"HTTP {response.status_code}: {response.text[:200]}"
    error = body.get("error")
    if isinstance(error, dict):
        error = error.get("message") or error
    text = str(error or body)[:300]
    if "not found" in text.lower():
        text += "。先 ollama pull 这个模型，或者用 ollama list 看名字怎么写"
    return text
