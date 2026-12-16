"""Volcano Engine Ark — Doubao Seed 1.6 vision.

Two things about this vendor decide whether the feature is usable, and
neither is the model's ability at recognising things:

*Thinking.* Seed 1.6 is a reasoning model. Left to deliberate it answers well
and slowly, and the budget between a person pressing the button and the robot
speaking is about 1.5s once TTS has taken its 0.8s. So thinking is off by
default and switchable in the console, not hard-coded either way.

*Answer length.* The model will write to its output limit if the question is
open. The robot then reads the whole thing aloud to a room. max_tokens is a
hard stop under the prompt's own length instruction, because a prompt is a
request and a token limit is not.

The image goes as a base64 data URI. The robot's camera frame exists only in
memory here; uploading it somewhere first to obtain a URL would add a round
trip to the one path where latency is the whole problem.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from typing import Any

import httpx

from .base import Description

logger = logging.getLogger("reachy_claw.model.doubao")

BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
#: Measured on this account, 8 interleaved samples each, thinking off:
#: pro answers with a first token at 955ms (p50) against turbo's 2465ms, and
#: finishes in 1840ms against 3079ms. The name is the opposite of the result,
#: which is why the choice is measured rather than reasoned about.
DEFAULT_MODEL = "doubao-seed-2-1-pro-260628"


class DoubaoVisionError(RuntimeError):
    """Raised with the vendor's own message, so the cause is visible."""


class DoubaoVision:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = BASE_URL,
        thinking: str = "disabled",
        max_tokens: int = 200,
        timeout_s: float = 20.0,
        network: str = "direct",
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key:
            raise DoubaoVisionError(
                "The vision model is not configured: model.api_key is empty.",
            )
        if thinking not in ("disabled", "enabled", "auto"):
            raise DoubaoVisionError(
                f"model.thinking must be disabled, enabled or auto, not {thinking!r}"
            )
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._thinking = thinking
        self._max_tokens = max_tokens
        # One client, kept open. A fresh TLS handshake per press lands
        # squarely on the latency this whole design is fighting.
        # trust_env carries the proxy decision: see ModelConfig.network. A
        # domestic endpoint pushed through this machine's proxy failed every
        # call, and httpx reads the environment unless told not to.
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s, trust_env=(network == "system")
        )
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return f"doubao:{self._model}"

    async def describe(self, jpeg: bytes, prompt: str) -> Description:
        if not jpeg:
            raise DoubaoVisionError("there is no image to describe")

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
            "thinking": {"type": self._thinking},
        }

        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

        started = time.perf_counter()
        try:
            body, first_token_ms = await self._stream(payload)
        except httpx.HTTPError as exc:
            raise DoubaoVisionError(_explain(_describe(exc))) from exc
        latency_ms = (time.perf_counter() - started) * 1000
        # A 200 is not a success: this vendor returns errors in the body, which
        # is how a failure got reported as success once already in this project.
        if isinstance(body.get("error"), dict):
            vendor = body["error"]
            code = str(vendor.get("code") or "").strip()
            text = str(vendor.get("message") or vendor)
            # The code carries information the prose does not: NotFound is
            # about the account, not about how the model id is spelled.
            raise DoubaoVisionError(_explain(f"{code}: {text}" if code else text))
        try:
            choice = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise DoubaoVisionError(
                f"the reply had no answer in it: {str(body)[:300]}"
            ) from None

        text = (choice.get("content") or "").strip()
        if not text:
            # A reasoning model that spends its whole token budget thinking
            # returns an empty answer, which would reach the speaker as
            # silence and look like a broken robot.
            raise DoubaoVisionError(
                "the model returned an empty answer"
                + (" after thinking" if choice.get("reasoning_content") else ""),
            )

        usage = body.get("usage") or {}
        return Description(
            text=text,
            model=body.get("model") or self._model,
            latency_ms=latency_ms,
            first_token_ms=first_token_ms,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            thought=bool(choice.get("reasoning_content")),
        )

    async def _stream(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float | None]:
        """Read the SSE stream, assembling the shape a single reply would have.

        Streaming is not about showing text appearing. It is about knowing
        when the first characters exist, because that is when speech could
        start — measured, it is less than half the total, so waiting for the
        whole answer throws away most of the head start.
        """
        started = time.perf_counter()
        first_token_ms: float | None = None
        text: list[str] = []
        reasoning = False
        model = ""
        usage: dict[str, Any] = {}

        async with self._client.stream(
            "POST", f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json=payload,
        ) as response:
            if response.status_code >= 400:
                raw = await response.aread()
                return _error_body(raw, response.status_code), None
            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunk = line[6:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    event = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                if isinstance(event.get("error"), dict):
                    return event, first_token_ms
                model = event.get("model") or model
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning = True
                    piece = delta.get("content") or ""
                    if piece:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                        text.append(piece)

        message: dict[str, Any] = {"content": "".join(text)}
        if reasoning:
            message["reasoning_content"] = "…"
        return (
            {"model": model, "choices": [{"message": message}], "usage": usage},
            first_token_ms,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _error_body(raw: bytes, status: int) -> dict[str, Any]:
    """Turn a failed response into the {"error": {...}} shape callers expect."""
    try:
        body = json.loads(raw)
    except Exception:
        body = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body
    text = raw.decode("utf-8", "replace")[:300] if raw else ""
    return {"error": {"message": f"HTTP {status}: {text}" if text else f"HTTP {status}"}}


def _describe(exc: Exception) -> str:
    """Never return an empty string.

    httpx raises ConnectError and the timeout classes with no message at all,
    so str(exc) is "". That reached the page as "失败：" followed by nothing —
    an error report carrying no information about the error.
    """
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _explain(message: str) -> str:
    """Append the fix to the vendor's own words rather than replacing them."""
    lowered = message.lower()
    if "connecterror" in lowered or "proxy" in lowered or "tunnel" in lowered:
        return (message + " — 连不上接入点。本机代理是最常见的原因：把「网络」"
                "设为直连，国内接入点不要走代理。")
    if "401" in message or "authentication" in lowered or "invalid api key" in lowered:
        return message + " — 检查 API Key，方舟的 Key 以 ark- 开头。"
    # Two different vendor codes with two different fixes. Collapsing them
    # sends you to the wrong page: NotOpen is one click, NotFound is not.
    if "modelnotopen" in lowered.replace(" ", ""):
        return (message + " — 模型本身是在服的，只是你的账号还没开通它。"
                "去方舟控制台的模型广场开通这个模型，Key 不用换。")
    if ("notfound" in lowered.replace(".", "")
            or "does not exist" in lowered
            or "do not have access" in lowered):
        return (message + " — 这个模型 ID 在你的账号下不存在，多半是已经退役的"
                "型号。用 GET /models 看当前在服的清单；如果用的是推理接入点，"
                "这里要填 ep- 开头的 ID。")
    if "timeout" in lowered or "timed out" in lowered:
        return (message + " — 若反复出现，先把深度思考关掉：推理模型的思考时间"
                "可能超过这里的超时设置。")
    return message
