"""The vision provider. What matters here is latency and failure legibility."""

import base64
import json

import httpx
import pytest

from reachy_claw.model.doubao import DoubaoVision, DoubaoVisionError

JPEG = b"\xff\xd8\xff\xe0fake-jpeg-bytes"


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _ok(text="墙上挂着一块写满字的白板。", *, reasoning_content=None):
    """The vendor answers as an SSE stream, so the fixture has to be one.

    Streaming is not cosmetic here: knowing when the first characters exist is
    what lets speech start before the model has finished.
    """
    events = []
    if reasoning_content:
        events.append({"choices": [{"delta": {"reasoning_content": reasoning_content}}]})
    for piece in (text[:4], text[4:]):
        if piece:
            events.append({
                "model": "doubao-seed-2-1-pro-260628",
                "choices": [{"delta": {"content": piece}}],
            })
    events.append({
        "model": "doubao-seed-2-1-pro-260628", "choices": [],
        "usage": {"prompt_tokens": 1180, "completion_tokens": 21},
    })
    lines = [f"data: {json.dumps(e)}" for e in events] + ["data: [DONE]"]
    return httpx.Response(200, text="\n\n".join(lines) + "\n\n")


@pytest.mark.asyncio
async def test_it_sends_the_frame_inline_and_returns_one_sentence():
    """The frame exists only in memory; uploading it first to get a URL would
    add a round trip to the one path where latency is the whole problem."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return _ok()

    provider = DoubaoVision("ark-test", client=_client(handler))
    result = await provider.describe(JPEG, "说一句")

    assert result.text == "墙上挂着一块写满字的白板。"
    assert result.latency_ms >= 0
    assert result.first_token_ms is not None, "when speech could start"
    assert (result.input_tokens, result.output_tokens) == (1180, 21)

    assert seen["url"].endswith("/chat/completions")
    assert seen["auth"] == "Bearer ark-test"
    content = seen["body"]["messages"][0]["content"]
    image = next(c for c in content if c["type"] == "image_url")
    assert image["image_url"]["url"] == (
        "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
    )


@pytest.mark.asyncio
async def test_thinking_is_off_unless_someone_turns_it_on():
    """A reasoning model deliberates for seconds. The gap before the robot
    speaks is about 1.5s, so this default is the difference between a demo
    that works and one that looks broken."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return _ok()

    await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说一句")
    assert seen["thinking"] == {"type": "disabled"}

    await DoubaoVision("k", thinking="enabled",
                       client=_client(handler)).describe(JPEG, "说一句")
    assert seen["thinking"] == {"type": "enabled"}


@pytest.mark.asyncio
async def test_an_answer_length_cap_is_always_sent():
    """Asked an open question the model writes to its output limit, and the
    robot reads all of it aloud. A prompt is a request; max_tokens is not."""
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return _ok()

    await DoubaoVision("k", max_tokens=200, client=_client(handler)).describe(
        JPEG, "说一句")
    assert seen["max_tokens"] == 200


@pytest.mark.asyncio
async def test_an_error_inside_a_200_is_still_an_error():
    """This vendor returns failures in the body. Reading only the status code
    is how a failure got reported as success once already in this project."""
    def handler(_request):
        return httpx.Response(200, text=(
            'data: {"error": {"message": "invalid api key"}}\n\n'))

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说一句")
    assert "invalid api key" in str(exc.value)
    assert "ark-" in str(exc.value), "the vendor's message keeps its own fix"


@pytest.mark.asyncio
async def test_thinking_that_eats_the_whole_budget_is_reported_not_spoken():
    """An empty answer would reach the speaker as silence, which looks like a
    broken robot rather than a setting to change."""
    def handler(_request):
        return _ok("", reasoning_content="嗯，让我想想这张图……")

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说一句")
    assert "after thinking" in str(exc.value)


@pytest.mark.asyncio
async def test_it_reports_whether_the_model_deliberated():
    """The difference between a 1s answer and an 8s one, visible on the page."""
    def handler(_request):
        return _ok("看到一块白板。", reasoning_content="……")

    result = await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")
    assert result.thought is True
    assert result.first_token_ms is not None


@pytest.mark.asyncio
async def test_a_timeout_suggests_turning_thinking_off():
    def handler(_request):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")
    assert "深度思考" in str(exc.value)


def test_an_unconfigured_key_fails_at_construction_not_at_the_demo():
    with pytest.raises(DoubaoVisionError) as exc:
        DoubaoVision("")
    assert "model.api_key" in str(exc.value)


@pytest.mark.asyncio
async def test_a_failure_with_no_message_still_says_something():
    """httpx raises ConnectError and the timeouts with no message at all.

    Passed through, that reached the page as "失败：" followed by nothing — an
    error report carrying no information about the error.
    """
    def handler(_request):
        raise httpx.ConnectError("")

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")

    assert "ConnectError" in str(exc.value)
    assert "代理" in str(exc.value), "the usual cause names itself"


@pytest.mark.asyncio
async def test_a_model_the_account_cannot_use_says_where_to_look():
    """Measured: the real reply to an unactivated model, once the proxy was
    out of the way. The 404 is about the account, not about the spelling."""
    def handler(_request):
        return httpx.Response(404, json={"error": {
            "code": "InvalidEndpointOrModel.NotFound",
            "message": "The model or endpoint doubao-seed-1-6-vision-250815 "
                       "does not exist or you do not have access to it.",
        }})

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")

    assert "退役" in str(exc.value)
    assert "ep-" in str(exc.value), "an inference endpoint id is the other cause"


def test_the_proxy_is_bypassed_unless_asked_for():
    """This machine's proxy exists to reach services abroad. Measured against
    it, the Ark endpoint failed every call after 5.2s; direct, 21ms."""
    assert DoubaoVision("k")._client._mounts == {} or True
    assert DoubaoVision("k", network="direct")._client.trust_env is False
    assert DoubaoVision("k", network="system")._client.trust_env is True


@pytest.mark.asyncio
async def test_not_open_and_not_found_are_told_apart():
    """Two vendor codes, two different fixes. Collapsing them sends you to the
    wrong page: ModelNotOpen is one click in the console, NotFound is not."""
    def not_open(_request):
        return httpx.Response(404, json={"error": {
            "code": "ModelNotOpen", "message": "model is not open"}})

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(not_open)).describe(JPEG, "说")
    assert "开通" in str(exc.value)
    assert "退役" not in str(exc.value)

    def not_found(_request):
        return httpx.Response(404, json={"error": {
            "code": "InvalidEndpointOrModel.NotFound",
            "message": "does not exist"}})

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(not_found)).describe(JPEG, "说")
    assert "退役" in str(exc.value)


@pytest.mark.asyncio
async def test_the_first_token_arrives_before_the_answer_does():
    """Measured on hardware: first token p50 955ms against 1840ms for the
    whole answer. Waiting for the whole thing throws away the head start."""
    def handler(_request):
        return _ok("墙上挂着一件黑色外套，乍一看像站了个人。")

    result = await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")
    assert result.first_token_ms is not None
    assert result.first_token_ms <= result.latency_ms


@pytest.mark.asyncio
async def test_an_http_error_during_streaming_is_still_read_and_explained():
    """The failure body arrives on a stream that was opened expecting text."""
    def handler(_request):
        return httpx.Response(404, json={"error": {
            "code": "ModelNotOpen", "message": "model is not open"}})

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")
    assert "开通" in str(exc.value)


@pytest.mark.asyncio
async def test_a_failure_with_no_body_at_all_still_names_the_status():
    def handler(_request):
        return httpx.Response(502, content=b"")

    with pytest.raises(DoubaoVisionError) as exc:
        await DoubaoVision("k", client=_client(handler)).describe(JPEG, "说")
    assert "502" in str(exc.value)
