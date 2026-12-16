"""The local voice that can be cloned and can be told how to feel.

Piper gave this robot a voice with no network. It cannot sound like a
particular person and it ignores every direction it is given — measured, it
reads the sad line faster than any other line in the set. This one takes both,
at the cost of about a second before the first sound.

What has to hold here is the boundary, not the model: the model is nine
gigabytes in a container, and none of it is needed to check that this provider
speaks 16 kHz, streams, survives an odd byte, and fails loudly rather than
leaving the robot silently mute.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from reachy_claw.audio.tts.cosyvoice import (
    SAMPLE_RATE,
    CosyVoiceTTS,
    CosyVoiceTTSError,
)


def _ramp(seconds: float, rate: int) -> bytes:
    samples = np.linspace(-8000, 8000, int(rate * seconds)).astype("<i2")
    return samples.tobytes()


def _service(audio: bytes, *, rate: int = 24000, status: int = 200,
             chunk: int = 4096):
    """A stand-in for the container, handing the audio over in pieces."""
    asked: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        if request.url.path == "/healthz":
            return httpx.Response(status, json={"ok": True, "sample_rate": rate})
        asked.append(json.loads(request.content))

        async def pieces():
            # Handed over in slices, the way the service does it. Joining them
            # here would have made the streaming test pass on a provider that
            # collects the whole sentence first. Async because the client this
            # stands in for is the async one.
            for at in range(0, len(audio), chunk):
                yield audio[at:at + chunk]

        return httpx.Response(status, content=pieces(),
                              headers={"X-Sample-Rate": str(rate)})

    return handler, asked


def _provider(handler) -> CosyVoiceTTS:
    provider = CosyVoiceTTS("http://service")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


@pytest.mark.asyncio
async def test_the_sink_is_given_the_rate_it_was_promised():
    """The service speaks 24 kHz and the sink was told 16 kHz before a word was
    synthesised. `FallbackTTS` refuses a backup whose rate differs from the
    primary's, so a provider that passed the model's rate through would take
    the robot's fallback voice away at the moment it is needed."""
    handler, _ = _service(_ramp(1.0, 24000), rate=24000)
    provider = _provider(handler)
    raw = b"".join([piece async for piece in provider.stream("你好")])
    await provider.aclose()

    assert provider.sample_rate == SAMPLE_RATE
    seconds = len(raw) / 2 / SAMPLE_RATE
    assert 0.95 < seconds < 1.05, f"one second came back as {seconds:.2f}s"


@pytest.mark.asyncio
async def test_a_feeling_reaches_the_model_as_words():
    """The robot's emotion table writes plain language — "用开心的语气说" — and
    this model takes plain language. The pitch that goes with it is dropped on
    purpose: shifting the pitch of a cloned voice is how it stops sounding like
    the person it was cloned from."""
    handler, asked = _service(_ramp(0.2, 24000))
    provider = _provider(handler)
    async for _ in provider.stream("你好", "[#用开心的语气说]", 4):
        pass
    await provider.aclose()

    assert asked[0]["text"] == "你好"
    assert "开心" in asked[0]["instruction"]


@pytest.mark.asyncio
async def test_changed_speed_reaches_the_local_service():
    handler, asked = _service(_ramp(0.2, 24000))
    provider = _provider(handler)
    provider.speed = 1.3
    async for _ in provider.stream("你好"):
        pass
    await provider.aclose()

    assert asked[0]["speed"] == 1.3


@pytest.mark.asyncio
async def test_an_odd_byte_does_not_put_a_click_in_a_word():
    """PCM arrives over HTTP in whatever sizes the network chose, and a chunk
    that ends mid-sample would be resampled as if the two halves were one — a
    click, in the middle of a word, that sounds like a broken speaker."""
    handler, _ = _service(_ramp(0.5, 24000), chunk=1023)   # odd on purpose
    provider = _provider(handler)
    pieces = [piece async for piece in provider.stream("你好")]
    await provider.aclose()

    assert all(len(p) % 2 == 0 for p in pieces), "handed the sink half a sample"
    assert sum(len(p) for p in pieces) > 0


@pytest.mark.asyncio
async def test_it_streams_rather_than_collecting_the_whole_sentence():
    """The first packet is what a person waits through. A provider that
    gathered the utterance before yielding would add its length to the wait,
    which on a long answer measured 3958ms against 1825ms."""
    handler, _ = _service(_ramp(3.0, 24000), chunk=2048)
    provider = _provider(handler)
    pieces = [piece async for piece in provider.stream("一句很长的话")]
    await provider.aclose()

    assert len(pieces) > 1, "the whole sentence arrived as one piece"


@pytest.mark.asyncio
async def test_a_service_that_is_not_there_says_so():
    """The GPU service can be down while the Bridge is up — that is the whole
    reason it is a separate process. It has to fail with an address and a
    remedy, because the alternative is a robot that appears to work and makes
    no sound."""
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = _provider(refuse)
    with pytest.raises(CosyVoiceTTSError) as failure:
        async for _ in provider.stream("你好"):
            pass
    await provider.aclose()
    assert "http://service" in str(failure.value)

    provider = _provider(refuse)
    with pytest.raises(CosyVoiceTTSError):
        await provider.warmup()
    await provider.aclose()


@pytest.mark.asyncio
async def test_nothing_to_say_is_not_a_request():
    handler, asked = _service(_ramp(0.2, 24000))
    provider = _provider(handler)
    assert [p async for p in provider.stream("   ")] == []
    await provider.aclose()
    assert asked == [], "asked the model to synthesise nothing"


def test_the_console_can_choose_it():
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_tts

    config = Config()
    provider = _one_tts(config, "cosyvoice")
    # Named with its voice: the console reports the provider chain after a
    # test, and "cosyvoice" alone would not say which voice was tried.
    assert provider.name == "cosyvoice:robot"
    assert provider.sample_rate == SAMPLE_RATE


@pytest.mark.asyncio
async def test_the_voice_travels_with_every_sentence():
    """The service knows several voices and the robot is one of them. Which
    one is not a service-side mode — it is the profile the song library
    already filters on, so that what the robot sounds like and what it may
    sing cannot drift apart."""
    handler, asked = _service(_ramp(0.2, 24000))
    provider = CosyVoiceTTS("http://service", voice="zhixiao-2026")
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async for _ in provider.stream("你好"):
        pass
    await provider.aclose()

    assert asked[0]["voice"] == "zhixiao-2026"


@pytest.mark.asyncio
async def test_the_local_voice_arrives_as_loud_as_the_cloud_one():
    """Reported after a real conversation: the local voice is quieter than the
    cloud one at the same speaker setting.

    The sink's own gain cannot fix it. That is a multiply and a hard clip,
    which suits a voice whose peaks are predictable — the cloud one lands
    between 0.419 and 0.476 every time, so 1.9 is safe. Measured over six
    utterances this one runs 0.423 to 0.990 at the peak while the body stays
    at 0.056-0.142 rms, so any multiply loud enough to be heard squares off
    the loudest syllables. Hence a soft curve here instead.
    """
    rate = 16000
    quiet = (np.sin(np.linspace(0, 400 * 2 * np.pi, rate)) * 0.1 * 32767).astype("<i2")
    handler, _ = _service(quiet.tobytes(), rate=rate)
    provider = _provider(handler)
    raw = b"".join([piece async for piece in provider.stream("你好")])
    await provider.aclose()

    got = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    assert float(np.abs(got).max()) > 0.15, "no louder than it arrived"
    assert float(np.abs(got).max()) < 1.0, "pushed into the ceiling"


@pytest.mark.asyncio
async def test_a_loud_moment_is_rounded_rather_than_squared_off():
    """A clip at the same gain buzzes on exactly the syllables that were
    already loudest. What has to hold is that a signal which arrives near full
    scale does not come back as a flat-topped square."""
    rate = 16000
    loud = (np.sin(np.linspace(0, 400 * 2 * np.pi, rate)) * 0.95 * 32767).astype("<i2")
    handler, _ = _service(loud.tobytes(), rate=rate)
    provider = _provider(handler)
    raw = b"".join([piece async for piece in provider.stream("你好")])
    await provider.aclose()

    got = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    at_ceiling = float((np.abs(got) > 0.98).mean())
    assert at_ceiling < 0.01, f"{at_ceiling:.0%} of the samples are flat-topped"


@pytest.mark.asyncio
async def test_sentences_reach_the_service_one_at_a_time_and_in_order():
    """The lookahead asks for several sentences to be made while one plays. The
    service makes one at a time — the model is not re-entrant — so sending
    them together does not make them arrive sooner. It makes them arrive out
    of order, because the service's own lock is granted to whichever request
    got there first while playback is strictly in order, and it makes the ones
    at the back wait out the queue against a read timeout meant for a single
    synthesis. Measured on the robot: long gaps between the first four
    sentences, then a thirty-second timeout and the rest of the answer in the
    fallback voice.
    """
    import asyncio

    order: list[str] = []
    live = 0
    most = 0

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        nonlocal live, most
        said = json.loads(request.content)["text"]
        order.append(said)
        live += 1
        most = max(most, live)

        async def pieces():
            nonlocal live
            try:
                for _ in range(3):
                    await asyncio.sleep(0.01)
                    yield b"\x00\x00" * 100
            finally:
                live -= 1

        return httpx.Response(200, content=pieces(),
                              headers={"X-Sample-Rate": "16000"})

    provider = _provider(handler)

    async def say(text: str) -> None:
        async for _ in provider.stream(text):
            pass

    # Started together, the way the lookahead starts them.
    await asyncio.gather(*(say(f"第{n}句") for n in range(1, 5)))
    await provider.aclose()

    assert most == 1, f"{most} requests were open at once"
    assert order == ["第1句", "第2句", "第3句", "第4句"], order


def test_the_speaking_rate_survives_being_rebuilt():
    """Reported from the console: the rate works for the cloud voice and does
    nothing for this one. The control sets it on the provider that is running,
    which is right — a rate is judged by ear — but providers are rebuilt at
    the start of every conversation, and this one was rebuilt at 1.0 every
    time, so the setting undid itself before anybody heard it."""
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import _one_tts

    config = Config()
    config.audio.doubao_speed = 1.3
    assert _one_tts(config, "cosyvoice").speed == 1.3
