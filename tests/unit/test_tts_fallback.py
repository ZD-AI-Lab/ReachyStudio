"""The voice that survives a venue's network.

Thinking, seeing, hearing and speaking all reach a cloud. Of the four, a mute
robot is the one an audience notices: one that cannot think can still nod, one
that cannot see can say so, and one that cannot speak is a prop.
"""

import shutil

import pytest

from reachy_claw.audio.tts.fallback import FallbackTTS


class _Voice:
    """A provider that says the same syllable, or fails in a chosen way."""

    def __init__(self, name, *, chunks=2, fail=None, fail_after=0,
                 rate=16000, channels=1):
        self.name = name
        self.sample_rate = rate
        self.channels = channels
        self._chunks = chunks
        self._fail = fail
        self._fail_after = fail_after
        self.asked = 0
        self.closed = False

    async def stream(self, text, instruction="", pitch=0):
        self.asked += 1
        for i in range(self._chunks):
            if self._fail is not None and i == self._fail_after:
                raise self._fail
            yield f"{self.name}-{i}".encode()

    async def aclose(self):
        self.closed = True


def test_startup_reserve_is_forwarded_through_the_fallback_wrapper():
    primary, backup = _Voice("primary"), _Voice("backup")
    primary.startup_audio_s, primary.startup_wait_s = 3.0, 8.0
    voice = FallbackTTS(primary, backup)
    assert voice.startup_audio_s == 3.0
    assert voice.startup_wait_s == 8.0
    cloud = FallbackTTS(_Voice("cloud"), backup)
    assert cloud.startup_audio_s == 0.0


@pytest.mark.asyncio
async def test_an_unreachable_voice_is_replaced_before_a_word_is_heard():
    cloud = _Voice("cloud", fail=ConnectionError("name resolution failed"))
    local = _Voice("local")
    tts = FallbackTTS(cloud, local)

    heard = [chunk async for chunk in tts.stream("你好")]
    assert heard == [b"local-0", b"local-1"]
    assert tts.fell_back == 1
    assert local.asked == 1


@pytest.mark.asyncio
async def test_a_voice_that_answers_with_silence_is_also_replaced():
    """Answering and saying nothing reaches the listener as silence, which is
    the failure this exists to prevent."""
    cloud = _Voice("cloud", chunks=0)
    local = _Voice("local")
    tts = FallbackTTS(cloud, local)

    heard = [chunk async for chunk in tts.stream("你好")]
    assert heard == [b"local-0", b"local-1"]
    assert tts.fell_back == 1


@pytest.mark.asyncio
async def test_a_failure_mid_sentence_stops_rather_than_starting_over():
    """The robot is already talking. Restarting in another voice halfway
    through is worse than the sentence ending early."""
    cloud = _Voice("cloud", chunks=4, fail=RuntimeError("socket died"),
                   fail_after=2)
    local = _Voice("local")
    tts = FallbackTTS(cloud, local)

    with pytest.raises(RuntimeError):
        [chunk async for chunk in tts.stream("你好")]
    assert local.asked == 0, "it started the sentence again in another voice"
    assert tts.fell_back == 0


@pytest.mark.asyncio
async def test_a_working_voice_is_left_alone():
    cloud = _Voice("cloud")
    local = _Voice("local")
    tts = FallbackTTS(cloud, local)

    heard = [chunk async for chunk in tts.stream("你好")]
    assert heard == [b"cloud-0", b"cloud-1"]
    assert local.asked == 0
    assert tts.fell_back == 0


def test_two_voices_that_disagree_on_the_format_are_refused():
    """The sink is told the rate once, before a word is synthesised. A backup
    that differs would play at the wrong speed at exactly the moment things
    are already going badly."""
    tts = FallbackTTS(_Voice("cloud", rate=24000), _Voice("local", rate=16000))
    with pytest.raises(ValueError, match="24000"):
        _ = tts.sample_rate

    tts = FallbackTTS(_Voice("cloud", channels=2), _Voice("local", channels=1))
    with pytest.raises(ValueError, match="channel"):
        _ = tts.channels


@pytest.mark.asyncio
async def test_closing_closes_both():
    cloud, local = _Voice("cloud"), _Voice("local")
    await FallbackTTS(cloud, local).aclose()
    assert cloud.closed and local.closed


def test_the_shipped_voices_all_agree_on_the_format():
    """Every provider emits 16 kHz mono, which is what lets the guard above be
    a guard rather than a conversion."""
    from reachy_claw.audio.tts.doubao import DoubaoTTS
    from reachy_claw.audio.tts.doubao_ws import DoubaoStreamTTS
    from reachy_claw.audio.tts.fake import FakeTTS
    from reachy_claw.audio.tts.system import SystemTTS

    for provider in (DoubaoTTS("k"), DoubaoStreamTTS("k"), SystemTTS(), FakeTTS()):
        assert provider.sample_rate == 16000, provider.name
        assert provider.channels == 1, provider.name


@pytest.mark.skipif(shutil.which("say") is None,
                    reason="the local voice is macOS `say`; Linux has no replacement yet "
                           "(see deploy/DGX-Spark移植评估.md)")
def test_the_local_voice_is_wired_in_by_default():
    """A fallback nobody configured is a fallback nobody has."""
    from reachy_claw.core.config import Config
    from reachy_claw.mcp.server import build_tts

    config = Config()
    config.audio.tts_provider = "fake"
    built = build_tts(config)
    assert isinstance(built, FallbackTTS), f"got {type(built).__name__}"
    assert "say" in built.name


@pytest.mark.asyncio
async def test_a_cloud_that_is_simply_gone_is_reported_once(caplog):
    """Prewarming alone speaks seven lines at startup.

    Seven identical warnings is how a log stops being read at the moment it
    matters most, and the exhibition laptop is where somebody will be reading
    one in a hurry.
    """
    import logging

    cloud = _Voice("cloud", fail=ConnectionError("down"))
    tts = FallbackTTS(cloud, _Voice("local"))

    with caplog.at_level(logging.WARNING, logger="reachy_claw.audio.tts.fallback"):
        for _ in range(5):
            [chunk async for chunk in tts.stream("你好")]

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, f"said it {len(warnings)} times"
    assert tts.fell_back == 5, "and still counted every one of them"


@pytest.mark.asyncio
async def test_the_cloud_coming_back_is_worth_a_line(caplog):
    """Somebody reading the log wants to know when it recovered as much as
    when it broke."""
    import logging

    cloud = _Voice("cloud", fail=ConnectionError("down"))
    tts = FallbackTTS(cloud, _Voice("local"))
    [chunk async for chunk in tts.stream("你好")]

    cloud._fail = None      # the network comes back
    with caplog.at_level(logging.WARNING, logger="reachy_claw.audio.tts.fallback"):
        heard = [chunk async for chunk in tts.stream("你好")]

    assert heard == [b"cloud-0", b"cloud-1"]
    assert any("answering again" in r.message for r in caplog.records), (
        "recovery went unmentioned"
    )


@pytest.mark.asyncio
async def test_what_a_voice_says_about_itself_reaches_the_speaker():
    """Two settings have been lost behind this wrapper already: the speaking
    rate, which made the console answer "this voice has no speaking rate" for
    every voice on Linux, and the lookahead, which left a fifteen-sentence
    answer taking 78 seconds of wall clock to play 59 seconds of speech.

    Both were declared by the provider and never arrived, because a wrapper
    that forwards only `stream` forwards only `stream`.
    """
    class Local:
        name = "local"
        sample_rate = 16000
        channels = 1
        lookahead = 3
        speed = 1.0

        async def stream(self, text, instruction="", pitch=0):
            yield b"\x00\x00"

        async def aclose(self):
            pass

    class Backup(Local):
        name = "backup"
        lookahead = 1

    chain = FallbackTTS(Local(), Backup())
    assert chain.lookahead == 3, "the primary's lookahead did not come through"

    chain.speed = 1.4
    assert chain.speed == 1.4
    await chain.aclose()
