"""Interrupting the robot: detect, stop, carry on listening."""

import asyncio
import time

import numpy as np
import pytest

from reachy_claw.agent.barge_in import (
    BargeInSettings, SpeechWatch, chars_per_second, heard_part,
)
from reachy_claw.audio.vad import Phase, Settings, SpeechDetector
from reachy_claw.backend.fake import FakeBackend


# -- what was heard of a reply -------------------------------------------------------
def test_the_heard_part_stops_where_the_time_ran_out():
    text = "今天天气不错，下午可能会有点热，出门记得带水。"
    part = heard_part(text, spoken_s=2.0, chars_per_s=4.4)
    assert part.startswith("今天天气不错") and part.endswith("……")
    assert "带水" not in part


def test_a_reply_heard_to_the_end_is_kept_whole():
    text = "你好，今天过得怎么样？"
    assert heard_part(text, spoken_s=30.0, chars_per_s=4.4) == text


def test_punctuation_is_not_counted_as_speaking_time():
    assert heard_part("好，好，好，好，好，好。", spoken_s=1.0, chars_per_s=3.0) == "好，好，好……"


def test_the_rate_follows_the_speed_setting():
    assert chars_per_second(0.9) == pytest.approx(4.4)
    assert chars_per_second(1.8) == pytest.approx(8.8)


# -- the endpointer, picking up mid-sentence -----------------------------------------
def test_a_resumed_detector_keeps_the_seed_and_ends_on_silence():
    rate, frame = 16000, 320
    detector = SpeechDetector(rate, Settings())
    seed = (0.2 * np.sin(np.arange(rate // 2) * 0.08)).astype(np.float32)
    detector.resume(seed, floor=0.003)
    assert detector.phase is Phase.SPEAKING

    loud = (0.2 * np.sin(np.arange(frame) * 0.08)).astype(np.float32)
    quiet = np.full(frame, 0.0005, dtype=np.float32)
    for _ in range(25):
        detector.feed(loud)
    for _ in range(60):
        if detector.feed(quiet) is Phase.DONE:
            break
    result = detector.result()
    assert detector.phase is Phase.DONE
    assert result.audio[: seed.size].tolist() == seed.tolist(), "the opening words were dropped"
    assert result.speech_seconds > 0.5 + 25 * 0.02


def test_a_resumed_detector_does_not_trust_the_level_heard_during_playback():
    """The echo canceller pulls the room down while the robot talks; a floor
    measured then would end the sentence at the first quiet syllable."""
    detector = SpeechDetector(16000, Settings())
    detector.resume(np.zeros(160, dtype=np.float32), floor=None)
    assert detector.threshold == pytest.approx(Settings().floor_rms * Settings().threshold)


# -- the watcher --------------------------------------------------------------------------
def _backend(speech_from: float, speech_until: float) -> FakeBackend:
    backend = FakeBackend()
    backend.speech_from, backend.speech_until = speech_from, speech_until
    return backend


async def test_somebody_talking_over_the_robot_is_noticed_and_the_recording_stays_open():
    backend = _backend(0.5, 5.0)
    await backend.connect()
    began = time.monotonic()
    interruption = await asyncio.wait_for(SpeechWatch(backend).run(), 3)

    assert 0.5 < time.monotonic() - began < 1.5
    assert interruption.seed.size >= 16000 * 0.4, "handed on too little to keep the first words"
    assert backend.recording, "closed the recording the next listen carries on"


async def test_a_quiet_room_never_interrupts_and_the_recording_is_closed():
    backend = _backend(99.0, 100.0)
    await backend.connect()
    watch = asyncio.ensure_future(SpeechWatch(backend).run())
    await asyncio.sleep(1.0)
    assert not watch.done()
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch
    assert not backend.recording


async def test_a_short_burst_is_not_an_interruption():
    """A cough, a door, a servo: louder than a voice for a moment, then gone.
    The robot's own voice through the canceller never held above the bar for
    more than 60 ms."""
    backend = _backend(0.5, 0.62)                  # 120 ms of loud
    await backend.connect()
    watch = asyncio.ensure_future(SpeechWatch(backend).run())
    await asyncio.sleep(1.2)
    assert not watch.done(), "stopped the robot for a burst"
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_the_start_of_playback_is_not_listened_to():
    """Before the canceller has heard any of the robot's voice it cannot
    cancel it, so the first moment is ignored."""
    backend = _backend(0.0, 0.25)
    await backend.connect()
    watch = asyncio.ensure_future(SpeechWatch(backend, BargeInSettings(grace_ms=300)).run())
    await asyncio.sleep(0.9)
    assert not watch.done()
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_audio_already_buffered_before_the_reply_is_not_listened_to():
    """Found on the robot: the SDK's own ~10 s backlog was judged, and every
    reply was "interrupted" 0.06 s in by the person's own finished question."""
    class Backlogged(FakeBackend):
        async def get_audio_chunk(self):
            if self.backlog_chunks > 0:
                self.backlog_chunks -= 1
                self.drained_chunks += 1
                return np.full(int(self.mic_rate * 0.02) * self.mic_channels, 0.2, dtype=np.float32)
            return await super().get_audio_chunk()

    backend = Backlogged()
    backend.speech_from, backend.speech_until = 99.0, 100.0     # the room is quiet now
    await backend.connect()
    backend.backlog_chunks = 500                                # ten seconds of a voice
    watch = asyncio.ensure_future(SpeechWatch(backend).run())
    await asyncio.sleep(1.2)
    assert not watch.done(), "stopped the reply for something said before it began"
    assert backend.drained_chunks == 500
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_with_a_recogniser_a_voice_stops_the_robot_once_a_word_is_heard():
    from .test_asr_stream import WordsASR

    backend = _backend(0.5, 5.0)
    await backend.connect()
    asr = WordsASR("等一下")
    began = time.monotonic()
    watch = SpeechWatch(backend, asr=asr)
    interruption = await asyncio.wait_for(watch.run(), 5)
    assert 1.0 < time.monotonic() - began < 3.0
    assert interruption.seed.size >= 16000 * 1.0, "the words that confirmed it were not handed on"
    assert backend.recording and asr.aborted == 1


async def test_with_a_recogniser_a_loud_room_without_words_does_not_stop_the_robot():
    """On the robot with noise outside, the level rule alone stopped all four
    replies. The recogniser returned nothing for that noise."""
    from .test_asr_stream import WordsASR

    backend = _backend(0.5, 60.0)
    await backend.connect()
    asr = WordsASR("")
    watch = SpeechWatch(backend, BargeInSettings(confirm_ms=1000), asr=asr)
    task = asyncio.ensure_future(watch.run())
    await asyncio.sleep(3.5)
    assert not task.done(), "stopped the robot for the room"
    assert watch.dismissed >= 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not backend.recording


async def test_a_recogniser_that_cannot_open_does_not_confirm_noise():
    from .test_asr_stream import StreamingASR

    backend = _backend(0.5, 5.0)
    await backend.connect()
    with pytest.raises(RuntimeError, match="interruption recogniser failed"):
        await asyncio.wait_for(SpeechWatch(backend, asr=StreamingASR(fail_open=True)).run(), 5)
    assert not backend.recording


async def test_a_higher_bar_ignores_what_a_lower_one_catches():
    backend = _backend(0.5, 5.0)                   # fake voice RMS ≈ 0.14
    await backend.connect()
    watch = asyncio.ensure_future(SpeechWatch(backend, BargeInSettings(bar_rms=0.3)).run())
    await asyncio.sleep(1.2)
    assert not watch.done()
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


# -- the loop ------------------------------------------------------------------------------
LONG = "今天我给你讲讲我的一天，早上醒来先转转脑袋看看窗外的天气，然后等人来找我聊天，有时候还会唱一首歌。"


class _Scripted:
    """An ASR that says what the test wants, and remembers what it was given."""

    name = "scripted"
    sample_rate = 16000

    def __init__(self, *lines):
        self.lines, self.audio = list(lines), []

    async def transcribe(self, audio, sample_rate):
        from reachy_claw.audio.asr.base import Transcript
        self.audio.append(audio)
        return Transcript(text=self.lines.pop(0) if self.lines else "", language="zh",
                          latency_ms=1.0)

    async def aclose(self):
        return None


class _Talkative:
    name = "talkative"

    def __init__(self):
        self.asked = []

    async def respond(self, heard, history, observations=()):
        from reachy_claw.agent.base import Reply
        self.asked.append((heard, [t.said for t in history]))
        return Reply(text=LONG if len(self.asked) == 1 else "好的。", emotion="happy")

    async def aclose(self):
        return None


def _loop(barge_in):
    from reachy_claw.agent.loop import ConversationLoop
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    config = Config()
    config.audio.default_listen_s = 8.0
    backend = FakeBackend()
    asr = _Scripted("你好", "等一下，先别说了")
    controller = ReachyController(config, backend, asr=asr)
    brain = _Talkative()
    loop = ConversationLoop(controller, brain, listen_seconds=8.0, cover_wait=False,
                            barge_in=barge_in, max_turns=2)
    return controller, backend, asr, brain, loop


async def test_talking_over_a_reply_stops_it_and_their_sentence_is_heard():
    from .test_asr_stream import WordsASR

    controller, backend, asr, brain, loop = _loop(BargeInSettings())
    loop._words = lambda: WordsASR("等一下")
    async with controller:
        await loop.prepare()
        pushed_before = 0

        async def first_turn_only():
            nonlocal pushed_before
            assert await loop.turn()               # hears 你好, starts the long reply
        await first_turn_only()

        spoken_s = sum(len(s) for s in backend.pushed_audio) / backend.audio_rate
        full_s = len(LONG) * 0.12
        assert spoken_s < full_s * 0.5, f"played {spoken_s:.1f}s of a {full_s:.1f}s reply"
        assert loop.carrying and backend.recording

        first = loop.history[0]
        assert first.interrupted and first.said.endswith("……") and first.said != LONG
        assert loop.stats.barge_ins == 1

        clears, starts = backend.clears, 0
        original_start = backend.start_recording

        async def counted_start(*a, **kw):
            nonlocal starts
            starts += 1
            return await original_start(*a, **kw)

        # Counted up to the moment the sentence is transcribed. After that the
        # reply to it has its own watcher, which rightly opens a recording.
        at_transcription = {}
        original_transcribe = asr.transcribe

        async def snapshot(audio, rate):
            at_transcription.setdefault("seen", (backend.clears - clears, starts))
            return await original_transcribe(audio, rate)

        backend.start_recording = counted_start
        asr.transcribe = snapshot
        assert await loop.turn()                   # carries on: no fresh recording
        assert at_transcription["seen"] == (0, 0), \
            "started a fresh recording and threw away the words already heard"
        assert loop.history[1].heard == "等一下，先别说了"
        assert asr.audio[1].size >= 16000 * 0.4, "the words before the decision were lost"
        # The next answer is asked with what the person actually heard.
        assert brain.asked[1] == ("等一下，先别说了", [first.said])
        assert not loop.carrying


async def test_with_barge_in_off_the_reply_plays_to_the_end():
    controller, backend, asr, brain, loop = _loop(None)
    async with controller:
        await loop.prepare()
        assert await loop.turn()
        assert not loop.history[0].interrupted and loop.history[0].said == LONG
        assert not loop.carrying


async def test_without_a_streaming_recogniser_noise_does_not_stop_the_reply():
    controller, backend, asr, brain, loop = _loop(BargeInSettings())
    async with controller:
        await loop.prepare()
        assert await loop.turn()
        assert loop.history[0].said == LONG
        assert not loop.history[0].interrupted
        assert not loop.carrying


async def test_a_quiet_room_lets_the_reply_finish_and_closes_the_microphone():
    controller, backend, asr, brain, loop = _loop(BargeInSettings())
    async with controller:
        await loop.prepare()
        backend.speech_from, backend.speech_until = 0.5, 2.2   # first listen hears 你好
        listened_once = False
        original = backend.start_recording

        async def quiet_after_first(*a, **kw):
            nonlocal listened_once
            if listened_once:
                backend.speech_from, backend.speech_until = 99.0, 100.0
            listened_once = True
            return await original(*a, **kw)

        backend.start_recording = quiet_after_first
        assert await loop.turn()
        assert loop.history[0].said == LONG and not loop.history[0].interrupted
        assert not backend.recording, "left the microphone open after the reply"


async def test_a_watcher_that_fails_costs_the_interruption_not_the_reply():
    from reachy_claw.agent import barge_in as module

    controller, backend, asr, brain, loop = _loop(BargeInSettings())

    async def broken(self):
        raise RuntimeError("麦克风坏了")

    original = module.SpeechWatch.run
    module.SpeechWatch.run = broken
    try:
        async with controller:
            await loop.prepare()
            assert await loop.turn()
            assert loop.history[0].said == LONG
    finally:
        module.SpeechWatch.run = original


async def test_stopping_with_an_interruption_pending_closes_the_microphone():
    from .test_asr_stream import WordsASR

    controller, backend, asr, brain, loop = _loop(BargeInSettings())
    loop._words = lambda: WordsASR("等一下")
    async with controller:
        await loop.prepare()
        await loop.turn()
        assert loop.carrying and backend.recording
        await loop.drop_carry()
        assert not loop.carrying and not backend.recording


# -- singing ----------------------------------------------------------------------------------
class _SingingBrain:
    name = "singing"

    def __init__(self):
        self.asked = []

    async def respond(self, heard, history, observations=()):
        from reachy_claw.agent.base import Reply, ToolCall
        self.asked.append((heard, list(observations)))
        if heard == "唱首歌" and not observations:
            return Reply(tool=ToolCall(name="reachy_sing", arguments={}))
        return Reply(text="好，不唱了。", emotion="happy")

    async def aclose(self):
        return None


def _singing_loop(barge_in, song_seconds=30.0):
    from reachy_claw.agent.base import ToolSurface
    from reachy_claw.agent.loop import ConversationLoop
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    backend = FakeBackend()
    asr = _Scripted("唱首歌", "别唱了")
    controller = ReachyController(Config(), backend, asr=asr)
    stop = asyncio.Event()
    record = {"sang_s": None, "stopped_by": None}

    async def stop_music():
        record["stopped_by"] = "music.stop"
        stop.set()
        return True

    controller.music.stop = stop_music

    async def run(name, arguments):
        began = time.monotonic()
        try:
            await asyncio.wait_for(stop.wait(), song_seconds)
            return "唱到一半停了"
        except asyncio.TimeoutError:
            return "唱完了"
        finally:
            record["sang_s"] = time.monotonic() - began

    surface = ToolSurface(specs=[{"name": "reachy_sing", "description": "sing"}], run=run)
    brain = _SingingBrain()
    loop = ConversationLoop(controller, brain, listen_seconds=8.0, cover_wait=False,
                            barge_in=barge_in, tools=surface)
    return controller, backend, asr, brain, loop, record


async def test_talking_over_a_song_stops_it_and_listens_without_a_comment_first():
    from .test_asr_stream import WordsASR

    controller, backend, asr, brain, loop, record = _singing_loop(BargeInSettings())
    loop._words = lambda: WordsASR("别唱了")
    async with controller:
        await loop.prepare()
        assert await loop.turn()

        assert record["stopped_by"] == "music.stop", "the song was not stopped the way the stop button stops it"
        assert record["sang_s"] < 3.0, f"kept singing for {record['sang_s']:.1f}s"
        assert loop.carrying
        assert loop.history[0].interrupted and loop.history[0].said == ""
        # The brain was not asked to talk about the song before the person finished.
        assert brain.asked == [("唱首歌", [])]

        assert await loop.turn()
        assert loop.history[1].heard == "别唱了"
        # ≥ 1: the fake microphone "hears a voice" half a second into every
        # recording, so the reply to 别唱了 is talked over too.
        assert loop.stats.barge_ins >= 1


async def test_the_music_bar_is_higher_than_the_speech_bar():
    """The song alone reached 150 ms above the speech bar; above 0.04, 60 ms."""
    from reachy_claw.agent import barge_in as module
    from reachy_claw.agent.loop import MUSIC_BAR_RMS

    seen = []
    original = module.SpeechWatch.__init__

    def spy(self, backend, settings=None, **kw):
        seen.append(settings.bar_rms)
        original(self, backend, settings, **kw)

    module.SpeechWatch.__init__ = spy
    try:
        controller, backend, asr, brain, loop, record = _singing_loop(BargeInSettings(bar_rms=0.02))
        from .test_asr_stream import WordsASR
        loop._words = lambda: WordsASR("别唱了")
        async with controller:
            await loop.prepare()
            await loop.turn()
    finally:
        module.SpeechWatch.__init__ = original
    assert seen and seen[0] == MUSIC_BAR_RMS


async def test_with_barge_in_off_a_song_plays_out():
    controller, backend, asr, brain, loop, record = _singing_loop(None, song_seconds=1.5)
    async with controller:
        await loop.prepare()
        assert await loop.turn()
    assert record["stopped_by"] is None and record["sang_s"] >= 1.4
    assert not loop.history[0].interrupted


# -- recognisers that need the whole watch ---------------------------------------------
class _WholeWatchStream:
    """A local-style stream: text appears once it has been fed enough, and
    whatever it made of the robot's own voice is already there."""

    def __init__(self, owner):
        self.owner, self.fed = owner, []
        self.changed_at = None

    def feed(self, audio):
        self.fed.append(np.asarray(audio, dtype=np.float32).copy())

    @property
    def fed_s(self):
        return sum(f.size for f in self.fed) / 16000

    @property
    def text(self):
        said = ""
        for at, words in self.owner.script:
            if self.fed_s >= at:
                said = words
        return said

    async def finish(self):
        from reachy_claw.audio.asr.base import Transcript

        return Transcript(text=self.text)

    async def abort(self):
        self.owner.aborted += 1


class _WholeWatchASR:
    """`script` is (seconds of audio fed, what it says by then)."""

    name, sample_rate = "local-ish", 16000
    continuous_barge_in = True

    def __init__(self, script):
        self.script = script
        self.opened = []
        self.aborted = 0

    async def open_stream(self):
        stream = _WholeWatchStream(self)
        self.opened.append(stream)
        return stream

    async def transcribe(self, audio, sample_rate):
        from reachy_claw.audio.asr.base import Transcript

        return Transcript(text="")

    async def aclose(self):
        return None


async def test_a_local_recogniser_hears_the_reply_from_its_first_moment():
    """Fed only from a nomination it assembles a syllable out of the robot's
    own voice: two of three replies stopped for nobody, on 2026-09-19."""
    backend = _backend(99.0, 100.0)                # nobody talks
    await backend.connect()
    asr = _WholeWatchASR([])
    watch = asyncio.ensure_future(SpeechWatch(backend, asr=asr).run())
    await asyncio.sleep(1.5)
    assert len(asr.opened) == 1, "no stream was opened before anybody spoke"
    assert asr.opened[0].fed_s > 0.5, "the reply was not fed to the recogniser"
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_what_it_already_said_before_the_room_got_loud_does_not_stop_it():
    """The character it made of the robot's voice is there before anybody
    speaks. Only new text is somebody; otherwise the first loud moment of the
    room confirms a word that was never said."""
    backend = _backend(0.5, 5.0)                   # loud from 0.5s on
    await backend.connect()
    asr = _WholeWatchASR([(0.05, "可")])           # a syllable, from the start
    watch = asyncio.ensure_future(SpeechWatch(backend, asr=asr).run())
    await asyncio.sleep(3.0)
    assert not watch.done(), "stopped the robot for what it had already said"
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_one_new_character_is_not_enough_to_stop_it():
    """A nomination is pending for most of a reply in a loud room, so the one
    character the model makes of 69 seconds of the robot's own voice still
    lands inside one. Measured on the same recordings: at one character, one
    false stop in 22 nominations; at two, none."""
    backend = _backend(0.5, 5.0)
    await backend.connect()
    asr = _WholeWatchASR([(1.0, "这")])
    watch = asyncio.ensure_future(SpeechWatch(backend, asr=asr).run())
    await asyncio.sleep(3.0)
    assert not watch.done(), "stopped the robot for one invented syllable"
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_words_that_arrive_after_the_room_got_loud_do_stop_it():
    backend = _backend(0.5, 5.0)
    await backend.connect()
    asr = _WholeWatchASR([(0.05, "可"), (1.5, "可等一下")])
    interruption = await asyncio.wait_for(
        SpeechWatch(backend, asr=asr).run(), 5
    )
    assert interruption.seed.size >= 16000 * 0.4
    assert asr.aborted == 1


async def test_a_dismissed_nomination_keeps_the_stream_open():
    """Closing it would put the next nomination back on a fragment, which is
    the thing that was stopping the robot in the first place."""
    backend = _backend(0.5, 60.0)                  # loud room, no words ever
    await backend.connect()
    asr = _WholeWatchASR([])
    watch = SpeechWatch(backend, BargeInSettings(confirm_ms=500), asr=asr)
    task = asyncio.ensure_future(watch.run())
    await asyncio.sleep(3.0)
    assert not task.done()
    assert watch.dismissed >= 2, "the level kept nominating, as a loud room does"
    assert len(asr.opened) == 1, "opened a second stream instead of keeping one"
    assert asr.aborted == 0
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_cloud_recogniser_is_still_only_opened_on_a_nomination():
    """It is billed by the second, and it does not need the whole reply: 21
    nominations in an empty room, every one dismissed."""
    from .test_asr_stream import WordsASR

    backend = _backend(99.0, 100.0)                # nobody talks
    await backend.connect()
    asr = WordsASR("等一下")
    assert not getattr(asr, "continuous_barge_in", False)
    watch = asyncio.ensure_future(SpeechWatch(backend, asr=asr).run())
    await asyncio.sleep(1.5)
    assert asr.opened == [], "uploaded the robot's own reply"
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


def test_the_fallback_answers_for_whoever_streams():
    """The primary is whose stream opens, so the primary decides. A cloud
    primary with a local backup must not start uploading every reply."""
    from reachy_claw.audio.asr.fake import FakeASR
    from reachy_claw.audio.asr.fallback import FallbackASR

    class _Local(FakeASR):
        continuous_barge_in = True

    assert FallbackASR(_Local(), FakeASR()).continuous_barge_in
    assert not FallbackASR(FakeASR(), _Local()).continuous_barge_in


class _Streamer:
    """A brain that writes while the robot is already talking.

    The real one does, and the path it takes through the loop is a different
    one from `_Talkative`'s — it is the path the robot actually runs, because
    speaking while thinking is on by default.
    """

    name = "streamer"

    def __init__(self):
        self.asked = []

    async def respond_stream(self, heard, history, observations=()):
        from reachy_claw.agent.base import Reply

        self.asked.append((heard, [t.said for t in history]))
        if len(self.asked) > 1:
            return Reply(text="好的。", emotion="happy")

        async def rest():
            for piece in ("我这就讲。", "从前有座山。", "山上有座庙。",
                          "庙里有个老和尚。", "他在讲故事。"):
                yield piece

        return Reply(text="", emotion="happy", stream=rest())

    async def aclose(self):
        return None


async def test_talking_over_a_streamed_answer_also_carries_the_words():
    """The same handover as above, on the path the robot actually takes.

    Reported twice from a real conversation: the person talked over a story,
    the barge-in confirmed by their words, the robot stopped — and the turn
    that followed calibrated from scratch and heard nothing at all for eight
    seconds. Their sentence was lost and they had to say it again. The
    non-streamed path has been covered since barge-in was written; this one,
    which is the default, had not been.
    """
    from reachy_claw.agent.loop import ConversationLoop
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from .test_asr_stream import WordsASR

    config = Config()
    config.audio.default_listen_s = 8.0
    backend = FakeBackend()
    asr = _Scripted("你好", "等一下，先别说了")
    controller = ReachyController(config, backend, asr=asr)
    brain = _Streamer()
    loop = ConversationLoop(controller, brain, listen_seconds=8.0, cover_wait=False,
                            barge_in=BargeInSettings(), max_turns=2, streaming=True)
    loop._words = lambda: WordsASR("等一下")

    async with controller:
        await loop.prepare()
        assert await loop.turn()

        assert loop.history[0].interrupted, "nobody talked over the answer"
        assert loop.carrying, (
            "the interruption was not carried: the next turn will start a "
            "fresh recording and lose what they said")

        starts = 0
        original_start = backend.start_recording

        async def counted_start(*a, **kw):
            nonlocal starts
            starts += 1
            return await original_start(*a, **kw)

        at_transcription = {}
        original_transcribe = asr.transcribe

        async def snapshot(audio, rate):
            at_transcription.setdefault("seen", starts)
            return await original_transcribe(audio, rate)

        backend.start_recording = counted_start
        asr.transcribe = snapshot
        assert await loop.turn()

        assert at_transcription["seen"] == 0, (
            "started a fresh recording and threw away the words already heard")
        assert loop.history[1].heard == "等一下，先别说了"
