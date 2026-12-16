"""Recognition fed while the person is still talking."""

import asyncio

import numpy as np
import pytest

from reachy_claw.audio.asr.base import Transcript
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController


class _Stream:
    def __init__(self, owner):
        self.owner, self.fed = owner, []

    def feed(self, audio):
        self.fed.append(np.asarray(audio, dtype=np.float32).copy())

    async def finish(self):
        self.owner.finished += 1
        if self.owner.fail_finish:
            raise RuntimeError("stream broke")
        return Transcript(text="边说边识别", latency_ms=12.0)

    async def abort(self):
        self.owner.aborted += 1


class StreamingASR:
    name = "streaming"
    sample_rate = 16000

    def __init__(self, fail_open=False, fail_finish=False):
        self.fail_open, self.fail_finish = fail_open, fail_finish
        self.opened, self.whole = [], []
        self.finished = self.aborted = 0

    async def open_stream(self):
        if self.fail_open:
            raise RuntimeError("cannot connect")
        stream = _Stream(self)
        self.opened.append(stream)
        return stream

    async def transcribe(self, audio, sample_rate):
        self.whole.append(audio)
        return Transcript(text="整段识别", latency_ms=900.0)

    async def aclose(self):
        return None


def _controller(asr, speech=(0.5, 2.2)):
    config = Config()
    backend = FakeBackend()
    backend.speech_from, backend.speech_until = speech
    return ReachyController(config, backend, asr=asr), backend


async def test_speech_is_streamed_and_the_stream_hears_exactly_the_recording():
    asr = StreamingASR()
    controller, _ = _controller(asr)
    async with controller:
        result = await controller.listen(6.0)
    assert result.ok and result.data["transcript"] == "边说边识别"
    assert not asr.whole, "fell back to a whole transcription it did not need"
    [stream] = asr.opened
    assert np.concatenate(stream.fed).size > 16000, "the stream got less than the utterance"
    # The latency reported is the wait after the person stopped, not the whole call.
    assert result.data["asr_latency_ms"] == 12


async def test_the_streamed_audio_is_the_audio_a_whole_transcription_would_get():
    """Checked against the endpointer's own kept audio, so a stream never
    hears a different sentence from the one that would have been sent."""
    asr = StreamingASR(fail_finish=True)             # forces the whole path too
    controller, _ = _controller(asr)
    async with controller:
        await controller.listen(6.0)
    [stream] = asr.opened
    assert np.array_equal(np.concatenate(stream.fed), asr.whole[0])


async def test_a_stream_that_cannot_open_falls_back_to_the_recording():
    asr = StreamingASR(fail_open=True)
    controller, _ = _controller(asr)
    async with controller:
        result = await controller.listen(6.0)
    assert result.data["transcript"] == "整段识别" and len(asr.whole) == 1


async def test_a_stream_that_breaks_at_the_end_falls_back_to_the_recording():
    asr = StreamingASR(fail_finish=True)
    controller, _ = _controller(asr)
    async with controller:
        result = await controller.listen(6.0)
    assert result.data["transcript"] == "整段识别" and len(asr.whole) == 1


async def test_nobody_speaking_opens_no_stream():
    asr = StreamingASR()
    controller, backend = _controller(asr, speech=(99.0, 100.0))
    controller.config.audio.vad_max_wait_s = 1.0
    async with controller:
        result = await controller.listen(6.0)
    assert result.data["transcript"] == ""
    assert not asr.opened, "held a recognition session open for a silent window"


async def test_a_recogniser_without_streams_is_used_the_old_way():
    class Whole:
        name, sample_rate = "whole", 16000

        def __init__(self):
            self.calls = 0

        async def transcribe(self, audio, sample_rate):
            self.calls += 1
            return Transcript(text="老办法")

        async def aclose(self):
            return None

    asr = Whole()
    controller, _ = _controller(asr)
    async with controller:
        result = await controller.listen(6.0)
    assert result.data["transcript"] == "老办法" and asr.calls == 1


async def test_a_carried_on_listen_streams_the_words_before_the_interruption_first():
    asr = StreamingASR()
    controller, backend = _controller(asr, speech=(0.0, 1.0))
    seed = (0.2 * np.sin(np.arange(12800) * 0.08)).astype(np.float32)
    async with controller:
        await backend.clear_input_buffer()
        await backend.start_recording()                      # the watcher left it open
        result = await controller.listen(6.0, seed=seed, floor=0.003)
    assert result.ok
    [stream] = asr.opened
    assert np.array_equal(stream.fed[0], seed), "the opening words were not sent first"


# -- the Doubao session on the wire ---------------------------------------------------------
class _FakeSocket:
    def __init__(self, replies):
        self.sent, self.replies = [], list(replies)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        import websockets.exceptions as ws_errors
        if self.replies:
            return self.replies.pop(0)
        while len(self.sent) < 2 or (self.sent[-1][1] & 0x0F) != 0b0010:
            await asyncio.sleep(0.005)
        if not getattr(self, "answered", False):
            self.answered = True
            from reachy_claw.audio.asr import doubao
            import json
            return doubao._pack(doubao.SERVER_FULL_RESPONSE, 0, json.dumps(
                {"result": {"text": "你好小智"}}).encode(), is_json=True)
        raise ws_errors.ConnectionClosedOK(None, None)


def _doubao(monkeypatch):
    import websockets
    from reachy_claw.audio.asr import doubao

    ack = doubao._pack(doubao.SERVER_FULL_RESPONSE, 0, b"{}", is_json=True)
    socket = _FakeSocket([ack])
    monkeypatch.setattr(websockets, "connect", lambda *a, **kw: socket)
    asr = doubao.DoubaoASR(endpoint="wss://x", resource_id="r", api_key="k")
    return asr, socket, doubao


async def test_the_doubao_stream_sends_packets_and_marks_only_the_last(monkeypatch):
    asr, socket, doubao = _doubao(monkeypatch)
    stream = await asr.open_stream()
    for _ in range(25):                                   # 0.5 s of 20 ms frames
        stream.feed(np.full(320, 0.1, dtype=np.float32))
        await asyncio.sleep(0)
    result = await stream.finish()

    audio = [frame for frame in socket.sent[1:]]
    flags = [frame[1] & 0x0F for frame in audio]
    assert result.text == "你好小智"
    assert flags[-1] == doubao.LAST_NO_SEQUENCE and set(flags[:-1]) <= {doubao.NO_SEQUENCE}
    assert len(audio) >= 4, "sent one burst instead of packets as it went"


async def test_a_doubao_stream_with_no_audio_still_ends_cleanly(monkeypatch):
    asr, socket, doubao = _doubao(monkeypatch)
    stream = await asr.open_stream()
    result = await stream.finish()
    assert result.text == "你好小智"
    assert (socket.sent[-1][1] & 0x0F) == doubao.LAST_NO_SEQUENCE


# -- a loud room: the recogniser decides what the level cannot ---------------------------
class _WordsStream(_Stream):
    """Recognises `words` once enough audio has arrived, and nothing else."""

    def __init__(self, owner, words):
        super().__init__(owner)
        self.words, self.changed_at = words, None

    @property
    def text(self):
        import time
        fed_s = sum(f.size for f in self.fed) / 16000
        if self.words and fed_s >= 1.0:
            if self.changed_at is None:
                self.changed_at = time.perf_counter()
            return self.words
        return ""

    async def finish(self):
        self.owner.finished += 1
        return Transcript(text=self.words, latency_ms=10.0)


class WordsASR(StreamingASR):
    def __init__(self, words):
        super().__init__()
        self.words = words

    async def open_stream(self):
        stream = _WordsStream(self, self.words)
        self.opened.append(stream)
        return stream


async def test_in_a_loud_room_a_sentence_ends_when_its_words_stop():
    """On the robot with noise outside: every turn ran to the 20 s limit while
    the recogniser had long since returned the question word for word."""
    import time

    asr = WordsASR("给我唱首歌")
    controller, _ = _controller(asr, speech=(0.3, 60.0))       # loud from start to end
    async with controller:
        began = time.perf_counter()
        result = await controller.listen(8.0, until_done=True)
    assert result.data["transcript"] == "给我唱首歌"
    assert result.data["ended_by"] == "words stopped"
    assert time.perf_counter() - began < 6.0, "waited for the level to drop in a room where it never does"


async def test_in_a_loud_room_noise_without_words_is_nobody():
    import time

    from reachy_claw.agent.loop import ConversationLoop

    asr = WordsASR("")
    controller, _ = _controller(asr, speech=(0.3, 60.0))
    async with controller:
        began = time.perf_counter()
        result = await controller.listen(8.0, until_done=True)
        took = time.perf_counter() - began
    assert result.data["transcript"] == "" and result.data["ended_by"] == "no words"
    assert took < 9.0, f"held the turn {took:.1f}s for noise"
    assert not asr.whole, "asked the recogniser twice about audio already known to be noise"
    assert not ConversationLoop._spoke(result.data), "would say 没听清 to the room"


async def test_a_short_unrecognised_answer_still_gets_asked_again():
    from reachy_claw.agent.loop import ConversationLoop

    assert ConversationLoop._spoke({"voice_detected": True, "peak_rms": 0.2, "recorded_s": 1.4,
                                    "ended_by": ""})
    assert not ConversationLoop._spoke({"voice_detected": True, "peak_rms": 0.2,
                                        "recorded_s": 13.2, "ended_by": ""})
