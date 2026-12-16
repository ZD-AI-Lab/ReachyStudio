"""The music library: ingest once, play from disk, tagged from the start."""

import asyncio
import math
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from reachy_claw.audio.music import IngestError, MusicPlayer, ingest
from reachy_claw.audio.sink import AudioSink
from reachy_claw.backend.fake import FakeBackend
from reachy_claw.store.db import SettingsStore
from reachy_claw.store.music import MusicLibrary, emotions


def _tone_mp3(tmp_path: Path, seconds: float = 2.0) -> bytes:
    """A real encoded file, because the point of ingest is real decoding."""
    raw = tmp_path / "tone.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(2)                     # stereo, so downmixing is exercised
        w.setsampwidth(2)
        w.setframerate(44100)                 # and a rate that must be converted
        frames = int(44100 * seconds)
        w.writeframes(b"".join(
            struct.pack("<hh", *(int(12000 * math.sin(i * 0.07)),) * 2)
            for i in range(frames)
        ))
    out = tmp_path / "tone.mp3"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(raw), str(out)], check=True,
    )
    return out.read_bytes()


@pytest.mark.asyncio
async def test_an_upload_is_decoded_and_converted_once(tmp_path):
    """Playing must cost a file read: no decoder, no resampler, nothing that
    can be slow in front of an audience."""
    data = _tone_mp3(tmp_path)
    result = await ingest(data, tmp_path / "out.wav")

    assert 1.5 < result.seconds < 2.6
    with wave.open(str(result.path), "rb") as handle:
        assert handle.getframerate() == 16000, "the speaker's rate, decided here"
        assert handle.getnchannels() == 1, "downmixed here, not during playback"


@pytest.mark.asyncio
async def test_a_long_track_is_trimmed_on_the_way_in(tmp_path):
    """A stuck track must not be able to hold the speaker all afternoon."""
    data = _tone_mp3(tmp_path, seconds=6.0)
    result = await ingest(data, tmp_path / "out.wav", max_seconds=2.0)
    assert result.seconds <= 2.3


@pytest.mark.asyncio
async def test_a_file_that_is_not_audio_says_so(tmp_path):
    with pytest.raises(IngestError) as exc:
        await ingest(b"this is not audio at all", tmp_path / "out.wav")
    assert "ffmpeg" in str(exc.value) or "解码" in str(exc.value)


@pytest.mark.asyncio
async def test_an_empty_upload_is_rejected_before_ffmpeg(tmp_path):
    with pytest.raises(IngestError):
        await ingest(b"", tmp_path / "out.wav")


@pytest.mark.asyncio
async def test_playing_reaches_the_speaker_and_wobbles(tmp_path):
    """The daemon's audio-reactive wobble is what gives music a beat, and it
    costs nothing: it is the same switch used while speaking."""
    data = _tone_mp3(tmp_path)
    track = await ingest(data, tmp_path / "t.wav")

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.0, warmup_s=0.0)
    await sink.prepare()

    player = MusicPlayer(sink, backend)
    played = await player.play(track.path, max_seconds=10.0)

    assert played.stopped is False
    assert played.stats.audio_seconds > 1.5
    assert backend.pushed_samples > 0
    assert backend.wobble_calls[:1] == [True]
    assert backend.wobble_calls[-1] is False, "and switched off afterwards"


@pytest.mark.asyncio
async def test_stopping_a_track_that_is_not_playing_is_not_an_error(tmp_path):
    backend = FakeBackend()
    await backend.connect()
    player = MusicPlayer(AudioSink(backend), backend)
    assert await player.stop() is False


@pytest.mark.asyncio
async def test_a_missing_audio_file_names_the_repair(tmp_path):
    from reachy_claw.core.errors import InvalidArgument

    backend = FakeBackend()
    await backend.connect()
    player = MusicPlayer(AudioSink(backend), backend)
    with pytest.raises(InvalidArgument) as exc:
        await player.play(tmp_path / "gone.wav")
    assert exc.value.remedy


def test_the_moods_are_the_expressions_the_robot_can_perform(tmp_path):
    """A second, parallel set of moods would mean the agent asking for 开心
    and the library not knowing the word."""
    from reachy_claw.motion.presets import AGENT_MOTIONS

    assert set(emotions()) <= set(AGENT_MOTIONS)
    assert "happy" in emotions() and "sad" in emotions()


def test_a_track_is_found_by_the_mood_it_was_tagged_with(tmp_path):
    store = SettingsStore(tmp_path / "t.db")
    library = MusicLibrary(store)
    library.add(title="欢快的", emotion="happy", seconds=30.0, source="a.mp3")
    library.add(title="安静的", emotion="sad", seconds=25.0, source="b.mp3")

    assert [t.title for t in library.by_emotion("happy")] == ["欢快的"]
    assert len(library.all()) == 2
    store.close()


@pytest.mark.asyncio
async def test_stopping_never_interrupts_a_push(tmp_path):
    """Found on hardware. Cancelling the playing task lands wherever it
    happens to be, including inside the SDK's push into the robot's audio
    chain — and a half-initialised chain accepts samples and silently drops
    them, so the next track reports success and makes no sound.
    """
    data = _tone_mp3(tmp_path, seconds=6.0)
    track = await ingest(data, tmp_path / "t.wav", max_seconds=6.0)

    backend = FakeBackend(speed=1.0)
    await backend.connect()
    pushes = {"open": 0, "torn": 0}
    original = backend.push_audio

    async def watched(samples):
        pushes["open"] += 1
        try:
            await original(samples)
        except asyncio.CancelledError:      # pragma: no cover - the assertion
            pushes["torn"] += 1             # is below; this must never happen
            raise

    backend.push_audio = watched
    sink = AudioSink(backend, lead_s=0.05, warmup_s=0.0)
    await sink.prepare()
    player = MusicPlayer(sink, backend)

    playing = asyncio.ensure_future(player.play(track.path, max_seconds=6.0))
    await asyncio.sleep(0.6)
    assert await player.stop() is True

    played = await playing
    assert played.stopped is True
    assert played.stats.audio_seconds < 5.0, "it really ended early"
    assert pushes["torn"] == 0, "a push must never be cancelled mid-flight"


@pytest.mark.asyncio
async def test_a_track_cannot_escape_a_stop(tmp_path):
    """Found on hardware: a play starting between a stop's two steps was never
    tracked by it, and ran to the 120s cap while every stop reported success.
    """
    data = _tone_mp3(tmp_path, seconds=6.0)
    track = await ingest(data, tmp_path / "t.wav", max_seconds=6.0)

    backend = FakeBackend(speed=1.0)
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.05, warmup_s=0.0)
    await sink.prepare()
    player = MusicPlayer(sink, backend)

    # A stop and a play racing each other, which is what two buttons on two
    # pages of the console actually produce.
    first = asyncio.ensure_future(player.play(track.path, max_seconds=6.0))
    await asyncio.sleep(0.3)
    second = asyncio.ensure_future(player.play(track.path, max_seconds=6.0))
    await asyncio.sleep(0.3)
    await player.stop()

    results = await asyncio.gather(first, second)
    assert all(r.stopped for r in results), "neither may outlive the stop"
    assert player.playing is False
    for r in results:
        assert r.stats.audio_seconds < 5.0


@pytest.mark.asyncio
async def test_only_one_track_plays_at_a_time(tmp_path):
    """Two tracks pushing into the same speaker is not a degraded experience,
    it is noise — and it is what the escaped task produced."""
    data = _tone_mp3(tmp_path, seconds=3.0)
    track = await ingest(data, tmp_path / "t.wav", max_seconds=3.0)

    backend = FakeBackend(speed=1.0)
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.05, warmup_s=0.0)
    await sink.prepare()
    player = MusicPlayer(sink, backend)

    concurrent = {"peak": 0, "now": 0}
    original = backend.push_audio

    async def counted(samples):
        concurrent["now"] += 1
        concurrent["peak"] = max(concurrent["peak"], concurrent["now"])
        try:
            await original(samples)
        finally:
            concurrent["now"] -= 1

    backend.push_audio = counted

    await asyncio.gather(
        player.play(track.path, max_seconds=3.0),
        player.play(track.path, max_seconds=3.0),
    )
    assert concurrent["peak"] == 1


@pytest.mark.asyncio
async def test_a_stop_during_the_announcement_stops_the_song(tmp_path):
    """The window that produced the unstoppable track on hardware.

    A song is announced before it starts. For those two seconds nothing was
    registered as playing, so a stop found nothing to stop and the music began
    immediately afterwards — and then nothing could reach it.
    """
    data = _tone_mp3(tmp_path, seconds=6.0)
    track = await ingest(data, tmp_path / "t.wav", max_seconds=6.0)

    backend = FakeBackend(speed=1.0)
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.05, warmup_s=0.0)
    await sink.prepare()
    player = MusicPlayer(sink, backend)

    token = player.arm()
    assert player.playing is True, "committed, even before a sample is pushed"

    async def announce_then_play():
        await asyncio.sleep(0.4)            # stands in for the spoken line
        return await player.play(track.path, max_seconds=6.0, token=token)

    singing = asyncio.ensure_future(announce_then_play())
    await asyncio.sleep(0.1)
    assert await player.stop() is True

    played = await singing
    assert played.stopped is True
    assert played.stats.audio_seconds == 0.0, "it never started"
    assert player.playing is False


@pytest.mark.asyncio
async def test_a_song_still_plays_when_nobody_interrupts_it(tmp_path):
    """The guard must not swallow the ordinary case."""
    data = _tone_mp3(tmp_path, seconds=2.0)
    track = await ingest(data, tmp_path / "t.wav", max_seconds=2.0)

    backend = FakeBackend(speed=0.0)
    await backend.connect()
    sink = AudioSink(backend, lead_s=0.0, warmup_s=0.0)
    await sink.prepare()
    player = MusicPlayer(sink, backend)

    token = player.arm()
    played = await player.play(track.path, max_seconds=5.0, token=token)
    assert played.stopped is False
    assert played.stats.audio_seconds > 1.5
