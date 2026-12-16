"""Camera service and reachy_see.

Probe C is the reason this layer exists: on the real robot the first frame
took 1.32s-8.80s and the stream stalled for up to 4.1s. Grabbing a frame when
the tool is called would make the person in front of the robot wait that long,
so a background task keeps the newest frame and the tool answers from cache.
"""

import asyncio
import base64
import json

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.errors import CameraUnavailable, ErrorCode, NotConnected
from reachy_claw.mcp.server import create_server
from reachy_claw.vision.camera import CameraService

from .conftest import connected_client


async def test_capture_is_served_from_cache_not_the_stream():
    """The whole point: a tool call must not wait on the video stream."""
    backend = FakeBackend()
    await backend.connect()
    camera = CameraService(backend, poll_interval_s=0.01)
    await camera.start()
    await camera.capture()          # warm the cache

    loop = asyncio.get_running_loop()
    started = loop.time()
    frame = await camera.capture()
    elapsed_ms = (loop.time() - started) * 1000

    assert elapsed_ms < 5.0, f"cached capture took {elapsed_ms:.1f}ms"
    assert frame.jpeg.startswith(b"\xff\xd8\xff")   # JPEG magic
    await camera.stop()


async def test_frames_are_downscaled_and_encoded():
    backend = FakeBackend(frame_size=(720, 1280))
    await backend.connect()
    camera = CameraService(backend, poll_interval_s=0.01, max_width=640)
    await camera.start()

    frame = await camera.capture()

    assert frame.width == 640
    assert frame.height == 360          # aspect ratio preserved
    await camera.stop()


async def test_no_frames_at_all_reports_a_clear_error():
    backend = FakeBackend(frames_available=False)
    await backend.connect()
    camera = CameraService(backend, poll_interval_s=0.01, first_frame_timeout_s=0.2)
    await camera.start()

    with pytest.raises(CameraUnavailable) as exc:
        await camera.capture()

    assert "within" in exc.value.message
    assert exc.value.remedy
    await camera.stop()


async def test_a_stalled_stream_is_reported_rather_than_served_silently():
    """A 30s-old frame is not the live scene; the agent must be told."""
    backend = FakeBackend()
    await backend.connect()
    camera = CameraService(backend, poll_interval_s=0.01, stale_after_s=0.15)
    await camera.start()
    await camera.capture()
    await camera.stop()             # freeze the cache
    await asyncio.sleep(0.25)

    with pytest.raises(CameraUnavailable) as exc:
        await camera.capture()
    assert "stalled" in exc.value.message


async def test_a_broken_backend_does_not_spin():
    """Same lesson as the motion arbiter: one failure must not become a loop."""

    class BrokenCamera(FakeBackend):
        def __init__(self):
            super().__init__()
            self.attempts = 0

        async def get_frame(self):
            self.attempts += 1
            raise NotConnected("Not connected to the robot")

    backend = BrokenCamera()
    await backend.connect()
    camera = CameraService(backend, poll_interval_s=0.01, error_backoff_s=0.1)
    await camera.start()
    await asyncio.sleep(0.35)

    assert backend.attempts < 10, f"hot loop: {backend.attempts} attempts in 0.35s"
    await camera.stop()


async def test_controller_reports_frame_age_so_the_agent_can_judge_it():
    controller = ReachyController(Config(), FakeBackend())
    async with controller:
        envelope, jpeg = await controller.capture_image()

    assert envelope.ok
    assert jpeg is not None
    assert "age_ms" in envelope.data
    assert envelope.data["width"] > 0


async def test_camera_failure_returns_an_envelope_not_an_exception():
    cfg = Config()
    cfg.vision.first_frame_timeout_s = 0.2
    controller = ReachyController(cfg, FakeBackend(frames_available=False))
    async with controller:
        envelope, jpeg = await controller.capture_image()

    assert envelope.ok is False
    assert envelope.error.code is ErrorCode.CAMERA_UNAVAILABLE
    assert envelope.error.remedy
    assert jpeg is None


async def test_reachy_see_returns_an_envelope_and_a_jpeg_over_mcp():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        result = await client.call_tool("reachy_see", {})

    text_blocks = [b for b in result.content if type(b).__name__ == "TextContent"]
    image_blocks = [b for b in result.content if type(b).__name__ == "ImageContent"]

    envelope = json.loads(text_blocks[0].text)
    assert envelope["ok"] is True
    assert envelope["data"]["age_ms"] >= 0

    assert len(image_blocks) == 1
    assert image_blocks[0].mime_type == "image/jpeg"
    assert base64.b64decode(image_blocks[0].data).startswith(b"\xff\xd8\xff")


async def test_capabilities_now_advertise_vision():
    server = create_server(Config(), fake=True)
    async with connected_client(server) as client:
        caps = json.loads(
            (await client.read_resource("reachy://capabilities")).contents[0].text
        )

    assert caps["vision"] is True
    assert caps["sprint"] >= 3


async def test_a_dark_frame_is_flagged_so_the_agent_does_not_invent_a_scene():
    """A VLM handed a black image will describe a room that is not there."""

    class DarkCamera(FakeBackend):
        async def get_frame(self):
            import numpy as np
            return np.full((240, 320, 3), 4, dtype=np.uint8)

    controller = ReachyController(Config(), DarkCamera())
    async with controller:
        envelope, jpeg = await controller.capture_image()

    assert envelope.ok is True          # the frame is real, just unusable
    assert envelope.data["too_dark"] is True
    assert envelope.data["brightness"] < 12
    assert jpeg is not None


async def test_a_normal_frame_is_not_flagged_as_dark():
    controller = ReachyController(Config(), FakeBackend())
    async with controller:
        envelope, _ = await controller.capture_image()

    assert envelope.data["too_dark"] is False


@pytest.mark.asyncio
async def test_a_photo_taken_while_the_robot_sways_holds_it_still_first():
    """Why a conversation could not see and the demo button always could.

    The robot sways while it listens and thinks, so a frame grabbed from the
    cache during a conversation was taken mid-movement and came out blurred —
    and the vision model, correctly, said it could not make out what it was
    looking at. The demo photo has always been sharp for the accidental
    reason that the robot is idle when somebody presses the button.
    """
    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController
    from reachy_claw.motion.presets import PRESETS

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        await controller.arbiter.play_ambient(PRESETS["listening"])
        await asyncio.sleep(0.05)
        assert controller.arbiter.ambient_motion, "the robot should be swaying"

        envelope, jpeg = await controller.capture_image()
        assert envelope.ok and jpeg

        # The hold owns the motors while the shutter is open, and the sway
        # comes back on its own afterwards — the arbiter resumes what it
        # preempted, so a photograph does not end the listening animation.
        deadline = asyncio.get_running_loop().time() + 2.0
        while not controller.arbiter.ambient_motion:
            assert asyncio.get_running_loop().time() < deadline, (
                "the animation did not resume after the photograph"
            )
            await asyncio.sleep(0.02)
    finally:
        await controller.stop()


@pytest.mark.asyncio
async def test_a_photo_of_a_still_robot_does_not_wait_for_anything():
    """The demo button is quick, and has to stay quick."""
    import time

    from reachy_claw.backend.fake import FakeBackend
    from reachy_claw.core.config import Config
    from reachy_claw.core.controller import ReachyController

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    await controller.start()
    try:
        started = time.perf_counter()
        envelope, jpeg = await controller.capture_image()
        elapsed = time.perf_counter() - started
        assert envelope.ok and jpeg
        assert elapsed < 0.2, f"nothing was moving; the photo took {elapsed:.2f}s"
    finally:
        await controller.stop()
