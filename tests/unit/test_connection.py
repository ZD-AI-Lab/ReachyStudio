"""Connection lifecycle: fail fast when held, retry when merely unreachable."""

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core.config import Config
from reachy_claw.core.connection import ConnectionManager
from reachy_claw.core.errors import RobotBusy, RobotUnreachable

import pytest


def _cfg() -> Config:
    cfg = Config()
    cfg.timeouts.reconnect_backoff_s = [0.01, 0.01, 0.01]
    return cfg


async def test_busy_fails_immediately_without_retrying():
    """Retrying cannot help when another client owns the robot."""
    backend = FakeBackend(fail_on_connect=RobotBusy("held", "quit Control"))
    cm = ConnectionManager(backend, _cfg())

    with pytest.raises(RobotBusy) as exc:
        await cm.ensure_connected()

    assert backend.connect_count == 1
    assert exc.value.remedy == "quit Control"


async def test_unreachable_retries_with_backoff_then_raises():
    backend = FakeBackend(fail_on_connect=RobotUnreachable("down"))
    cm = ConnectionManager(backend, _cfg())

    with pytest.raises(RobotUnreachable):
        await cm.ensure_connected()

    assert backend.connect_count == 3


async def test_reconnects_after_a_drop_without_restarting_anything():
    backend = FakeBackend()
    cm = ConnectionManager(backend, _cfg())
    await cm.connect()
    assert cm.is_connected()

    await backend.disconnect()          # simulate the network dropping
    assert not cm.is_connected()

    await cm.ensure_connected()
    assert cm.is_connected()
    assert backend.connect_count == 2


async def test_reset_drops_and_reestablishes():
    backend = FakeBackend()
    cm = ConnectionManager(backend, _cfg())
    await cm.connect()
    await cm.reset()
    assert cm.is_connected()
    assert backend.disconnect_count == 1
    assert backend.connect_count == 2


async def test_status_when_disconnected_is_not_an_error():
    cm = ConnectionManager(FakeBackend(), _cfg())
    status = await cm.get_status()
    assert status.connected is False
