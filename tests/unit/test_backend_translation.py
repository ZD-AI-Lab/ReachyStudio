"""SDK errors must arrive at the tool layer as typed Bridge errors.

Found on hardware: a dropped link raised a bare exception carrying
"Lost connection with the server.", which escaped the BridgeError handler,
took the untyped recovery path and crashed it.
"""

import pytest

from reachy_claw.backend.reachy import ReachyBackend
from reachy_claw.core.errors import NotConnected


class _Stub:
    def __init__(self, exc: Exception):
        self._exc = exc

    def goto_target(self, **_kw):
        raise self._exc

    def set_target(self, **_kw):
        raise self._exc


@pytest.mark.parametrize(
    "message",
    ["Lost connection with the server.", "Connection closed", "Broken pipe"],
)
async def test_dropped_link_becomes_not_connected(message):
    backend = ReachyBackend("10.0.0.1")
    backend._mini = _Stub(RuntimeError(message))

    with pytest.raises(NotConnected):
        await backend.goto(duration=0.1)

    # The dead handle is dropped so is_connected() is honest and the
    # ConnectionManager knows to reconnect.
    assert backend.is_connected() is False


async def test_unrelated_errors_are_not_swallowed():
    backend = ReachyBackend("10.0.0.1")
    backend._mini = _Stub(ValueError("bad pose"))

    with pytest.raises(ValueError):
        await backend.set_target()

    assert backend.is_connected() is True


class _FlakyThenFine:
    """Times out once, then works — the daemon's observed behaviour."""

    def __init__(self, failures: int = 1):
        self.failures = failures
        self.calls = 0

    def goto_target(self, **_kw):
        self.calls += 1
        if self.calls <= self.failures:
            raise TimeoutError("Task did not complete in time.")


async def test_an_unacknowledged_move_is_retried_once():
    """The robot is visibly executing the move; failing the call would report
    a motion as failed that actually happened."""
    backend = ReachyBackend("10.0.0.1")
    stub = _FlakyThenFine(failures=1)
    backend._mini = stub

    await backend.goto(duration=0.1)        # must not raise

    assert stub.calls == 2


async def test_a_move_that_fails_twice_is_a_real_failure():
    from reachy_claw.core.errors import MotionTimeout

    backend = ReachyBackend("10.0.0.1")
    stub = _FlakyThenFine(failures=5)
    backend._mini = stub

    with pytest.raises(MotionTimeout):
        await backend.goto(duration=0.1)

    assert stub.calls == 2, "one retry, not an unbounded loop"


class _StatusStub:
    """The SDK serves the last status seen on the WebSocket, which can be stale."""

    class _Backend:
        motor_control_mode = "disabled"       # stale cache

    class _Client:
        def get_status(self):
            return type("S", (), {"backend_status": _StatusStub._Backend(),
                                  "version": "1.8.4", "robot_name": "r",
                                  "wireless_version": True})()

    def __init__(self):
        self.client = self._Client()

    def get_present_antenna_joint_positions(self):
        return [0.0, 0.0]


async def test_motor_state_comes_from_the_daemon_not_the_status_cache(monkeypatch):
    """A stale cache made reachy_status and reachy_nod give opposite answers
    about whether the robot could move."""
    backend = ReachyBackend("10.0.0.1")
    backend._mini = _StatusStub()

    class _Session:
        trust_env = True

        def get(self, url, **_kw):
            assert url.endswith("/api/motors/status")
            return type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"mode": "enabled"},   # the truth
            })()

    backend._session = _Session()

    assert await backend.motors_enabled() is True
    status = await backend.get_status()
    assert status.control_mode == "enabled", "status must agree with the motion path"


@pytest.mark.asyncio
async def test_the_robot_is_exempted_from_the_proxy_before_connecting(monkeypatch):
    """The project's most expensive trap: an HTTP proxy swallows the daemon.

    websockets reads NO_PROXY from the environment when the SDK opens the
    connection, so the exemption has to be in place before that, and the
    resulting failure looks like an ordinary network error.
    """
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:7897")
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.delenv("no_proxy", raising=False)

    seen: dict[str, str] = {}
    backend = ReachyBackend("198.51.100.193")

    def _construct():
        import os
        seen["NO_PROXY"] = os.environ["NO_PROXY"]
        seen["no_proxy"] = os.environ["no_proxy"]
        raise RuntimeError("stop here; the environment is what is under test")

    monkeypatch.setattr(backend, "_construct", _construct)
    with pytest.raises(Exception):
        await backend.connect()

    assert "198.51.100.193" in seen["NO_PROXY"]
    assert "198.51.100.193" in seen["no_proxy"], "websockets reads the lowercase one"
    assert "localhost" in seen["NO_PROXY"], "existing exemptions must survive"


@pytest.mark.asyncio
async def test_the_proxy_exemption_is_not_added_twice(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "localhost,198.51.100.193")
    backend = ReachyBackend("198.51.100.193")
    backend._exempt_from_proxy()
    backend._exempt_from_proxy()

    import os
    assert os.environ["NO_PROXY"].count("198.51.100.193") == 1


@pytest.mark.asyncio
async def test_a_stale_direction_is_not_reported_as_a_speaker(monkeypatch):
    """/api/state/doa keeps serving the last angle it latched.

    Measured in a quiet office: speech_detected stayed false for minutes while
    angle sat frozen at 1.48. Reading only the angle makes the robot turn
    towards whoever last spoke, however long ago that was.
    """
    backend = ReachyBackend("198.51.100.193")
    backend._mini = object()          # _require() only checks for a handle

    class _Response:
        def __init__(self, body): self._body = body
        def raise_for_status(self): pass
        def json(self): return self._body

    class _Session:
        def __init__(self, body): self._body = body
        def get(self, *_a, **_kw): return _Response(self._body)

    monkeypatch.setattr(
        backend, "_rest", lambda: _Session({"angle": 1.48, "speech_detected": False}))
    assert await backend.sound_direction() is None

    monkeypatch.setattr(
        backend, "_rest", lambda: _Session({"angle": 2.65, "speech_detected": True}))
    assert await backend.sound_direction() == 2.65


@pytest.mark.asyncio
async def test_status_does_not_wait_for_the_daemons_next_heartbeat():
    """The link round trip was measuring the wrong thing entirely.

    The SDK's get_status() waits on a one-shot event it clears after every
    read, so each call blocks until the daemon's next status push — measured
    at exactly 1000 ms, that being the heartbeat. With the console page and
    the supervisor both reading, one returned at once and the other waited a
    random slice of a second, and the status page reported 5-10 ms alternating
    with 500 ms for a cable whose real round trip is 2 ms.
    """
    from reachy_claw.backend.reachy import ReachyBackend

    calls: list[dict] = []

    class _Client:
        def get_status(self, **kwargs):
            calls.append(kwargs)

            class _S:
                version = "1.8.4"
                robot_name = "reachy_mini"
                wireless_version = True
            return _S()

    class _Mini:
        client = _Client()

        @staticmethod
        def get_present_antenna_joint_positions():
            return (0.25, 0.25)

    backend = ReachyBackend("10.0.0.9", 8000)
    backend._mini = _Mini()

    async def _mode():
        return "enabled"

    backend.motor_mode = _mode  # type: ignore[method-assign]

    status = await backend.get_status()
    assert status.connected and status.control_mode == "enabled"
    assert calls == [{"wait": False}], (
        "a status read must not block on the daemon's heartbeat"
    )


@pytest.mark.asyncio
async def test_status_still_works_before_the_first_heartbeat_arrives():
    """wait=False asserts on an empty cache; the first read has to wait once."""
    from reachy_claw.backend.reachy import ReachyBackend

    seen: list[dict] = []

    class _Client:
        def get_status(self, **kwargs):
            seen.append(kwargs)
            if kwargs.get("wait") is False:
                raise AssertionError("no status received yet")

            class _S:
                version = "1.8.4"
            return _S()

    class _Mini:
        client = _Client()

        @staticmethod
        def get_present_antenna_joint_positions():
            return (0.0, 0.0)

    backend = ReachyBackend("10.0.0.9", 8000)
    backend._mini = _Mini()

    async def _mode():
        return "enabled"

    backend.motor_mode = _mode  # type: ignore[method-assign]

    status = await backend.get_status()
    assert status.daemon_version == "1.8.4"
    assert seen == [{"wait": False}, {}]
