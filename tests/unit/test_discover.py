"""Finding the robot: a port being open is not a robot."""

import pytest

from reachy_claw.core import discover


@pytest.mark.asyncio
async def test_something_listening_that_is_not_a_daemon_is_not_reported(monkeypatch):
    """Reporting a robot that is not there is worse than finding nothing."""
    import httpx

    async def reachable(_host, _timeout):
        return True

    monkeypatch.setattr(discover, "_reachable", reachable)
    monkeypatch.setattr(discover, "local_networks", lambda: [])

    def handler(_request):
        return httpx.Response(200, json={"hello": "i am a web server"})

    # The real class is captured first: patching the name and then calling it
    # inside the stub is a stub that constructs itself for ever.
    real = httpx.AsyncClient

    class _Client:
        def __init__(self, **_kw):
            self._inner = real(transport=httpx.MockTransport(handler))

        async def __aenter__(self):
            return self._inner

        async def __aexit__(self, *_exc):
            await self._inner.aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    assert await discover._identify("10.0.0.9", "en0", 1.0) is None


@pytest.mark.asyncio
async def test_a_daemon_is_reported_with_what_it_said(monkeypatch):
    import httpx

    def handler(_request):
        return httpx.Response(200, json={"version": "1.8.4", "robot_name": "小智"})

    # The real class is captured first: patching the name and then calling it
    # inside the stub is a stub that constructs itself for ever.
    real = httpx.AsyncClient

    class _Client:
        def __init__(self, **_kw):
            self._inner = real(transport=httpx.MockTransport(handler))

        async def __aenter__(self):
            return self._inner

        async def __aexit__(self, *_exc):
            await self._inner.aclose()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    found = await discover._identify("10.0.0.9", "en0", 1.0)

    assert found is not None
    assert found.version == "1.8.4"
    assert found.robot_name == "小智"
    assert found.round_trip_ms >= 0


def test_it_only_looks_at_networks_this_machine_is_on():
    """A narrow search on its own subnets, not a sweep of the building."""
    for interface, network in discover.local_networks():
        assert network.prefixlen == 24
        assert not network.network_address.is_loopback
        assert interface


@pytest.mark.asyncio
async def test_the_configured_address_is_asked_first(monkeypatch):
    """It is the most likely answer, and asking costs one request whether or
    not the scan finds it again."""
    asked: list[str] = []

    async def reachable(host, _timeout):
        asked.append(host)
        return False

    monkeypatch.setattr(discover, "_reachable", reachable)
    monkeypatch.setattr(discover, "local_networks", lambda: [])
    # And mDNS, which was left unstubbed and made this a live DNS lookup. It
    # passed only while the configured address and whatever the network
    # answered were the same string. On a wired link mDNS actually resolves —
    # to a different address — and the test finally said so.
    def _no_mdns(_name):
        raise OSError("no mDNS in tests")

    monkeypatch.setattr(discover.socket, "gethostbyname", _no_mdns)

    await discover.find_robots(known="198.51.100.193")
    assert asked == ["198.51.100.193"]


def test_the_timeouts_are_generous_enough_for_a_bad_link():
    """A tight timeout finds nothing on a bad link, which is exactly when
    somebody is looking — and "not found" would send them hunting for a fault
    that is not there. A round trip here has reached 1.3 seconds."""
    import inspect

    defaults = inspect.signature(discover.find_robots).parameters
    assert defaults["connect_timeout_s"].default >= 0.5
    assert defaults["http_timeout_s"].default >= 3.0
