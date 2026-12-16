"""Which cable the camera and microphone actually use."""

import socket
from collections import namedtuple

import pytest

from reachy_claw.core import media_path
from reachy_claw.core.media_path import MediaPathMeter, robot_interface, second_path

Addr = namedtuple("Addr", "family address netmask")
Io = namedtuple("Io", "bytes_recv")


@pytest.fixture
def two_nics(monkeypatch):
    """This Mac on 2026-09-14: a cable to the robot and Wi-Fi to the office."""
    import psutil
    monkeypatch.setattr(psutil, "net_if_addrs", lambda: {
        "en1": [Addr(socket.AF_INET, "198.51.100.125", "255.255.255.0")],
        "en8": [Addr(socket.AF_INET, "192.0.2.10", "255.255.255.0")],
        "lo0": [Addr(socket.AF_INET, "127.0.0.1", "255.0.0.0")],
    })


def test_the_interface_facing_the_robot_is_found_by_subnet(two_nics):
    assert robot_interface("192.0.2.20") == "en8"
    assert robot_interface("198.51.100.195") == "en1"


def test_a_routed_robot_has_no_interface_to_judge(two_nics):
    assert robot_interface("172.16.0.9") is None
    assert robot_interface("reachy-mini.local") is None


def _feed(meter, *pairs):
    """Feed (seconds, bytes) snapshots; return the last reading."""
    reading = None
    for now, received, age in pairs:
        reading = meter.read(age, counters={"en8": Io(received)}, now=now)
    return reading


def test_the_stream_on_the_cable_reads_ok(two_nics):
    """Measured with the robot's Wi-Fi off: 1101 KB/s on the cable."""
    r = _feed(MediaPathMeter("192.0.2.20"),
              (0.0, 0, 30), (5.0, 1101 * 1024 * 5, 30))
    assert r.verdict == "ok" and r.interface == "en8"
    assert round(r.rx_kbps) == 1101


def test_the_stream_gone_elsewhere_is_named(two_nics):
    """Measured with the robot's Wi-Fi on: 18 KB/s on the cable while the camera
    ran, and a status page that said everything was fine."""
    r = _feed(MediaPathMeter("192.0.2.20"),
              (0.0, 0, 30), (5.0, 18 * 1024 * 5, 30))
    assert r.verdict == "elsewhere"
    assert "nmcli radio wifi off" in r.detail


def test_no_camera_means_no_verdict(two_nics):
    """A quiet cable with no stream is not the stream going elsewhere — the
    camera may simply have stopped, which has its own row."""
    r = _feed(MediaPathMeter("192.0.2.20"),
              (0.0, 0, None), (5.0, 1024, None))
    assert r.verdict == "unknown"
    stale = _feed(MediaPathMeter("192.0.2.20"),
                  (0.0, 0, 9000), (5.0, 1024, 9000))
    assert stale.verdict == "unknown"


def test_the_first_poll_does_not_guess(two_nics):
    r = MediaPathMeter("192.0.2.20").read(30, counters={"en8": Io(5_000_000)}, now=0.0)
    assert r.verdict == "unknown" and r.rx_kbps is None


def test_a_counter_that_goes_backwards_is_not_a_negative_rate(two_nics):
    """Interfaces reset their counters when they come back up."""
    r = _feed(MediaPathMeter("192.0.2.20"),
              (0.0, 9_000_000, 30), (5.0, 100, 30))
    assert r.rx_kbps == 0


def test_one_address_leaves_nothing_to_choose_between(monkeypatch):
    def refuse(*_a, **_kw):
        raise AssertionError("should not even try")
    monkeypatch.setattr(socket, "create_connection", refuse)
    assert second_path("192.0.2.20", None) is None
    assert second_path("192.0.2.20", "192.0.2.20") is None


def test_a_stale_wifi_address_is_not_a_second_path(monkeypatch):
    """With the radio off the daemon kept reporting 198.51.100.195. Asking the
    address, not the daemon, is what tells those apart."""
    def unreachable(*_a, **_kw):
        raise OSError("no route")
    monkeypatch.setattr(socket, "create_connection", unreachable)
    assert second_path("192.0.2.20", "198.51.100.195") is None


def test_a_reachable_wifi_address_is_a_second_path(monkeypatch):
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: Conn())
    assert second_path("192.0.2.20", "198.51.100.195") == "198.51.100.195"
