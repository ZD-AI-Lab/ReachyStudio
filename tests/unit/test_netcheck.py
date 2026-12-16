"""The network probe: what it concludes, given numbers."""

import pytest

from reachy_claw.core import netcheck
from reachy_claw.core.netcheck import Path


def _path(name: str, *times: float, error: str = "", skipped: str = "") -> Path:
    p = Path(name, "")
    p.times_ms = list(times)
    p.error, p.skipped = error, skipped
    return p


def test_a_shaky_first_hop_outranks_everything_below_it():
    """When the router is unsteady every cloud number is its consequence, and
    reading them as "the model is slow" sends somebody to change a model that
    was never the problem."""
    said = netcheck.verdict(
        [_path("对话模型", 9000.0)],
        hop="最小 3ms　中位 4ms　最大 307ms　起伏 55ms　丢包 0.0%　→ 抖得厉害",
    )
    assert "路由器" in said
    assert "换模型" in said, "it has to say what NOT to do; that is the trap"


def test_a_steady_hop_lets_the_cloud_numbers_speak():
    said = netcheck.verdict(
        [_path("对话模型", 9000.0)],
        hop="最小 3ms　中位 4ms　最大 9ms　起伏 1ms　丢包 0.0%　→ 稳",
    )
    assert "对话模型" in said and "路由器" not in said


def test_a_path_that_will_not_connect_beats_a_slow_one():
    said = netcheck.verdict([
        _path("说话（TTS）", 4000.0),
        _path("视觉主机", error="ConnectError"),
    ])
    assert "视觉主机" in said


def test_slow_dns_is_named_rather_than_left_inside_the_totals():
    """It is the one cause that is not in this machine: every device shares
    the resolver, so two laptops go wrong together for a reason neither of
    them contains."""
    said = netcheck.verdict([_path("域名解析", 1600.0, 1700.0)])
    assert "域名解析" in said and "DNS" in said


def test_nothing_measured_says_so_rather_than_reporting_health():
    said = netcheck.verdict([_path("说话（TTS）", skipped="没填豆包语音 Key")])
    assert "正常" not in said


def test_everything_fine_says_so():
    assert netcheck.verdict([
        _path("域名解析", 5.0), _path("说话（TTS）", 400.0),
    ]) == "云端都正常"


@pytest.mark.asyncio
async def test_a_path_that_fails_does_not_stop_the_others():
    """A morning where one endpoint is unreachable is exactly when the other
    numbers matter most."""
    from reachy_claw.core.config import Config

    config = Config()          # fake brain, no keys: only DNS should run
    paths = await netcheck.measure(config, rounds=1)
    names = [p.name for p in paths]
    assert names == ["域名解析", "说话（TTS）", "视觉主机", "对话模型"]
    assert next(p for p in paths if p.name == "说话（TTS）").skipped
    assert next(p for p in paths if p.name == "对话模型").skipped


def test_the_first_hop_reading_survives_a_machine_with_no_gateway():
    assert "跳过" in netcheck.first_hop("")


@pytest.mark.asyncio
async def test_the_report_can_be_built_from_inside_a_running_loop(monkeypatch):
    """The console calls this from a request handler. `run` starts its own
    event loop, which from inside one raises rather than measuring anything —
    so the page would have shown an error where the numbers should be."""
    from reachy_claw.core.config import Config

    monkeypatch.setattr(netcheck, "uplink", lambda: {"接口": "en1", "网关": "10.0.0.1"})
    monkeypatch.setattr(netcheck, "resolvers", lambda: "1.1.1.1")
    monkeypatch.setattr(netcheck, "first_hop", lambda gw, count=20: f"ping {gw}")

    report = await netcheck.run_async(Config(), rounds=1)

    assert set(report) == {"uplink", "proxy", "paths", "verdict"}
    assert report["uplink"]["到路由器"] == "ping 10.0.0.1"
    assert [p["name"] for p in report["paths"]][0] == "域名解析"


@pytest.mark.asyncio
async def test_the_blocking_probes_do_not_run_on_the_event_loop(monkeypatch):
    """Twenty packets at 0.3s is six seconds of a console that answers nothing
    else — including the status poll that says the robot is still there."""
    import asyncio
    import threading

    from reachy_claw.core.config import Config

    loop_thread = threading.get_ident()
    ran_on: list[int] = []

    def slow_ping(gateway, count=20):
        ran_on.append(threading.get_ident())
        return "ok"

    monkeypatch.setattr(netcheck, "uplink", lambda: {"网关": "10.0.0.1"})
    monkeypatch.setattr(netcheck, "resolvers", lambda: "1.1.1.1")
    monkeypatch.setattr(netcheck, "first_hop", slow_ping)

    ticks = 0

    async def keep_counting():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.001)

    beat = asyncio.ensure_future(keep_counting())
    await netcheck.run_async(Config(), rounds=1)
    beat.cancel()

    assert ran_on and ran_on[0] != loop_thread, "the ping blocked the console"
    assert ticks > 0
