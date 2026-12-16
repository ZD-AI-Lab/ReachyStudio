"""The repair button: for machines nobody is debugging."""

import pytest

from reachy_claw.backend.fake import FakeBackend
from reachy_claw.core import repair as repair_module
from reachy_claw.core.config import Config
from reachy_claw.core.controller import ReachyController
from reachy_claw.core.preflight import Check, Severity
from reachy_claw.core.repair import repair


def _stub_checks(monkeypatch, *checks: Check) -> list[list[Check]]:
    """Serve one list of checks per call, so before and after can differ."""
    calls: list[list[Check]] = []
    rounds = list(checks) or [()]

    def fake(_cfg, **_kw):
        result = list(rounds[min(len(calls), len(rounds) - 1)])
        calls.append(result)
        return result

    monkeypatch.setattr(repair_module, "run_preflight", fake)
    return calls


@pytest.mark.asyncio
async def test_it_reports_the_second_reading_not_the_first(monkeypatch):
    """Saying "fixed" without looking again is the failure this project keeps
    finding, so the checks run once more and that reading is the answer."""
    broken = [Check("daemon", Severity.FAIL, "连不上", "检查机器人电源")]
    healed = [Check("daemon", Severity.PASS, "daemon 1.8.4")]
    _stub_checks(monkeypatch, broken, healed)

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        report = await repair(controller, Config())

    assert report.healthy is True
    assert [c.name for c in report.checks] == ["daemon"]
    assert report.checks[0].detail == "daemon 1.8.4"


@pytest.mark.asyncio
async def test_a_problem_it_cannot_fix_is_reported_with_its_remedy(monkeypatch):
    """The environment ones need a shell, not a button."""
    stuck = [Check("proxy", Severity.FAIL, "代理挡着", 'export NO_PROXY=...')]
    _stub_checks(monkeypatch, stuck)

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        report = await repair(controller, Config())

    assert report.healthy is False
    assert report.checks[0].remedy.startswith("export")


@pytest.mark.asyncio
async def test_it_reconnects_when_the_link_is_down(monkeypatch):
    _stub_checks(monkeypatch, [Check("daemon", Severity.PASS, "ok")])

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        await controller.connection.disconnect()
        assert controller.connection.is_connected() is False

        report = await repair(controller, Config())

        assert controller.connection.is_connected() is True
        assert any(a.name == "重新连接" and a.ok for a in report.actions)


@pytest.mark.asyncio
async def test_a_healthy_robot_gets_the_lighter_repair(monkeypatch):
    """Tearing down a working link to prove a point is not a repair."""
    _stub_checks(monkeypatch, [Check("daemon", Severity.PASS, "ok")])

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        report = await repair(controller, Config())

        names = [a.name for a in report.actions]
        assert "重启相机与音频" in names
        assert "重新连接" not in names


@pytest.mark.asyncio
async def test_every_action_says_whether_it_worked(monkeypatch):
    _stub_checks(monkeypatch, [Check("daemon", Severity.PASS, "ok")])

    controller = ReachyController(Config(), FakeBackend(speed=0.0))
    async with controller:
        report = await repair(controller, Config())

    assert report.actions, "it did something"
    for action in report.actions:
        assert action.detail, f"{action.name} said what happened"
        if not action.ok:
            assert action.remedy, f"{action.name} said what to try next"


@pytest.mark.asyncio
async def test_it_never_touches_the_things_that_need_a_person():
    """Restarting itself, changing the robot's DSP or rebooting it either need
    judgement or leave the machine somewhere this code cannot see."""
    import ast
    import inspect

    # The code, not the prose: the docstring says what it will not do, and
    # naming a thing in order to rule it out must not trip the check.
    tree = ast.parse(inspect.getsource(repair_module))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            node.body = [
                n for n in node.body
                if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                        and isinstance(n.value.value, str))
            ] or [ast.Pass()]
    code = ast.unparse(ast.fix_missing_locations(tree))

    for forbidden in ("audio/config/apply", "PP_ECHOONOFF", "reboot",
                      "execv", "sys.exit", "osascript", "subprocess"):
        assert forbidden not in code, forbidden
