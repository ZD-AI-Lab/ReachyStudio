"""One button that looks for the usual problems and fixes what it can.

The Bridge runs on machines nobody is debugging. When it gets stuck there, the
person in front of it has a console and no log, so the console has to do what
a person with a terminal would do: run the checks, apply the repairs that are
safe to apply, and say plainly what is left.

What it will do
    reconnect the link, restart the camera and the audio services, wake the
    motors, and drop a stale audio backlog.

What it will not do
    restart itself, change the robot's audio DSP, reboot the robot, or quit
    another application. Those either need a person's judgement or leave the
    machine in a state this code cannot see, and a repair button that makes
    things worse is worse than no button.

Every step reports whether it ran, whether it worked, and what to try next
when it did not. A repair that says "fixed" without checking is the failure
this whole project keeps finding, so the checks are run again afterwards and
the second reading is the one reported.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .preflight import Severity, run_preflight

logger = logging.getLogger("reachy_claw.repair")

#: Checks whose failure this can act on. Everything else is reported for a
#: person to deal with — the environment ones need a shell, not a button.
_REPAIRABLE = frozenset({"daemon", "motors", "media", "robot_lock"})


@dataclass(slots=True)
class Step:
    name: str
    ok: bool
    detail: str
    remedy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail,
                "remedy": self.remedy}


@dataclass(slots=True)
class Report:
    checks: list[Step] = field(default_factory=list)
    actions: list[Step] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return all(step.ok for step in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "checks": [s.to_dict() for s in self.checks],
            "actions": [s.to_dict() for s in self.actions],
        }


def _steps(config: Config, *, include_gstreamer: bool) -> list[Step]:
    return [
        Step(check.name, check.severity is not Severity.FAIL,
             check.detail, check.remedy or "")
        for check in run_preflight(config, include_gstreamer=include_gstreamer)
    ]


async def _restart_media(config: Config) -> Step:
    """Release the robot's media devices and take them again.

    Two plain HTTP calls to the daemon. Deliberately not a daemon restart and
    not an SSH command: this module is allowed to reach for the daemon's own
    documented endpoints and nothing heavier.
    """
    import asyncio
    import urllib.request

    base = config.robot.base_url

    def _post(path: str) -> None:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(base + path, data=b"{}",
                                         headers={"Content-Type": "application/json"})
        opener.open(request, timeout=8).read()

    try:
        await asyncio.to_thread(_post, "/api/media/release")
        await asyncio.sleep(2.0)
        await asyncio.to_thread(_post, "/api/media/acquire")
        await asyncio.sleep(3.0)
        return Step("重启机器人的媒体服务", True, "已重新获取摄像头/麦克风/扬声器")
    except Exception as exc:
        return Step(
            "重启机器人的媒体服务", False, str(exc).strip() or type(exc).__name__,
            "机器人可能需要重启一次。",
        )


async def repair(controller, config: Config) -> Report:
    """Diagnose, fix what is safe to fix, then diagnose again."""
    report = Report()

    # The first reading is the diagnosis. gstreamer is skipped: warming a cold
    # registry takes three minutes and is not a thing to do behind a button.
    before = _steps(config, include_gstreamer=False)
    broken = {step.name for step in before if not step.ok}
    logger.info("repair: %d problem(s) — %s", len(broken), sorted(broken) or "none")

    # -- the repairs, in the order a person would try them ---------------
    # Before reconnecting: a reconnect cannot fix a signalling server that is
    # not listening, and after a power cycle that is exactly what is wrong
    # while every other reading looks healthy. Release and re-acquire brings
    # it back — measured, on the morning this was found.
    if "media" in broken:
        report.actions.append(await _restart_media(config))

    if not controller.connection.is_connected() or broken & _REPAIRABLE:
        result = await controller.reconnect()
        report.actions.append(Step(
            "重新连接", result.ok,
            "链路已重建" if result.ok else result.error.message,
            "" if result.ok else (result.error.remedy or ""),
        ))
    else:
        problems = await controller.restore_services()
        report.actions.append(Step(
            "重启相机与音频", not problems,
            "都已就绪" if not problems else "；".join(problems),
            "" if not problems else "如果反复失败，试试重新连接。",
        ))

    if controller.connection.is_connected():
        can_move = await controller.ensure_can_move()
        report.actions.append(Step(
            "唤醒电机", can_move,
            "电机已启用" if can_move else "电机仍未启用",
            "" if can_move else "确认机器人已通电并且没有被按住。",
        ))

        # A backlog makes the next recording contain the past, which reads as
        # the robot mishearing rather than as a buffer nobody cleared.
        try:
            await controller.connection.backend.clear_input_buffer()
            report.actions.append(Step("清空麦克风积压", True, "已清空"))
        except Exception as exc:
            report.actions.append(Step("清空麦克风积压", False, str(exc)))

    # The second reading is the one reported. Saying "fixed" without looking
    # again is the failure this project keeps finding.
    report.checks = _steps(config, include_gstreamer=False)
    still = [s for s in report.checks if not s.ok]
    logger.info("repair: %d problem(s) left", len(still))
    return report
