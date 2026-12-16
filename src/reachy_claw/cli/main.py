"""reachy-claw — the Sprint 1 command line.

Two commands, both aimed at making failures legible:

    reachy-claw doctor    run the preflight self-check
    reachy-claw demo      exercise every motion preset on the robot
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any
import time

from rich.console import Console
from rich.table import Table

from ..backend.fake import FakeBackend
from ..backend.reachy import ReachyBackend
from ..core.config import Config
from ..core.controller import ReachyController
from ..core.preflight import Severity, run_preflight
from ..motion.presets import AGENT_MOTIONS
from ..obs.trace import setup_logging
from ..state.manager import State

console = Console()
logger = logging.getLogger("reachy_claw.cli")

_STYLE = {Severity.PASS: "green", Severity.WARN: "yellow", Severity.FAIL: "red"}


DEFAULT_LOCK = "reachy-claw.pid"


def claim_robot(path: str | None = None):
    """Refuse to start if another Bridge already holds the robot.

    Every command that opens a connection takes this. Guarding only one of
    them left `serve` and `web` able to run together, which is exactly the
    contention that makes a motion visibly happen while the call reports an
    error, and audio report success while nothing comes out of the speaker —
    the second client has taken over the WebRTC session, and nothing in the
    reply can show it.
    """
    from ..core.lock import AlreadyRunning, SingleInstance

    # Resolved at call time, not bound as a default: a default argument is
    # captured when the function is defined, so the path could never be
    # changed afterwards.
    lock = SingleInstance(path or DEFAULT_LOCK)
    try:
        lock.acquire()
    except AlreadyRunning as exc:
        console.print(f"[red]{exc}[/red]")
        return None
    return lock


def _config(args: argparse.Namespace):
    """The configuration every command sees, from one place.

    The database is the source of truth — it is what the settings page writes
    and what `web` and `serve` read. `doctor`, `demo` and `listen` read a YAML
    file instead, and after the robot moved onto a cable they went on checking
    the address it used to have: the self-check built for a machine where
    nobody can read a log reported the robot unreachable, because it was
    asking the wrong one.

    A YAML file still wins when it is really there, because that is how the
    project has always been able to run against a second robot without
    touching the database. It just no longer wins by default.
    """
    from ..store.db import SettingsStore
    from ..store.settings import resolve

    # Only when asked for by name. It used to default to "config.yaml", so a
    # file left in the working directory silently outranked the settings page
    # — which is how `doctor` came to be checking an address the robot had
    # not used for a day, on the very tool built to say whether the robot is
    # reachable.
    path = getattr(args, "config", "") or ""
    if path and Path(path).exists():
        logger.info("configuration from %s (not the database)", path)
        return Config.load(path)
    store = SettingsStore(getattr(args, "db", "reachy-claw.db"))
    try:
        return resolve(store).config
    finally:
        store.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _config(args)
    console.print(f"[bold]Preflight[/bold]  robot={cfg.robot.host}:{cfg.robot.port}\n")
    checks = run_preflight(
        cfg, include_robot=not args.offline, include_gstreamer=not args.skip_gst
    )

    table = Table(show_header=True, header_style="bold", box=None, padding=(0, 2))
    table.add_column("")
    table.add_column("CHECK")
    table.add_column("DETAIL", overflow="fold")
    for c in checks:
        mark = {"PASS": "✓", "WARN": "!", "FAIL": "✗"}[str(c.severity)]
        table.add_row(f"[{_STYLE[c.severity]}]{mark}[/]", c.name, c.detail)
    console.print(table)

    problems = [c for c in checks if c.remedy and c.severity is not Severity.PASS]
    if problems:
        blocking = any(c.severity is Severity.FAIL for c in problems)
        # A warning already has a workaround applied; calling it "fix these
        # first" next to "Ready." tells the operator two opposite things.
        console.print(
            "\n[bold]Fix these first[/bold]" if blocking else "\n[bold]Worth fixing[/bold]"
        )
        for c in problems:
            console.print(f"  [{_STYLE[c.severity]}]{c.name}[/]")
            console.print(f"    {c.remedy}")

    failed = [c for c in checks if c.severity is Severity.FAIL]
    if failed:
        console.print(f"\n[red]{len(failed)} blocking problem(s).[/red]")
        return 1
    console.print("\n[green]Ready.[/green]")
    return 0


async def _demo(args: argparse.Namespace) -> int:
    cfg = _config(args)
    setup_logging(cfg.logging.level, cfg.logging.json)

    if args.fake:
        backend = FakeBackend(speed=1.0)
        console.print("[yellow]Using FakeBackend — no hardware will move.[/yellow]\n")
    else:
        backend = ReachyBackend(
            cfg.robot.host, cfg.robot.port, connect_timeout_s=cfg.robot.connect_timeout_s
        )

    lock = None if args.fake else claim_robot()
    if lock is None and not args.fake:
        return 1
    controller = ReachyController(cfg, backend)
    t0 = time.perf_counter()
    try:
        await controller.start()
    except Exception as exc:
        console.print(f"[red]Could not start:[/red] {exc}")
        remedy = getattr(exc, "remedy", None)
        if remedy:
            console.print(f"  try: {remedy}")
        return 1
    console.print(f"connected in {time.perf_counter() - t0:.2f}s\n")

    try:
        ms = await controller.acknowledge(State.THINKING)
        console.print(f"acknowledge -> first motor command: [bold]{ms:.1f}ms[/bold] (budget 200ms)")
        await asyncio.sleep(args.hold)
        await controller.state.to_idle()

        names = args.motions or [m for m in AGENT_MOTIONS if m != "neutral"]
        for name in names:
            result = await controller.play_motion(name)
            outcome = result.data.get("outcome") if result.ok else result.error.code
            colour = "green" if result.ok else "red"
            console.print(f"  [{colour}]{name:16}[/] {outcome}")
            await asyncio.sleep(0.25)

        await controller.reset_pose()
        console.print("\nreturned to neutral")
        return 0
    finally:
        await controller.stop()
        if lock is not None:
            lock.release()


def cmd_demo(args: argparse.Namespace) -> int:
    return asyncio.run(_demo(args))


async def _listen(args: argparse.Namespace) -> int:
    """Push-to-talk. V0.1 has no wake word, so a turn starts here."""
    from ..mcp.server import build_asr

    cfg = _config(args)
    setup_logging(cfg.logging.level, cfg.logging.json)
    backend = (
        FakeBackend(speed=1.0) if args.fake
        else ReachyBackend(cfg.robot.host, cfg.robot.port)
    )
    lock = None if args.fake else claim_robot()
    if lock is None and not args.fake:
        return 1
    controller = ReachyController(cfg, backend, asr=build_asr(cfg))
    try:
        await controller.start()
    except Exception as exc:
        console.print(f"[red]Could not start:[/red] {exc}")
        if lock is not None:
            lock.release()
        return 1

    try:
        while True:
            console.print("\n[bold]Press Enter to talk[/bold] (Ctrl-C to quit)", end="")
            try:
                await asyncio.to_thread(input)
            except (EOFError, KeyboardInterrupt):
                return 0
            console.print(f"[cyan]listening for {args.seconds:g}s...[/cyan]")
            result = await controller.listen(args.seconds)
            if not result.ok:
                console.print(f"  [red]{result.error.code}[/] {result.error.message}")
                continue
            data = result.data
            if not data["heard_speech"]:
                console.print(
                    f"  [yellow]nothing heard[/] (level {data['level']}, "
                    f"{data['recorded_s']}s)"
                )
            else:
                console.print(f"  [green]heard:[/] {data['transcript']}")
                console.print(
                    f"  [dim]{data['recorded_s']}s recorded, "
                    f"ASR {data['asr_latency_ms']}ms[/dim]"
                )
            await controller.state.to_idle()
    except KeyboardInterrupt:
        return 0
    finally:
        await controller.stop()
        if lock is not None:
            lock.release()


def cmd_listen(args: argparse.Namespace) -> int:
    return asyncio.run(_listen(args))


async def _web(args: argparse.Namespace) -> int:
    """Serve the local control page. Owns the robot for the whole session."""
    import uvicorn

    from ..mcp.server import build_asr, build_tts
    from ..store.db import SettingsStore
    from ..store.settings import resolve
    from ..web.app import create_app

    store = SettingsStore(args.db)
    if store.migrations:
        # Said out loud: the database on disk is not the one that was opened.
        console.print(
            f"[yellow]数据库已升级：新增 {', '.join(store.migrations)}[/yellow]"
        )
    resolved = resolve(store)
    cfg = resolved.config
    setup_logging(cfg.logging.level, cfg.logging.json)
    for key in resolved.unknown:
        console.print(f"[yellow]配置项 {key!r} 本版本不认识，已忽略[/yellow]")

    # Configuring should not require the robot to be free — or present. The
    # robot may be busy with a soak run, or simply not built yet.
    lock = None
    if not args.config_only:
        lock = claim_robot()
        if lock is None:
            console.print(
                "[dim]提示：加 --config-only 可以只开配置页面，不占用机器人。[/dim]"
            )
            return 1

    backend = (
        FakeBackend(speed=1.0) if (args.fake or args.config_only)
        else ReachyBackend(cfg.robot.host, cfg.robot.port)
    )
    # Configuration must remain accessible before the user has supplied keys
    # or installed local models. No provider is needed in this mode.
    if args.config_only:
        from ..audio.tts.fake import FakeTTS
        from ..audio.asr.fake import FakeASR
        tts, asr = FakeTTS(), FakeASR()
    else:
        tts, asr = build_tts(cfg), build_asr(cfg)
    controller = ReachyController(cfg, backend, tts=tts, asr=asr)
    if args.config_only:
        console.print("[yellow]仅配置模式：不连接机器人，动作与试听按钮不可用。[/yellow]")
    try:
        if not args.config_only:
            await controller.start()
    except Exception as exc:
        console.print(f"[red]无法连接机器人：[/red] {exc}")
        console.print("[dim]页面仍会启动，可以先填配置。[/dim]")

    app = create_app(store, controller, config_only=args.config_only)
    console.print(f"\n  控制台  [bold]http://{args.host}:{args.port}[/bold]")
    console.print(f"  数据库  {store.path}\n")
    server = uvicorn.Server(uvicorn.Config(
        app, host=args.host, port=args.port, log_level="warning", access_log=False,
    ))
    try:
        await server.serve()
    finally:
        await controller.stop()
        store.close()
        if lock is not None:
            lock.release()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    return asyncio.run(_web(args))


async def _wake(args: argparse.Namespace) -> int:
    """Measure how often a wake word fires in this room.

    Vendors quote accuracy in quiet conditions. What decides whether this
    approach works is how often it fires by accident where the robot actually
    lives, and only a measurement in that room can say.
    """
    from ..store.db import SettingsStore
    from ..store.settings import resolve
    from ..wake.listener import WakeListener

    cfg = resolve(SettingsStore(args.db)).config
    setup_logging(cfg.logging.level, cfg.logging.json)
    if args.engine == "openwakeword":
        from ..wake.openwakeword_engine import OpenWakeWordDetector

        threshold = 0.5 if args.threshold is None else args.threshold
        detector = OpenWakeWordDetector(args.phrase or "hey_jarvis", threshold=threshold)
    else:
        from ..wake.sherpa_engine import (
            DEFAULT_KEYWORDS, DEFAULT_THRESHOLD, KeywordError, SherpaKeywordDetector,
        )

        threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
        try:
            detector = SherpaKeywordDetector(
                args.keyword or DEFAULT_KEYWORDS, threshold=threshold,
            )
        except KeywordError as exc:
            console.print(f"[red]唤醒词写错了：[/red]{exc}")
            return 1
    lock = claim_robot()
    if lock is None:
        return 1

    controller = ReachyController(cfg, ReachyBackend(cfg.robot.host, cfg.robot.port))
    try:
        await controller.start()
    except Exception as exc:
        console.print(f"[red]无法连接机器人：[/red] {exc}")
        lock.release()
        return 1

    console.print(
        f"\n  监听 [bold]{detector.name}[/bold]  阈值 {threshold}  "
        f"时长 {args.minutes:g} 分钟"
    )
    console.print("  [dim]正常说话、正常开会即可，不要刻意说唤醒词。Ctrl-C 提前结束。[/dim]\n")

    listener = WakeListener(controller, detector, clip_dir=args.clips)
    try:
        stats = await listener.run(duration_s=args.minutes * 60)
    except KeyboardInterrupt:
        listener.stop()
        stats = listener.stats
    finally:
        await controller.stop()
        lock.release()

    console.print(f"\n[bold]结果[/bold]  {stats.elapsed_s/60:.1f} 分钟")
    console.print(f"  音频          {stats.audio_seconds/60:.1f} 分钟 "
                  f"({stats.frames} 帧)")
    console.print(f"  误触发        [bold]{len(stats.detections)}[/bold] 次 "
                  f"→ 折合 {stats.per_hour:.1f} 次/小时")
    console.print(f"  链路中断      {stats.drops} 次，重连 {stats.reconnects} 次")
    # openWakeWord reports a continuous score, so how close the room came to
    # the line is worth a number. The keyword spotter reports a match or
    # nothing, so there is no near miss to show.
    peak = getattr(detector, "peak_score", None)
    if peak is not None:
        margin = ("远低于阈值" if peak < threshold / 10
                  else "接近阈值" if peak < threshold else "超过阈值")
        console.print(f"  峰值分数      {peak:.4g}（阈值 {threshold}，{margin}）")
    for i, d in enumerate(stats.detections):
        angle = f"{d.angle_rad:.2f}rad" if d.angle_rad is not None else "?"
        clip = stats.clips[i].path.name if i < len(stats.clips) else "-"
        console.print(
            f"    +{d.at - stats.started_at:6.1f}s  「{d.phrase}」  "
            f"方向 {angle}  录音 {clip}"
        )
    if stats.clips:
        console.print(f"\n  误触发录音已存到 [bold]{args.clips}/[/bold]，直接听就知道被什么触发的")
    if not stats.detections:
        console.print("\n  [green]没有误触发。这个环境对唤醒词是友好的。[/green]")
    return 0


def cmd_wake(args: argparse.Namespace) -> int:
    return asyncio.run(_wake(args))


async def _talk(args: argparse.Namespace) -> int:
    """Take turns with the robot from the terminal.

    One turn at a time for now: interrupting is possible on this hardware but
    is not built yet. Press Enter to give it a turn rather than waiting for a
    wake word, which is not wired into the loop either.
    """
    from ..agent.loop import ConversationLoop
    from ..mcp.server import build_asr, build_brain, build_tts
    from ..store.db import SettingsStore
    from ..store.settings import resolve

    store = SettingsStore(args.db)
    resolved = resolve(store)
    cfg = resolved.config
    setup_logging(cfg.logging.level, cfg.logging.json)

    lock = claim_robot()
    if lock is None:
        return 1

    backend = FakeBackend(speed=1.0) if args.fake else ReachyBackend(
        cfg.robot.host, cfg.robot.port
    )
    controller = ReachyController(
        cfg, backend, tts=build_tts(cfg), asr=build_asr(cfg)
    )
    from ..tools.registry import brain_surface

    surface = brain_surface(controller)
    brain = build_brain(cfg, surface.specs)
    console.print(f"  决策方式 [bold]{getattr(brain, 'name', '?')}[/bold]   "
                  f"录音 {args.seconds:.0f}s   说「再见」结束\n")
    try:
        await controller.start()
        loop = ConversationLoop(
            controller, brain,
            listen_seconds=args.seconds,
            max_turns=args.turns,
            cover_wait=cfg.agent.cover_wait,
            tools=surface,
        )
        await loop.prepare()
        while True:
            try:
                input("  按回车开始听（Ctrl-C 退出）… ")
            except (EOFError, KeyboardInterrupt):
                break
            if not await loop.turn():
                break
            if args.turns and loop.stats.turns >= args.turns:
                break

        stats = loop.stats.to_dict()
        console.print()
        table = Table(show_header=True, header_style="bold")
        table.add_column("指标"); table.add_column("值", justify="right")
        for key, label in (
            ("turns", "对话轮数"), ("heard_nothing", "没听到人说话"),
            ("brain_failures", "决策失败"),
            ("answer_ms_p50", "从录完到出声 p50 (ms)"),
            ("answer_ms_max", "最慢 (ms)"),
        ):
            table.add_row(label, str(stats.get(key)))
        console.print(table)
    finally:
        await brain.aclose()
        await controller.stop()
        store.close()
        lock.release()
    return 0


def cmd_talk(args: argparse.Namespace) -> int:
    return asyncio.run(_talk(args))


async def _find(args: argparse.Namespace) -> int:
    """Find the robot on whatever it is plugged into.

    There is no USB connection mode: over a cable the robot is still a network
    device on a different subnet. So the question is not how to connect by
    cable but what address it got this time.
    """
    from ..core.discover import find_robots, local_networks

    setup_logging("WARNING", False)
    nets = local_networks()
    console.print("  搜索范围： " + ("、".join(f"{i} {n}" for i, n in nets) or "（没有可用网卡）"))
    console.print("  [dim]每个地址一次短连接，确认时再问 daemon 一次[/dim]\n")

    from ..store.db import SettingsStore
    from ..store.settings import resolve

    known = resolve(SettingsStore(args.db)).config.robot.host
    robots = await find_robots(known=known)
    if not robots:
        console.print("[yellow]没找到机器人。[/yellow]")
        console.print("[dim]检查它是否上电、是否和这台机器在同一个网络；"
                      "USB 直连的话，先看 ifconfig 里有没有新出现的网卡。[/dim]")
        return 1

    table = Table(show_header=True, header_style="bold")
    table.add_column("地址"); table.add_column("daemon"); table.add_column("往返", justify="right")
    table.add_column("发现方式")
    for robot in robots:
        table.add_row(f"{robot.host}:{robot.port}", robot.version or "?",
                      f"{robot.round_trip_ms:.0f}ms", robot.via)
    console.print(table)
    console.print(f"\n  填进配置页「机器人 → IP 地址」： [bold]{robots[0].host}[/bold]")
    return 0


def cmd_find(args: argparse.Namespace) -> int:
    return asyncio.run(_find(args))



def cmd_runs(args: argparse.Namespace) -> int:
    """Read the run log: what happened, and where the time went.

    This is the command that did not exist on the morning somebody asked
    whether the robot had been slow, and nothing could answer.
    """
    from ..store.runs import DEFAULT_RUNS_NAME, RunLog

    path = args.file or str(Path(args.db).parent / DEFAULT_RUNS_NAME)
    if not Path(path).exists():
        console.print(f"[yellow]还没有记录（{path} 不存在）[/yellow]")
        console.print("[dim]开一次对话，说几句，再回来看。[/dim]")
        return 0

    log = RunLog(path)
    since = time.time() - args.hours * 3600 if args.hours else None
    summary = log.summary(since)
    if not summary["turns"]:
        console.print(f"[yellow]这段时间没有对话（{path}）[/yellow]")
        return 0

    window = (f"最近 {args.hours} 小时" if args.hours else "全部")
    head = Table(title=f"{window}　共 {summary['turns']} 轮", show_header=True)
    head.add_column("环节")
    head.add_column("每轮中位", justify="right")
    # Totals as well, so a one-off 65-second song is visible without being
    # mistaken for the thing that needs fixing.
    head.add_column("这段时间合计", justify="right")
    LABEL = {"asr": "识别（ASR）", "brain": "模型", "cover": "垫场词",
             "tool": "工具", "tts": "合成（TTS）"}
    for key, label in LABEL.items():
        value = summary[f"{key}_ms"]
        if value is None:
            continue
        # The dominant segment is the one to go and look at, so it is the one
        # made hard to miss.
        mark = "  ← 最耗时" if key == summary["slowest"] else ""
        style = "bold yellow" if key == summary["slowest"] else ""
        total = summary.get("totals", {}).get(f"{key}_ms", 0)
        whole = f"{total/1000:.1f}s" if total >= 1000 else f"{total}ms"
        head.add_row(label, f"[{style}]{value}ms{mark}[/{style}]" if style
                     else f"{value}ms", f"[dim]{whole}[/dim]")
    head.add_row("[dim]每轮合计[/dim]", f"[dim]{summary['total_ms']}ms[/dim]", "")
    console.print(head)

    rows = log.recent(limit=args.limit, since=since)
    if not args.quiet and rows:
        table = Table(title=f"最近 {len(rows)} 轮")
        for column in ("时间", "听到", "说了", "识别", "模型", "合成", "最慢"):
            table.add_column(column, justify="right" if column not in
                             ("听到", "说了", "最慢", "时间") else "left")
        for row in rows:
            def ms(name):
                value = row[name]
                return f"{value:.0f}" if value is not None else "—"
            table.add_row(
                time.strftime("%m-%d %H:%M", time.localtime(row["at"])),
                (row["heard"] or "")[:18], (row["said"] or "")[:22],
                ms("asr_ms"), ms("brain_ms"), ms("tts_ms"),
                LABEL.get(row["slowest"], row["slowest"] or "—"),
            )
        console.print(table)
    log.close()
    return 0


def cmd_netcheck(args: argparse.Namespace) -> int:
    """Time the cloud paths. No robot, no motors — just the network."""
    from ..core import netcheck
    from ..store.db import SettingsStore
    from ..store.settings import resolve

    config = resolve(SettingsStore(args.db)).config
    console.print(f"[dim]每条路测 {args.rounds} 次，用的是真实调用，不是 ping[/dim]\n")
    report = netcheck.run(config, rounds=args.rounds)

    where = Table(show_header=False, box=None, pad_edge=False)
    for key, value in {**report["uplink"], **report["proxy"]}.items():
        where.add_row(f"[dim]{key}[/dim]", str(value))
    console.print(where)
    console.print()

    table = Table(title="云端往返")
    table.add_column("环节")
    table.add_column("中位", justify="right")
    table.add_column("最快", justify="right")
    table.add_column("最慢", justify="right")
    table.add_column("说明")
    for path in report["paths"]:
        if path["skipped"]:
            table.add_row(path["name"], "—", "—", "—", f"[dim]跳过：{path['skipped']}[/dim]")
        elif path["error"]:
            table.add_row(path["name"], "[red]走不通[/red]", "—", "—", f"[red]{path['error']}[/red]")
        else:
            # Colour on the median only: one slow sample in three is weather,
            # a slow median is the path.
            colour = "red" if path["median_ms"] > 3000 else (
                "yellow" if path["median_ms"] > 1500 else "green")
            table.add_row(
                path["name"],
                f"[{colour}]{path['median_ms']}ms[/{colour}]",
                f"{path['min_ms']}ms", f"{path['max_ms']}ms", path["what"],
            )
    console.print(table)
    console.print(f"\n{report['verdict']}")
    console.print(
        "[dim]机器人自己那条链路不在这里 —— 它走网线，状态页上的「链路往返」才是它。[/dim]"
    )
    return 0 if not any(p["error"] for p in report["paths"]) else 1


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the MCP server on stdio. Logs go to stderr; stdout is the protocol."""
    from ..mcp.server import create_server

    # The database is the single source of configuration. `web` read it while
    # `serve` read the YAML, so the same robot answered to two different
    # configurations depending on which command started it — the MCP server
    # spoke with the placeholder tone while the console used the real voice.
    from ..store.db import SettingsStore
    from ..store.settings import resolve

    store = SettingsStore(args.db)
    resolved = resolve(store)
    cfg = resolved.config
    setup_logging(cfg.logging.level, cfg.logging.json)
    for key in resolved.unknown:
        logger.warning("ignoring unrecognised setting %r", key)
    lock = None if args.fake else claim_robot()
    if lock is None and not args.fake:
        return 1
    try:
        server = create_server(
            cfg, fake=args.fake, skip_preflight=args.skip_preflight, store=store,
        )
        if args.console:
            return _serve_with_console(server, store, args)
        server.run(transport="stdio")
    finally:
        if lock is not None:
            lock.release()
        store.close()
    return 0


def _serve_with_console(server: Any, store: Any, args: argparse.Namespace) -> int:
    """MCP and the console from one process, sharing one robot.

    Only one process may hold the robot, so these were mutually exclusive: an
    agent over MCP meant no console, and the console meant no agent. They were
    never in conflict about the robot — they were in conflict about the lock —
    and now that the tools live in a registry rather than inside the MCP
    layer, one process can offer both doors onto the same room.

    stdout belongs to the protocol, so the console's address goes to stderr
    like every other log line.
    """
    import uvicorn

    from ..web.app import create_app

    controller = server.reachy_controller

    async def run() -> None:
        await controller.start()
        web = uvicorn.Server(uvicorn.Config(
            create_app(store, controller),
            host=args.console_host, port=args.console_port,
            log_level="warning", access_log=False,
        ))
        logger.info(
            "console on http://%s:%d, MCP on stdio",
            args.console_host, args.console_port,
        )
        serving = asyncio.ensure_future(web.serve())
        try:
            await server.run_stdio_async()
        finally:
            web.should_exit = True
            try:
                await asyncio.wait_for(serving, 5)
            except (TimeoutError, asyncio.TimeoutError):
                serving.cancel()
            await controller.stop()

    asyncio.run(run())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ReachyStudio — voice, vision and motion for Reachy Mini Wireless")
    parser.add_argument(
        "--config", default="",
        help="YAML config file; without it, settings come from the database "
             "the console writes (--db)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="run the preflight self-check")
    d.add_argument("--db", default="reachy-claw.db")
    d.add_argument("--offline", action="store_true", help="skip checks that need the robot")
    d.add_argument("--skip-gst", action="store_true", help="skip the GStreamer registry check")
    d.set_defaults(func=cmd_doctor)

    m = sub.add_parser("demo", help="play the motion presets")
    m.add_argument("--db", default="reachy-claw.db")
    m.add_argument("--fake", action="store_true", help="use FakeBackend, move nothing")
    m.add_argument("--hold", type=float, default=2.0, help="seconds to hold the thinking animation")
    m.add_argument("motions", nargs="*", help="motion names (default: all agent motions)")
    m.set_defaults(func=cmd_demo)

    s = sub.add_parser("serve", help="run the MCP server on stdio")
    s.add_argument("--db", default="reachy-claw.db")
    s.add_argument("--fake", action="store_true", help="use FakeBackend, move nothing")
    s.add_argument("--skip-preflight", action="store_true",
                   help="start even if preflight reports a blocking problem")
    s.add_argument("--console", action="store_true",
                   help="serve the control page from this process too")
    s.add_argument("--console-host", default="127.0.0.1")
    s.add_argument("--console-port", type=int, default=8765)
    s.set_defaults(func=cmd_serve)

    l = sub.add_parser("listen", help="push-to-talk: press Enter, speak, see the transcript")
    l.add_argument("--db", default="reachy-claw.db")
    l.add_argument("--fake", action="store_true", help="use FakeBackend and FakeASR")
    l.add_argument("--seconds", type=float, default=5.0, help="recording window")
    l.set_defaults(func=cmd_listen)

    w = sub.add_parser("web", help="serve the local control page")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--db", default="reachy-claw.db")
    w.add_argument("--fake", action="store_true", help="use FakeBackend, move nothing")
    w.add_argument("--config-only", action="store_true",
                   help="serve the settings page without claiming the robot")
    w.set_defaults(func=cmd_web)

    k = sub.add_parser("wake", help="measure wake-word false accepts in this room")
    k.add_argument("--minutes", type=float, default=60.0)
    k.add_argument("--engine", choices=("sherpa", "openwakeword"), default="sherpa",
                   help="sherpa: the Chinese wake words (default); openwakeword: English only")
    k.add_argument("--keyword", action="append",
                   help='sherpa keyword line, repeatable, e.g. "x iǎo zh ì t óng x ué @小智同学"')
    k.add_argument("--phrase", default=None, help="openwakeword model name")
    k.add_argument("--threshold", type=float, default=None,
                   help="default 0.25 for sherpa, 0.5 for openwakeword")
    k.add_argument("--db", default="reachy-claw.db")
    k.add_argument("--clips", default="results/wake-clips",
                   help="where to save audio around each false accept")
    k.set_defaults(func=cmd_wake)

    f = sub.add_parser("find", help="find the robot's address on this network")
    f.add_argument("--db", default="reachy-claw.db")
    f.set_defaults(func=cmd_find)

    t = sub.add_parser("talk", help="take turns with the robot")
    t.add_argument("--seconds", type=float, default=5.0, help="recording window")
    t.add_argument("--turns", type=int, default=0, help="stop after N (0 = no limit)")
    t.add_argument("--fake", action="store_true", help="use FakeBackend, move nothing")
    t.add_argument("--db", default="reachy-claw.db")
    t.set_defaults(func=cmd_talk)

    n = sub.add_parser("netcheck", help="time the cloud paths (no robot needed)")
    n.add_argument("--rounds", type=int, default=3, help="samples per path")
    n.add_argument("--db", default="reachy-claw.db")
    n.set_defaults(func=cmd_netcheck)

    r = sub.add_parser("runs", help="what happened, and where the time went")
    r.add_argument("--hours", type=float, default=0,
                   help="only the last N hours (0 = everything)")
    r.add_argument("--limit", type=int, default=20, help="how many turns to list")
    r.add_argument("--quiet", action="store_true", help="totals only, no list")
    r.add_argument("--file", default="", help="a run log somewhere else")
    r.add_argument("--db", default="reachy-claw.db")
    r.set_defaults(func=cmd_runs)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
