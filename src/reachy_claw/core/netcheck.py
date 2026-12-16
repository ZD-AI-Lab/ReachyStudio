"""Measure the cloud paths, because "it feels slow" is not a number.

Reported: for a whole morning every instruction that went through a model was
slow, while direct motion commands stayed fast. That shape — the LAN quick,
the cloud slow — is what a bad uplink looks like, and it is also what a bad
afternoon at the vendor looks like, and nothing here recorded which.

Nothing recorded it because nothing was watching. The robot link has a
round-trip figure on the status page; the four cloud paths had none, so the
only evidence left by the time anybody asked was a memory of waiting.

This is the missing measurement, taken on demand:

    reachy-claw netcheck

Real calls, not pings. A TCP handshake to a host says nothing about how long
that host takes to start speaking, and the number a person actually waits on
is time-to-first-audio, not time-to-connect.

Recognition is the one path not measured here, because probing it needs audio
and a voice. It is also, measured on the robot, the largest single cost in a
turn — 1527ms and 1671ms against 985ms for the model. `reachy-claw runs`
reports it from real turns, which is the better source for it anyway.
"""

from __future__ import annotations

import asyncio
import re
import statistics
import subprocess
import time
from dataclasses import dataclass, field

from .config import Config

#: Short enough that a person runs it while wondering, long enough that one
#: unlucky sample does not become the answer.
DEFAULT_ROUNDS = 3

#: What the robot says while being measured. A real sentence, because
#: synthesis time depends on length and a two-character probe would flatter
#: the result.
PROBE_LINE = "你好，我是小智同学，很高兴见到你。"


@dataclass
class Path:
    """One cloud path, and what it measured."""

    name: str
    what: str
    times_ms: list[float] = field(default_factory=list)
    error: str = ""
    skipped: str = ""

    @property
    def median_ms(self) -> float | None:
        return statistics.median(self.times_ms) if self.times_ms else None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name, "what": self.what,
            "median_ms": round(self.median_ms) if self.median_ms else None,
            "min_ms": round(min(self.times_ms)) if self.times_ms else None,
            "max_ms": round(max(self.times_ms)) if self.times_ms else None,
            "samples": len(self.times_ms),
            "error": self.error, "skipped": self.skipped,
        }


def uplink() -> dict[str, str]:
    """Which interface reaches the internet, and how good it looks.

    The robot is on its own wire with no gateway, so the interface named here
    is never the robot's — which is the point. When the cloud is slow and the
    robot is fast, this is the link to suspect.
    """
    out: dict[str, str] = {}
    try:
        route = subprocess.run(["route", "-n", "get", "default"],
                               capture_output=True, text=True, timeout=5).stdout
        for line in route.splitlines():
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if key == "interface":
                out["接口"] = value
            elif key == "gateway":
                out["网关"] = value
    except Exception as exc:
        out["接口"] = f"读不到（{type(exc).__name__}）"

    try:
        air = subprocess.run(["system_profiler", "SPAirPortDataType"],
                             capture_output=True, text=True, timeout=20).stdout
        block = air.split("Current Network Information:", 1)
        if len(block) > 1:
            found = re.search(r"Signal / Noise:\s*(-?\d+) dBm / (-?\d+) dBm",
                              block[1])
            rate = re.search(r"Transmit Rate:\s*(\S+)", block[1])
            if found:
                signal, noise = int(found.group(1)), int(found.group(2))
                out["Wi-Fi 信号"] = f"{signal} dBm，噪声 {noise} dBm，信噪比 {signal - noise} dB"
            if rate:
                out["Wi-Fi 速率"] = f"{rate.group(1)} Mbps"
    except Exception:
        pass       # not on Wi-Fi, or the tool is not there; not worth an error
    return out


def first_hop(gateway: str, count: int = 20) -> str:
    """How steady the first hop is — the single most diagnostic number here.

    Measured during the afternoon this was written: the wire to the robot ran
    1.0-2.6ms with a 0.36ms spread, while the router one Wi-Fi hop away ran
    2.6-307ms with a 54ms spread and lost nothing. Zero loss is what makes
    this hard to see — every request eventually succeeds, so nothing errors,
    and a turn that crosses the hop six times just takes six chances at a
    third of a second.

    That also explains the shape people report: motion commands go down the
    robot's own cable and never touch this, so they stay fast while anything
    that reaches a model gets slow. And it explains two machines going wrong
    together, since they share the hop rather than any of their own software.
    """
    if not gateway:
        return "没有网关，跳过"
    try:
        out = subprocess.run(["ping", "-c", str(count), "-i", "0.3", gateway],
                             capture_output=True, text=True,
                             timeout=count * 0.3 + 15).stdout
    except Exception as exc:
        return f"测不了（{type(exc).__name__}）"
    times = [float(m) for m in re.findall(r"time=([\d.]+) ms", out)]
    if not times:
        return "一个包都没回来"
    times.sort()
    lost = re.search(r"([\d.]+)% packet loss", out)
    worst = times[-1]
    spread = statistics.pstdev(times) if len(times) > 1 else 0.0
    verdict = ("稳" if worst < 50 and spread < 15
               else "抖得厉害" if worst > 200 or spread > 50
               else "有点抖")
    return (f"最小 {times[0]:.0f}ms　中位 {statistics.median(times):.0f}ms　"
            f"最大 {worst:.0f}ms　起伏 {spread:.0f}ms　"
            f"丢包 {lost.group(1) if lost else '?'}%　→ {verdict}")


def proxy_state(config: Config) -> dict[str, str]:
    """Whether a proxy sits in front of the cloud, and whether we use it.

    Both halves matter and they are different questions. httpx's `trust_env`
    reads the *macOS system proxy* as well as the environment, so a machine
    with a proxy app running routes through it even from a shell that has no
    proxy variables at all. Every provider here defaults to "direct" for that
    reason; this reports what is configured rather than assuming it.
    """
    import urllib.request

    system = urllib.request.getproxies()
    out = {
        "机器上的代理": ", ".join(f"{k}={v}" for k, v in sorted(system.items()))
        or "没有",
    }
    for label, value in (("语音", config.audio.network),
                         ("模型", config.model.network),
                         ("对话", config.agent.network)):
        out[f"{label}走代理"] = "是" if value == "system" else "否（直连）"
    return out


#: Looked up on its own, before anything connects. A resolver that answers
#: slowly delays every new cloud connection and touches nothing on the LAN —
#: which is exactly the shape of "direct motion is fast, anything through a
#: model is slow", and it is shared by every machine on the same network, so
#: two laptops go wrong together for a reason neither of them contains.
DNS_HOSTS = (
    "api.deepseek.com",
    "openspeech.bytedance.com",
    "ark.cn-beijing.volces.com",
)


def resolvers() -> str:
    """Which DNS servers this machine is using, in order."""
    try:
        out = subprocess.run(["scutil", "--dns"], capture_output=True,
                             text=True, timeout=5).stdout
    except Exception as exc:
        return f"读不到（{type(exc).__name__}）"
    seen: list[str] = []
    for line in out.splitlines():
        found = re.search(r"nameserver\[\d+\]\s*:\s*(\S+)", line)
        if found and found.group(1) not in seen:
            seen.append(found.group(1))
    return ", ".join(seen) or "没有"


async def _resolve_once(host: str) -> float:
    """One name lookup, timed. Not cached by us — the resolver may cache it,
    which is fine: what matters is how long an answer takes to arrive."""
    loop = asyncio.get_running_loop()
    began = time.perf_counter()
    await loop.getaddrinfo(host, 443)
    return (time.perf_counter() - began) * 1000


async def _dns(config: Config) -> float:
    """The slowest of the three lookups. One bad name is enough to stall a
    turn, so the worst is the number that describes the experience."""
    worst = 0.0
    for host in DNS_HOSTS:
        worst = max(worst, await _resolve_once(host))
    return worst


async def _tts_first_audio(config: Config) -> float:
    from ..audio.tts.doubao import DoubaoTTS

    tts = DoubaoTTS(
        api_key=config.audio.doubao_api_key, voice=config.audio.doubao_voice,
        speed=float(config.audio.doubao_speed or 1.0),
        network=config.audio.network,
    )
    began = time.perf_counter()
    try:
        async for chunk in tts.stream(PROBE_LINE):
            if chunk:
                break
        return (time.perf_counter() - began) * 1000
    finally:
        await tts.aclose()


async def _brain_answer(config: Config) -> float:
    from ..mcp.server import build_brain

    brain = build_brain(config)
    began = time.perf_counter()
    try:
        await brain.respond("你好", [])
        return (time.perf_counter() - began) * 1000
    finally:
        await brain.aclose()


async def _vision_host(config: Config) -> float:
    """The vision model's host, reached the way the vision model reaches it.

    Only the handshake: describing a picture costs seconds of the model's own
    time, which would bury the transport this is trying to measure. When this
    fails, vision is blind — and that failure is silent everywhere else.
    """
    import httpx

    began = time.perf_counter()
    async with httpx.AsyncClient(
        timeout=20, trust_env=(config.model.network == "system"),
    ) as client:
        await client.get("https://ark.cn-beijing.volces.com/api/v3/")
    return (time.perf_counter() - began) * 1000


async def measure(config: Config, rounds: int = DEFAULT_ROUNDS) -> list[Path]:
    """Run each path `rounds` times. One failure does not stop the others."""
    paths = [
        Path("域名解析", "三个云端主机里最慢的一个"),
        Path("说话（TTS）", "从请求到第一段声音"),
        Path("视觉主机", "握手往返，不含模型思考"),
        Path("对话模型", "一次完整回答"),
    ]
    probes = (
        (paths[0], _dns, True, ""),
        (paths[1], _tts_first_audio, bool(config.audio.doubao_api_key),
         "没填豆包语音 Key"),
        (paths[2], _vision_host, True, ""),
        (paths[3], _brain_answer, config.agent.brain != "fake",
         "对话模型还没选（现在是 fake）"),
    )
    for path, probe, wanted, why in probes:
        if not wanted:
            path.skipped = why
            continue
        for _ in range(rounds):
            try:
                path.times_ms.append(await probe(config))
            except Exception as exc:
                path.error = f"{type(exc).__name__}: {str(exc).strip()[:120]}"
                break
    return paths


def verdict(paths: list[Path], hop: str = "") -> str:
    """One line, so the answer does not have to be read out of a table.

    The first hop is checked before anything else. When it is unsteady every
    number below it is unsteady too, and reading them as "the model is slow"
    sends somebody to change a model that was never the problem.
    """
    if "抖得厉害" in hop:
        return ("路由器那一跳就在抖 —— 云端的数字都是它的后果，别照着换模型。"
                "换 5GHz 信道、离路由器近一点，或者用网线上网")
    broken = [p.name for p in paths if p.error]
    if broken:
        return f"有走不通的：{'、'.join(broken)}"
    dns = next((p for p in paths if p.name == "域名解析"), None)
    if dns is not None and dns.median_ms is not None and dns.median_ms > 300:
        # Called out on its own because it is the one cause that is not in
        # this machine: every device on the network shares the resolver, and
        # it delays new connections while leaving the robot's own wire alone.
        return (f"域名解析要 {dns.median_ms:.0f}ms —— 每次云端调用都先付这笔钱。"
                f"换个 DNS 试试（223.5.5.5 或 119.29.29.29）")
    slow = [p.name for p in paths
            if p.median_ms is not None and p.median_ms > 3000]
    if slow:
        return f"通，但慢：{'、'.join(slow)} 超过 3 秒"
    measured = [p for p in paths if p.times_ms]
    if not measured:
        return "什么都没测到 —— 先把 Key 填上"
    return "云端都正常"


async def run_async(config: Config, rounds: int = DEFAULT_ROUNDS) -> dict[str, object]:
    """The same report, from inside a running event loop.

    The console needs this: `run` starts its own loop, and calling that from
    a request handler raises rather than measuring anything. The three
    blocking probes — ping, route, system_profiler — go to a thread, because
    twenty packets at 0.3s is six seconds of a console that answers nothing
    else, including the status poll that says the robot is still there.
    """
    paths = await measure(config, rounds)
    up = await asyncio.to_thread(uplink)
    up["DNS 服务器"] = await asyncio.to_thread(resolvers)
    up["到路由器"] = await asyncio.to_thread(first_hop, up.get("网关", ""))
    return {
        "uplink": up,
        "proxy": proxy_state(config),
        "paths": [p.to_dict() for p in paths],
        "verdict": verdict(paths, up.get("到路由器", "")),
    }


def run(config: Config, rounds: int = DEFAULT_ROUNDS) -> dict[str, object]:
    return asyncio.run(run_async(config, rounds))
