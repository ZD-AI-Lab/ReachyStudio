"""Startup self-check.

Every check here exists because Sprint 0 hit it, and every one of them
originally presented as "the robot is broken".  The point of this module is
that the Bridge never lets an environment fault masquerade as a hardware
fault: each failure names the real cause and the exact command that fixes it.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import requests

from .config import Config, VERIFIED_DAEMON_VERSION, VERIFIED_SDK_VERSION


class Severity(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


@dataclass(slots=True)
class Check:
    name: str
    severity: Severity
    detail: str
    remedy: str | None = None

    @property
    def ok(self) -> bool:
        return self.severity is not Severity.FAIL


def _session(_timeout: float = 5.0) -> requests.Session:
    """A session that ignores the ambient proxy.

    Sprint 0: this Mac exports HTTP_PROXY=127.0.0.1:7897 with a NO_PROXY that
    omits the LAN, so a LAN request gets tunnelled into the proxy, stalls ~7.6s
    and dies with a misleading handshake error.
    """
    s = requests.Session()
    s.trust_env = False
    return s


def check_python() -> Check:
    v = sys.version_info
    if (v.major, v.minor) == (3, 12):
        return Check("python", Severity.PASS, f"Python {platform.python_version()}")
    if (v.major, v.minor) > (3, 12):
        return Check(
            "python",
            Severity.FAIL,
            f"Python {platform.python_version()} — the reachy-mini dependency stack "
            f"has no wheels above 3.12",
            "uv python install 3.12 && uv venv --python 3.12 .venv",
        )
    return Check(
        "python",
        Severity.FAIL,
        f"Python {platform.python_version()} is older than the 3.12 baseline",
        "uv python install 3.12 && uv venv --python 3.12 .venv",
    )


def check_proxy(cfg: Config) -> Check:
    """The single most expensive trap found in Sprint 0.

    The Bridge now exempts the robot itself (core/proxy.py), so this reports
    what the process will actually do rather than what the shell was given.
    """
    from .proxy import exempt_host, proxy_in_environment

    proxy = proxy_in_environment()
    if not proxy:
        return Check("proxy", Severity.PASS, "no proxy configured in environment")

    host = cfg.robot.host
    changed = exempt_host(host)
    if not changed:
        return Check("proxy", Severity.PASS, f"{proxy} set, but {host} is in NO_PROXY")

    return Check(
        "proxy",
        Severity.WARN,
        f"HTTP proxy {proxy} is set and the shell's NO_PROXY did not cover "
        f"{host}; added it for this process. Python reads these env vars, not "
        f"the macOS system proxy exception list.",
        f'export NO_PROXY="{os.environ["NO_PROXY"]}" && export no_proxy="$NO_PROXY"'
        " to fix it for every tool, not just the Bridge",
    )


def check_sdk() -> Check:
    try:
        from importlib.metadata import version

        v = version("reachy_mini")
    except Exception as exc:  # pragma: no cover - import environment issue
        return Check(
            "sdk", Severity.FAIL, f"reachy_mini not importable: {exc}",
            "uv pip install reachy-mini==" + VERIFIED_SDK_VERSION,
        )
    if v == VERIFIED_SDK_VERSION:
        return Check("sdk", Severity.PASS, f"reachy_mini {v}")
    return Check(
        "sdk",
        Severity.WARN,
        f"reachy_mini {v} differs from the verified baseline {VERIFIED_SDK_VERSION}",
        f"uv pip install reachy-mini=={VERIFIED_SDK_VERSION}",
    )


def check_control_app() -> Check:
    """The Reachy Mini Control desktop app contends for the robot."""
    if platform.system() != "Darwin" or shutil.which("pgrep") is None:
        return Check("control_app", Severity.PASS, "not applicable on this platform")
    try:
        out = subprocess.run(
            ["pgrep", "-f", "reachy-mini-control"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return Check("control_app", Severity.PASS, "could not check (ignored)")
    if out.returncode != 0 or not out.stdout.strip():
        return Check("control_app", Severity.PASS, "Reachy Mini Control not running")
    pids = out.stdout.split()
    return Check(
        "control_app",
        Severity.FAIL,
        f"Reachy Mini Control is running (pid {', '.join(pids)}) and holds "
        f"WebSocket connections to the daemon; the SDK's control and signalling "
        f"connections will be refused or dropped. Closing its window is not enough.",
        "osascript -e 'quit app \"Reachy Mini Control\"'",
    )


def _own_lineage() -> set[int]:
    """This process and its ancestors, as far as they can be walked."""
    lineage = {os.getpid()}
    pid = os.getppid()
    for _ in range(10):                     # a shell nest, not a cycle
        if pid <= 1 or pid in lineage:
            break
        lineage.add(pid)
        try:
            parent = subprocess.run(
                ["ps", "-o", "ppid=", "-p", str(pid)],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            pid = int(parent) if parent else 0
        except Exception:
            break
    return lineage


def check_other_bridge() -> Check:
    """Another Bridge process is contention too, not just the Control app.

    Two Bridges on one robot make a motion visibly happen while the call
    reports an error, and audio report success while nothing is heard.
    """
    if shutil.which("pgrep") is None:
        return Check("other_bridge", Severity.PASS, "not applicable on this platform")
    try:
        out = subprocess.run(
            ["pgrep", "-f", "(reachystudio|reachy-claw) (serve|web|demo|listen)"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return Check("other_bridge", Severity.PASS, "could not check (ignored)")
    # Exclude this process and everything that launched it. `pgrep -f`
    # matches command lines, and a shell that ran "reachy-claw serve" has that
    # string in its own — so starting the Bridge from a script reported the
    # script as a competing Bridge and refused to start.
    pids = [p for p in out.stdout.split() if int(p) not in _own_lineage()]
    if not pids:
        return Check("other_bridge", Severity.PASS, "no other Bridge is running")
    return Check(
        "other_bridge",
        Severity.FAIL,
        f"another Bridge is already running (pid {', '.join(pids)}). Two of them "
        f"compete for the robot, and the symptoms are misleading: motions happen "
        f"but report errors, speech reports success but is never heard.",
        f"kill {pids[0]}",
    )


def check_daemon(cfg: Config) -> Check:
    """Note: ICMP is blocked on this robot, so REST is the liveness check."""
    s = _session(cfg.timeouts.rest_s)
    t0 = time.perf_counter()
    try:
        r = s.get(f"{cfg.robot.base_url}/api/daemon/status", timeout=cfg.timeouts.rest_s)
        r.raise_for_status()
        status = r.json()
    except Exception as exc:
        return Check(
            "daemon",
            Severity.FAIL,
            f"daemon unreachable at {cfg.robot.base_url}: {exc}",
            f"Check the robot is powered on and on the LAN. "
            f"ping does not work (ICMP is blocked); use "
            f"curl {cfg.robot.base_url}/api/daemon/status",
        )
    ms = round((time.perf_counter() - t0) * 1000, 1)
    version = status.get("version", "?")
    detail = f"daemon {version} at {cfg.robot.host} ({ms}ms), state={status.get('state')}"
    if version != VERIFIED_DAEMON_VERSION:
        return Check(
            "daemon", Severity.WARN,
            detail + f" — verified baseline is {VERIFIED_DAEMON_VERSION}",
        )
    return Check("daemon", Severity.PASS, detail)


def check_robot_free(cfg: Config) -> Check:
    s = _session(cfg.timeouts.rest_s)
    try:
        lock = s.get(
            f"{cfg.robot.base_url}/api/daemon/robot-app-lock-status",
            timeout=cfg.timeouts.rest_s,
        ).json()
    except Exception as exc:
        return Check("robot_lock", Severity.WARN, f"could not read app lock: {exc}")
    if lock.get("state") == "free":
        return Check("robot_lock", Severity.PASS, "robot app lock is free")
    return Check(
        "robot_lock",
        Severity.FAIL,
        f"robot is held by {lock.get('holder_name') or 'another app'}",
        "Stop the running app: "
        f"curl -X POST {cfg.robot.base_url}/api/apps/stop-current-app",
    )


def check_motors(cfg: Config) -> Check:
    """Disabled motors accept every command and move for none of them.

    Testing caught the robot reporting a nod as played while nothing moved,
    with preflight reporting "Ready" throughout. The Bridge now wakes the
    robot at startup, so this is a warning rather than a blocker — but it must
    be visible either way.
    """
    s = _session(cfg.timeouts.rest_s)
    try:
        mode = s.get(
            f"{cfg.robot.base_url}/api/motors/status", timeout=cfg.timeouts.rest_s
        ).json().get("mode")
    except Exception as exc:
        return Check("motors", Severity.WARN, f"could not read the motor state: {exc}")
    if mode == "enabled":
        return Check("motors", Severity.PASS, "motors enabled — the robot can move")
    return Check(
        "motors",
        Severity.WARN,
        f"motors are {mode!r}: the robot will accept commands and move for none "
        f"of them. The Bridge wakes it at startup; this only blocks if that fails.",
        f"curl -X POST {cfg.robot.base_url}/api/motors/set_mode/enabled",
    )


#: Where the daemon's WebRTC signalling server listens. Not configurable in
#: the SDK either — see reachy_mini/media/webrtc_utils.py.
SIGNALLING_PORT = 8443


def _listening(host: str, port: int, timeout_s: float) -> bool:
    """Is anything accepting connections there? Never raises."""
    import socket

    try:
        with socket.create_connection((host, port), timeout=min(timeout_s, 3.0)):
            return True
    except Exception:
        return False


def check_media(cfg: Config) -> Check:
    s = _session(cfg.timeouts.rest_s)
    try:
        m = s.get(f"{cfg.robot.base_url}/api/media/status", timeout=cfg.timeouts.rest_s).json()
    except Exception as exc:
        return Check("media", Severity.WARN, f"could not read media status: {exc}")
    if m.get("no_media"):
        return Check("media", Severity.FAIL, "daemon reports no_media=True")
    if m.get("released"):
        return Check(
            "media", Severity.FAIL,
            "daemon has released the media devices, so WebRTC has no source",
            f"curl -X POST {cfg.robot.base_url}/api/media/acquire",
        )
    # The status above is the daemon's opinion of itself, and it was a green
    # light through the whole of a failure. After a power cycle the daemon
    # reported available, not released, no_media false — while the WebRTC
    # signalling server it hands every client to was simply not listening.
    # The SDK then failed at `get_producer_list` with a bare
    # ConnectionRefusedError, which reached the operator as "another client is
    # holding the robot": a remedy pointing at the wrong machine entirely.
    #
    # So this asks the port, rather than asking the daemon how it feels.
    if not _listening(cfg.robot.host, SIGNALLING_PORT, cfg.timeouts.rest_s):
        return Check(
            "media", Severity.FAIL,
            f"the WebRTC signalling server is not listening on "
            f"{cfg.robot.host}:{SIGNALLING_PORT}, so no client can reach the "
            f"camera, microphone or speaker — even though the daemon reports "
            f"its media as available",
            f"curl -X POST {cfg.robot.base_url}/api/media/release && "
            f"curl -X POST {cfg.robot.base_url}/api/media/acquire",
        )
    return Check("media", Severity.PASS, "daemon owns camera/mic/speaker")


def check_media_path(cfg: Config) -> Check:
    """Can the camera and microphone take a path other than the configured one?

    The control link goes where it is told; the media link is negotiated by
    WebRTC, which will happily take the robot's Wi-Fi if this machine can
    reach it. Measured on 2026-09-14: robot on a cable, media on Wi-Fi, the
    microphone losing up to 42% of its audio, and every other check here
    green. See core/media_path.py.
    """
    from .media_path import second_path

    s = _session(cfg.timeouts.rest_s)
    try:
        status = s.get(f"{cfg.robot.base_url}/api/daemon/status",
                       timeout=cfg.timeouts.rest_s).json()
    except Exception as exc:
        return Check("media path", Severity.WARN, f"could not read the daemon status: {exc}")
    other = second_path(cfg.robot.host, status.get("wlan_ip"), cfg.robot.port)
    if other is None:
        return Check("media path", Severity.PASS,
                     f"only {cfg.robot.host} is reachable, so media has one way to go")
    return Check(
        "media path", Severity.WARN,
        f"the robot also answers on {other}; its camera and microphone may be "
        f"streamed over that instead of {cfg.robot.host}, and a Wi-Fi hiccup "
        f"then drops audio while the control link looks perfect",
        f"ssh {cfg.robot.ssh_user}@{cfg.robot.host} 'sudo nmcli radio wifi off'",
    )


def check_microphone(cfg: Config) -> Check:
    """Observation, never a pass/fail gate.

    This used to read AEC_SPENERGY_VALUES and call it "beam energy", which was
    wrong in a way that mattered: measured against playback, that parameter is
    0.0 whenever the robot is not making a sound and spikes to millions while
    it speaks. SP is the *speaker* — it is the echo canceller's reference
    signal, not the microphone. It was reporting on the wrong direction of the
    audio path, and it read all-zero for the same reason a healthy quiet robot
    does, which is what made a genuine microphone fault so hard to see.

    /api/state/doa carries the daemon's own speech detector, which is the
    signal that actually says whether the array is hearing a voice. Silence is
    still normal, so this reports rather than judges. A real verdict needs the
    speaker/mic self-test loop (V0.2).
    """
    s = _session(cfg.timeouts.rest_s)
    try:
        body = s.get(
            f"{cfg.robot.base_url}/api/state/doa", timeout=cfg.timeouts.rest_s
        ).json()
    except Exception as exc:
        return Check("microphone", Severity.WARN, f"could not read the mic array: {exc}")

    if body.get("speech_detected"):
        angle = body.get("angle")
        detail = f"a voice is being heard now, at {angle:.2f} rad"
    else:
        detail = "no voice right now (expected in a quiet room)"
    return Check("microphone", Severity.PASS, f"mic array responding — {detail}")


def check_gstreamer(timeout_s: float = 20.0) -> Check:
    """First Gst.init() costs ~197s on a cold plugin registry.

    Run it in a subprocess so a cold registry shows up as a clear WARN with a
    warm-up command instead of the Bridge appearing to hang on startup.
    """
    from .gstreamer import ensure_rust_plugins, needed_here

    added = ensure_rust_plugins()
    code = (
        "import gi;gi.require_version('Gst','1.0');"
        "from gi.repository import Gst;Gst.init(None);"
        "print(len(Gst.Registry.get().get_plugin_list()),"
        "bool(Gst.ElementFactory.find('webrtcsrc')))"
    )
    t0 = time.perf_counter()
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return Check(
            "gstreamer",
            Severity.WARN,
            f"GStreamer plugin registry is cold (>{timeout_s:.0f}s). The first "
            f"Gst.init() rebuilds it and takes ~197s; media calls will appear hung.",
            f"{sys.executable} -c \"{code}\"   # run once to warm the registry",
        )
    except Exception as exc:  # pragma: no cover
        return Check("gstreamer", Severity.WARN, f"could not check: {exc}")
    if out.returncode != 0:
        return Check("gstreamer", Severity.WARN, f"Gst.init failed: {out.stderr[-200:]}")
    ms = round((time.perf_counter() - t0) * 1000)
    plugins, _, webrtcsrc = out.stdout.strip().partition(" ")
    if needed_here() and webrtcsrc != "True":
        return Check(
            "gstreamer",
            Severity.FAIL,
            "GStreamer has no webrtcsrc element, so no media pipeline can be "
            "built and every connection will fail in the media step. It comes "
            "from gst-plugins-rs, which Ubuntu 24.04 does not package; the "
            "robot carries a build for this architecture.",
            "scp -r pollen@<robot>:/opt/gst-plugins-rs/lib/$(uname -m)-linux-gnu"
            "/gstreamer-1.0 ~/gst-plugins-rs/",
        )
    where = f", webrtcsrc from {added}" if added is not None else ""
    return Check(
        "gstreamer", Severity.PASS,
        f"registry warm ({plugins} plugins, init {ms}ms{where})",
    )


def check_local_asr(cfg: Config) -> Check:
    """Local recognition is configured; are its models actually here?

    Worth a check of its own because the failure is silent in both
    directions. As the provider, a missing model means the Bridge cannot hear
    at all. As the fallback it is worse: everything works until the network
    goes, which is the one moment nobody is watching a status page — and that
    is not hypothetical, it is what `whisper` was doing on this machine for
    weeks, configured everywhere and installed nowhere.
    """
    provider = (cfg.audio.asr_provider or "").lower()
    fallback = (cfg.audio.asr_fallback or "").lower()
    names = ("sherpa", "sherpa-onnx", "sherpa_onnx", "local")
    primary = provider in names
    if not primary and fallback not in names:
        return Check("local_asr", Severity.PASS, "local recognition is not configured")

    from ..audio.asr.sherpa import DEFAULT_DIRECTORY, find_models

    try:
        import sherpa_onnx  # noqa: F401
    except Exception as exc:
        return Check("local_asr", Severity.FAIL if primary else Severity.WARN,
                     f"sherpa-onnx is not importable: {exc}",
                     'uv pip install -e "."')

    found_streaming, found_offline = find_models()
    streaming = Path(cfg.audio.sherpa_model).expanduser() \
        if cfg.audio.sherpa_model else found_streaming
    wanted = (cfg.audio.sherpa_refine_model or "").strip()
    refuses_refinement = wanted.lower() in ("off", "none", "关", "-")
    offline = None if refuses_refinement else (
        Path(wanted).expanduser() if wanted else found_offline
    )
    role = "语音识别" if primary else "降级识别"
    if streaming is None or not streaming.exists():
        return Check(
            "local_asr", Severity.FAIL if primary else Severity.WARN,
            f"{role}选的是本地，但找不到流式模型"
            f"（{cfg.audio.sherpa_model or DEFAULT_DIRECTORY} 下没有）",
            f"把 sherpa-onnx 的流式模型目录放到 {DEFAULT_DIRECTORY} 下，"
            f"或在配置页填 audio.sherpa_model",
        )
    if refuses_refinement:
        # Somebody turned the second pass off on purpose. Say what that costs
        # and leave it alone — a warning about a decision already made is
        # noise, and noise is how a real warning gets ignored.
        return Check("local_asr", Severity.PASS,
                     f"{role}本地可用：{streaming.name}，精修按配置关着"
                     f"（长句字错率会从 14% 回到 38%）")
    if offline is None or not offline.exists():
        return Check(
            "local_asr", Severity.WARN,
            f"{role}只有流式模型 {streaming.name}，没有精修模型。"
            f"长句字错率实测 38% 对两段式的 14%",
            f"把 SenseVoice 放到 {DEFAULT_DIRECTORY} 下"
            f"（配置里填 off 表示确实不要精修）",
        )
    return Check("local_asr", Severity.PASS,
                 f"{role}本地可用：{streaming.name} + {offline.name}")


def run_preflight(cfg: Config, *, include_robot: bool = True,
                  include_gstreamer: bool = True) -> list[Check]:
    checks = [check_python(), check_proxy(cfg), check_sdk(), check_control_app(),
              check_other_bridge(), check_local_asr(cfg)]
    if include_gstreamer:
        checks.append(check_gstreamer())
    if include_robot:
        checks += [
            check_daemon(cfg),
            check_robot_free(cfg),
            check_motors(cfg),
            check_media(cfg),
            check_media_path(cfg),
            check_microphone(cfg),
        ]
    return checks
