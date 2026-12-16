"""Read-only checks for the three distributed profiles. No inference or cloud requests."""
from __future__ import annotations

import argparse
import importlib.metadata
import ipaddress
import json
import os
import platform
import shutil
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "examples/reachy-claw.example.db"


class Report:
    def __init__(self):
        self.failures = 0

    def check(self, name, ok, remedy, *, optional=False):
        if not ok and not optional:
            self.failures += 1
        status = "PASS" if ok else ("WARN" if optional else "FAIL")
        print(f"[{status}] {name}" + ("" if ok else f" — {remedy}"))


def read_config(db, profile):
    from reachy_claw.core.config import Config
    from reachy_claw.store.settings import ENV_OVERRIDES

    cfg = Config()
    with closing(sqlite3.connect((db or SEED).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for key, value in conn.execute("SELECT key, value FROM settings"):
            cfg.apply(key, json.loads(value))
        media = {table: [row[0] for row in conn.execute(f"SELECT id FROM {table}")]
                 for table in ("music", "voices")}
    if not db and profile != "demo":
        for key, value in json.loads((ROOT / f"examples/{profile}.json").read_text()).items():
            cfg.apply(key, value)
    for env, key in ENV_OVERRIDES.items():
        if os.getenv(env):
            cfg.apply(key, os.environ[env])
    return cfg, media


def cloud(report, cfg):
    a, b, m = cfg.audio, cfg.agent, cfg.model
    report.check("豆包 ASR", a.asr_provider == "doubao" and
                 (a.doubao_asr_api_key.strip() or
                  (a.doubao_asr_app_id.strip() and a.doubao_asr_access_token.strip())),
                 "选择豆包并填写识别 Key 或 App ID 与 Access Token")
    report.check("豆包 TTS", a.tts_provider in ("doubao", "doubao_ws") and
                 a.doubao_voice.strip() and (a.doubao_api_key.strip() or
                 (a.doubao_app_id.strip() and a.doubao_access_token.strip())),
                 "选择豆包，填写音色及合成 Key 或 App ID 与 Access Token")
    report.check("方舟对话", b.brain in ("direct", "ark", "doubao") and b.model.strip()
                 and (b.api_key.strip() or m.api_key.strip()), "填写对话模型 ID 和方舟 Key")
    report.check("方舟视觉", m.provider in ("doubao", "ark") and m.vision_model.strip()
                 and m.api_key.strip(), "填写视觉模型 ID 和方舟 Key")
    print("仅核对配置存在性。权限、配额、音色及实际调用请在控制台验证。")


def local_origin(url, path):
    try:
        u = urlsplit(url)
        if (u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost", "::1")
                or u.username is not None or u.password is not None or u.query or u.fragment
                or u.path.rstrip("/") != path or not u.port):
            return None
        return "http://"+u.netloc
    except ValueError:
        return None


def fetch(url, body=None):
    import httpx
    try:
        with httpx.Client(timeout=4, trust_env=False, follow_redirects=False) as client:
            response = client.get(url) if body is None else client.post(url, json=body)
            result = response.raise_for_status().json()
            return result if isinstance(result, dict) else {}
    except (ValueError, httpx.HTTPError):
        return {}


def model_files(directory, stems):
    return bool(directory and directory.is_dir() and (directory / "tokens.txt").is_file()
                and all(any(f.is_file() and f.stat().st_size for f in directory.glob(s+"*.onnx"))
                        for s in stems))


def local(report, cfg):
    from reachy_claw.audio.asr.sherpa import find_models
    from reachy_claw.audio.tts.cosyvoice import DEFAULT_URL

    a, b, m = cfg.audio, cfg.agent, cfg.model
    report.check("全本地提供者", (a.asr_provider, a.tts_provider, b.brain, m.provider)
                 == ("sherpa", "cosyvoice", "ollama", "ollama") and
                 not any((a.asr_fallback, a.tts_fallback, b.fallback)),
                 "使用 local 模板，确认识别、合成、对话和视觉都在本地，关闭备选")
    streaming, offline = find_models()
    if a.sherpa_model:
        streaming = Path(a.sherpa_model).expanduser()
    report.check("流式 ASR", model_files(streaming, ["encoder", "decoder"]),
                 "准备 Paraformer 的 encoder、decoder 和 tokens.txt，见 docs/DEPLOYMENT.md")
    refine = a.sherpa_refine_model.strip()
    if refine.lower() not in ("off", "none", "-", "关"):
        report.check("二次识别", model_files(Path(refine).expanduser() if refine else offline, ["model"]),
                     "准备 SenseVoice 的 model 和 tokens.txt，或明确配置 off", optional=not refine)
    if a.sherpa_punct_model.lower() not in ("", "off", "none", "-", "关"):
        p = Path(a.sherpa_punct_model).expanduser()
        report.check("标点模型", (p / "model.onnx" if p.is_dir() else p).is_file(),
                     "配置有效的标点模型路径，或填 off")
    for role, component in (("对话", b), ("视觉", m)):
        origin = local_origin(component.ollama_base_url, "/v1")
        name = component.ollama_model.strip()
        info = fetch(origin+"/api/show", {"model": name}) if origin and name else {}
        ok = (info.get("details") and not info.get("remote_host") and not info.get("remote_model")
              and ("vision" if role == "视觉" else "completion") in (info.get("capabilities") or []))
        report.check("Ollama "+role, ok, "检查本机 HTTP 地址、端口和 /v1 路径，确认 ollama list 中有支持该能力的本地模型")
    origin = local_origin(a.cosyvoice_url or DEFAULT_URL, "")
    health = fetch(origin+"/healthz") if origin else {}
    report.check("CosyVoice", health.get("ok") is True,
                 "启动合成服务并核对本机 HTTP 地址与端口，默认 8020")
    report.check("CosyVoice CUDA", health.get("cuda") is True,
                 "检查 GPU 驱动及容器的 --gpus all。CPU 合成可能较慢", optional=True)
    for tool in ("docker", "nvidia-smi"):
        report.check(tool, shutil.which(tool), "本机按 GPU 容器方案部署时需要此工具", optional=True)


def robot_ready(cfg):
    host = cfg.robot.host
    if host != "reachy-mini.local":
        try:
            ip = ipaddress.IPv4Address(host)
        except ValueError:
            return False
        if not any(ip in ipaddress.ip_network(net) for net in
                   ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")):
            return False
    status = fetch(cfg.robot.base_url + "/api/daemon/status")
    return (status.get("state") == "running" and not status.get("simulation_enabled")
            and not status.get("mockup_sim_enabled") and not status.get("no_media"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("demo", "cloud", "local"), default="demo")
    parser.add_argument("--db", type=Path, help="只读检查已初始化的数据库，省略时检查公开模板")
    parser.add_argument("--robot", action="store_true", help="额外查询已配置的局域网机器人状态")
    args = parser.parse_args()
    if args.robot and (not args.db or args.profile == "demo"):
        parser.error("--robot 需要 --db 和 cloud 或 local")
    r = Report()
    print(f"检查 {args.profile} {'工作库' if args.db else '公开模板'} · {platform.system()} {platform.machine()}")
    r.check("Python 3.12", sys.version_info[:2] == (3, 12), "uv venv --python 3.12")
    try:
        sdk = importlib.metadata.version("reachy-mini")
        importlib.metadata.version("reachystudio")
        from reachy_claw.core import preflight
        from reachy_claw.web import app  # noqa: F401
        import python_multipart  # noqa: F401
        import sherpa_onnx  # noqa: F401
    except Exception:
        r.check("应用及依赖", False, '在项目目录运行 uv pip install -e . 并使用 .venv/bin/python')
        return 1
    r.check("Reachy SDK 1.10.0", sdk == "1.10.0", "按项目依赖重新安装")
    try:
        cfg, media = read_config(args.db, args.profile)
    except Exception:
        r.check("配置数据库", False, "检查 --db 路径及数据库格式，首次使用请先运行 scripts/init_config.py")
        return 1
    if args.profile == "demo":
        r.check("演示模式", all(v == "fake" for v in (cfg.audio.asr_provider, cfg.audio.tts_provider,
                cfg.agent.brain, cfg.model.provider)), "真实服务请选择匹配的 --profile cloud 或 local")
    for table, directory in (("music", cfg.music.directory), ("voices", cfg.voice.directory)):
        folder = Path(directory).expanduser()
        if not args.db:
            folder = ROOT / folder
        r.check(table + " 素材索引", folder.is_dir() and all(
            (folder / (key+".wav")).is_file() for key in media[table]), "检查素材目录及 WAV 文件")
    r.check("FFmpeg", shutil.which("ffmpeg"), "安装 ffmpeg 以便上传、转码", optional=True)
    if args.profile != "demo":
        if sys.platform.startswith("linux"):
            r.check("GStreamer 与 webrtcsrc", preflight.check_gstreamer().severity == preflight.Severity.PASS,
                    "按 docs/DEPLOYMENT.md 安装媒体依赖，首次插件扫描超时可重试")
        r.check("机器人控制权独占", preflight.check_other_bridge().ok and preflight.check_control_app().ok,
                "真机启动前确认其他控制程序已退出，勿强行中断他人任务")
        if args.profile == "cloud":
            cloud(r, cfg)
        else:
            local(r, cfg)
        if args.robot:
            r.check("机器人 daemon", robot_ready(cfg),
                    "确认局域网 IPv4 或 reachy-mini.local、端口、供电和媒体状态")
        else:
            print("未连接机器人。加 --db 和 --robot 可查询 daemon 状态。")
    print(f"阻断项 {r.failures}。检测不执行推理、收音、拍照、播放或动作。")
    return int(bool(r.failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        print("[FAIL] 检测无法完成，请检查配置格式、文件权限及服务响应。未输出配置内容。")
        sys.exit(1)
