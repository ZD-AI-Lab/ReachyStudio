"""The local control page.

One process owns the robot and serves both interfaces: MCP for agents and this
page for a person. Running the web UI as a second process would put two
clients on the same robot, and robot contention has been the cause of four
separate failures in this project already.

The page starts small on purpose: is the robot alive, and what is configured.
The one piece of behaviour worth more than any validation is the test button —
the usual failure with a configuration screen is filling it in and not knowing
whether it works.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from ..core.config import SECRET_KEYS, ConfigError
from ..core.controller import ReachyController
from ..store.db import SettingsStore
from ..store.private import create_private
from ..store.settings import resolve
from .schema import layout

logger = logging.getLogger("reachy_claw.web")

STATIC = Path(__file__).parent / "static"

#: What the test button says. Long enough to judge the voice, short enough that
#: pressing the button repeatedly is not tiresome.
DEFAULT_TEST_PHRASE = "大家好，我是至顶AI实验室的小智同学"

#: Where the synthesis service answers when nothing is configured. Kept here
#: as well as in the provider because the voice page talks to it directly, to
#: register a recording rather than to say a sentence.
from ..audio.tts.cosyvoice import DEFAULT_URL as COSYVOICE_URL


def with_overrides(config: Any, updates: Any) -> tuple[Any, dict[str, str]]:
    """A copy of the config with the page's unsaved edits applied.

    Returns the config and whatever was refused, so a test can say which field
    is wrong rather than failing as a whole. A masked secret — the page sends
    back the bullets it was shown — means "leave that one alone".
    """
    import copy

    if not isinstance(updates, dict) or not updates:
        return config, {}
    trial = copy.deepcopy(config)
    rejected: dict[str, str] = {}
    for key, value in updates.items():
        if isinstance(value, str) and value.startswith("•"):
            continue
        try:
            trial.apply(key, value)
        except ConfigError as exc:
            rejected[key] = str(exc)
    return trial, rejected


def create_app(store: SettingsStore, controller: ReachyController,
               *, config_only: bool = False) -> Starlette:
    """The console.

    `config_only` means no robot was claimed and the controller is holding a
    fake one. The page has to say so. It did not, and the cost was an hour: a
    status page reading connected, can_move, daemon 1.8.4 — except the daemon
    field said `fake` and everything else was a fake robot's cheerful opinion
    of itself. Somebody who had just power-cycled a real robot reasonably read
    that as the robot being fine and the head being broken.
    """
    async def index(_request: Request) -> FileResponse:
        return FileResponse(STATIC / "index.html")

    async def get_status(_request: Request) -> JSONResponse:
        result = await controller.status()
        payload = result.to_dict()
        if config_only:
            # Not a decoration on top of the fake robot's answer: the fields a
            # person reads to decide whether the robot is well have to stop
            # claiming it is.
            data = payload.setdefault("data", {})
            data.update(
                config_only=True,
                connected=False,
                can_move=False,
                daemon_version=None,
                robot_name=None,
                control_mode=None,
                problems=["仅配置模式：这个进程没有连接机器人。"
                          "要控制机器人，去掉 --config-only 重启控制台。"],
            )
        return JSONResponse(payload)

    async def get_config(_request: Request) -> JSONResponse:
        resolved = resolve(store)
        return JSONResponse({
            "cards": layout(),
            "settings": {row["key"]: row for row in resolved.public()},
            "unknown": resolved.unknown,
            "database": store.path.name,
        })

    async def put_config(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "body must be JSON"}, 400)

        updates = body.get("settings")
        if not isinstance(updates, dict):
            return JSONResponse(
                {"ok": False, "error": "expected {\"settings\": {key: value}}"}, 400
            )

        # Validate everything before writing anything: a half-applied config is
        # worse than a rejected one.
        probe = resolve(store).config
        rejected: dict[str, str] = {}
        accepted: dict[str, Any] = {}
        for key, value in updates.items():
            if isinstance(value, str) and value.startswith("•"):
                continue            # untouched masked secret
            try:
                probe.apply(key, value)
            except ConfigError as exc:
                rejected[key] = str(exc)
                continue
            accepted[key] = value

        if rejected:
            return JSONResponse({"ok": False, "rejected": rejected}, 400)

        store.set_many(accepted, secrets=set(SECRET_KEYS))
        logger.info("saved %d setting(s)", len(accepted))
        return JSONResponse({
            "ok": True,
            "saved": sorted(accepted),
            # Read by a person, in the console: what they need to know is when
            # what they just saved starts happening, and the old note — "restart
            # the Bridge" — was both English and, for everything but the robot's
            # address, untrue.
            "note": "原文保存从下一次写入生效。其他设置下次开始对话时生效（识别、合成、模型、人设都是）；"
                    "机器人地址这类连接参数要重启控制台。",
        })

    async def test_tts(request: Request) -> JSONResponse:
        """Speak a phrase with the settings on the screen, saved or not.

        Filling in a configuration screen and not knowing whether it works is
        the failure this exists to prevent — and it used to read the database,
        so trying a voice meant saving it first. For the voices that are a
        provider and a key that is fine. For a voice that is several gigabytes
        of weights on a GPU it is not: an engine that will not start is then
        already the setting the next conversation uses, and the robot is mute
        until somebody notices.

        So the page sends what it has, this builds from that, and nothing is
        written. Saving stays a separate press, after the sound.
        """
        try:
            body = await request.json()
        except Exception:
            body = {}
        text = (body.get("text") or DEFAULT_TEST_PHRASE).strip()

        from ..mcp.server import build_tts

        resolved = resolve(store)
        config, rejected = with_overrides(resolved.config, body.get("settings"))
        if rejected:
            return JSONResponse({"ok": False, "error": {
                "message": "；".join(f"{k}: {v}" for k, v in rejected.items()),
                "remedy": "先把这几项改对，再试。",
            }}, 400)
        try:
            provider = build_tts(config)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, 400)

        original = controller.speech._tts
        controller.speech._tts = provider
        try:
            result = await controller.speak(text)
        finally:
            controller.speech._tts = original
            if provider is not original:
                try:
                    await provider.aclose()
                except Exception:
                    logger.warning("closing the test provider failed", exc_info=True)

        payload = result.to_dict()
        payload["provider"] = getattr(provider, "name", "?")
        return JSONResponse(payload)

    # -- quick demo -----------------------------------------------------
    # One demonstration at a time. Pressing 唱歌 while 说话 is still going put
    # two things on one speaker and left the outcome to whichever finished
    # last; the page has no way to know, and a person watching sees a robot
    # arguing with itself. A new press takes the stage from the old one, which
    # is what pressing a button in front of an audience means.
    demo_state: dict[str, Any] = {"busy": "", "generation": 0}

    class _Stage:
        """Held for the length of one demonstration."""

        def __init__(self, name: str) -> None:
            self.name = name

        async def __aenter__(self) -> _Stage:
            demo_state["generation"] += 1
            self.mine = demo_state["generation"]
            # Whatever is on stage steps off: speech has a single waiting slot
            # of its own, and the two things that outlive a call are music and
            # a choreography.
            await controller.music.stop()
            demo_state["busy"] = self.name
            return self

        async def __aexit__(self, *_exc: object) -> None:
            if demo_state["generation"] == self.mine:
                demo_state["busy"] = ""

    async def demo_busy(_request: Request) -> JSONResponse:
        """What the page greys its buttons on."""
        return JSONResponse({"busy": demo_state["busy"]})

    # Discrete, human-triggered actions: exactly what request/response suits.
    # Conversation deliberately does not live here — the page is stateless
    # while the link behind it is not, and a refresh that looks fine while the
    # connection is dead is a trap this project has already fallen into once.
    async def netcheck(_request: Request) -> JSONResponse:
        """Time the cloud paths and the first hop, from the page.

        On the page because at a stand, "open a terminal and type this" is a
        worse answer than a button. The robot's own link is not in here — it
        goes down a cable and already has a round-trip figure on this page;
        what this measures is everything that leaves the building.
        """
        from ..core import netcheck as probe

        report = await probe.run_async(resolve(store).config, rounds=2)
        return JSONResponse({"ok": True, "data": report})

    async def demo_motion(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        name = (body.get("name") or "").strip()
        async with _Stage("动作"):
            return JSONResponse((await controller.play_motion(name)).to_dict())

    async def demo_body_turn(_request: Request) -> JSONResponse:
        async with _Stage("转身"):
            return JSONResponse((await controller.body_turn()).to_dict())

    async def demo_speak(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        text = (body.get("text") or DEFAULT_TEST_PHRASE).strip()
        emotion = (body.get("emotion") or "").strip() or None
        await _ensure_selected_voice()
        # The configured voice, not the one this process happens to be holding.
        # Providers are rebuilt when a conversation starts, and this button is
        # not a conversation — so somebody who changed the voice and pressed
        # 说话 heard the previous one, with nothing saying why. The same bug
        # the conversation path had, in the one place people press first.
        apply_audio_providers(resolve(store).config)
        async with _Stage("说话"):
            return JSONResponse((await controller.speak(text, emotion)).to_dict())

    async def demo_photo(_request: Request) -> JSONResponse:
        """Returns the frame inline so the page can show it.

        Showing an audience what the robot sees lands better than telling them
        it can see.
        """
        import base64

        if not controller.camera.running:
            # The camera service is off whenever the controller did not start:
            # --config-only, or a failed connection. Without this the button
            # sits for the whole first-frame timeout before saying so.
            from ..core.errors import ErrorCode, Result
            from ..obs.trace import new_request_id

            return JSONResponse(Result.failure(
                new_request_id(), str(controller.state.current),
                ErrorCode.CAMERA_UNAVAILABLE,
                "The camera is not running, so there is no frame to show.",
                remedy="Check 状态 for the connection; if the console was "
                       "started with --config-only, restart it without that "
                       "flag.",
            ).to_dict())

        envelope, jpeg = await controller.capture_image()
        payload = envelope.to_dict()
        if jpeg is not None:
            payload["image"] = (
                "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            )
        return JSONResponse(payload)

    async def demo_follow(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        seconds = float(body.get("seconds") or 8.0)
        async with _Stage("循声看人"):
            return JSONResponse((await controller.follow_speaker(seconds)).to_dict())

    async def demo_look_and_say(_request: Request) -> JSONResponse:
        """Look, then say what it sees. The one that shows what this is for."""
        resolved = resolve(store)
        apply_audio_providers(resolved.config)
        try:
            provider = vision_provider(resolved.config)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": {
                "code": "MODEL_FAILED",
                "message": str(exc).strip() or type(exc).__name__,
                "remedy": "先在「视觉模型」卡里填好 Key 和模型 ID。",
            }})
        result = await controller.look_and_describe(
            provider, resolved.config.model.describe_prompt
        )

        payload = result.to_dict()
        payload["provider"] = getattr(provider, "name", "?")
        if not payload["ok"]:
            logger.warning("look and say failed")
        return JSONResponse(payload)

    async def robot_reconnect(_request: Request) -> JSONResponse:
        """Force an attempt now, and say what happened.

        Recovery is automatic, and its failures go to a log nobody is reading.
        A button that returns the actual error is worth having for the times
        the automatic path is quietly not working.
        """
        result = await controller.reconnect()
        payload = result.to_dict()
        if not payload["ok"]:
            logger.warning("reconnect failed")
        return JSONResponse(payload)

    async def robot_restore(_request: Request) -> JSONResponse:
        """Restart the camera, the speaker and the microphone, without
        touching the link. The lighter of the two levers."""
        problems = await controller.restore_services()
        return JSONResponse({
            "ok": not problems,
            "data": {"camera": controller.camera.running, "problems": problems},
            "error": None if not problems else {
                "code": "PARTIAL",
                "message": "；".join(problems)[:300],
                "remedy": "如果反复失败，用「重新连接」把链路也推倒重来。",
            },
        })

    async def robot_stop_all(_request: Request) -> JSONResponse:
        """Stop whatever is still running, whether or not the page knows of it.

        The lever for the case that started this: the robot moving with every
        other reading saying idle. It cancels the background tasks, stops the
        music and settles the pose, and it says what it found — because "it
        stopped 1 thing" and "there was nothing to stop" send the person
        pressing it in completely different directions.
        """
        result = await controller.stop_everything()
        demo_state["generation"] += 1
        demo_state["busy"] = ""
        return JSONResponse(result.to_dict())

    async def robot_volume(request: Request) -> JSONResponse:
        """Read the robot's volumes; a POST body sets either of them."""
        body: dict = {}
        if request.method == "POST":
            try:
                body = await request.json()
            except Exception:
                body = {}

        def _maybe(name: str) -> int | None:
            raw = body.get(name)
            try:
                return int(raw) if raw is not None and raw != "" else None
            except (TypeError, ValueError):
                return None

        result = await controller.volume(
            speaker=_maybe("speaker"), microphone=_maybe("microphone"))
        return JSONResponse(result.to_dict())

    async def robot_voice_speed(request: Request) -> JSONResponse:
        """Read the speaking rate; a POST sets it and saves it."""
        apply_audio_providers(resolve(store).config)
        value = None
        if request.method == "POST":
            try:
                body = await request.json()
            except Exception:
                body = {}
            raw = body.get("speed")
            try:
                value = float(raw) if raw is not None and raw != "" else None
            except (TypeError, ValueError):
                value = None

        result = await controller.voice_speed(value)
        # Saved as well as applied, so the next start speaks at the rate the
        # person settled on rather than reverting to the default.
        if value is not None and result.ok:
            try:
                store.set_many({"audio.doubao_speed": str(result.data["speed"])})
            except Exception as exc:
                logger.warning("could not save the speaking rate: %s", exc)
        return JSONResponse(result.to_dict())

    async def robot_power_off(_request: Request) -> JSONResponse:
        """Shut the robot down. The page asks before calling this."""
        result = await controller.power_off()
        return JSONResponse(result.to_dict())

    async def robot_find(_request: Request) -> JSONResponse:
        """Find the robot on whatever it is plugged into.

        There is no USB connection mode: over a cable the robot is still a
        network device on a different subnet, so plugging one in changes the
        address rather than the way of reaching it.
        """
        from ..core.discover import find_robots, local_networks

        current = resolve(store).config.robot.host
        robots = await find_robots(known=current)
        return JSONResponse({
            "ok": True,
            "data": {
                "searched": [f"{i} {n}" for i, n in local_networks()],
                "found": [r.to_dict() for r in robots],
                "current": current,
            },
        })

    async def robot_repair(_request: Request) -> JSONResponse:
        """Diagnose, fix what is safe to fix, then diagnose again.

        For the machines nobody is debugging: the person in front of one has
        a console and no log, so the console does what someone with a terminal
        would do and says plainly what is left.
        """
        from ..core.repair import repair

        report = await repair(controller, resolve(store).config)
        payload = report.to_dict()
        if not report.healthy:
            logger.warning(
                "repair left %d problem(s)",
                sum(1 for c in payload["checks"] if not c["ok"]),
            )
        return JSONResponse({"ok": True, "data": payload})

    # -- conversation ----------------------------------------------------
    # The conversation lives here, in the server process, next to the robot.
    # The page is a viewer and a pair of buttons, which is what makes it safe
    # to reload: a page holding the state of a live connection is the trap
    # this project has already described.
    from ..agent.session import TalkSession

    # Its own file, beside the settings database rather than inside it: the
    # settings file is overwritten when a machine is updated and travels on a
    # USB stick because it carries the keys. A log of what strangers said at a
    # stand belongs in neither of those. See store.runs.
    from ..store.runs import DEFAULT_RUNS_NAME, RunLog
    from . import local_services

    try:
        runs = RunLog(store.path.parent / DEFAULT_RUNS_NAME)
    except Exception as exc:
        logger.warning("no run log this session: %s", exc)
        runs = None
    talk = TalkSession(
        controller, runs,
        keep_text=lambda: resolve(store).config.agent.keep_transcripts,
    )

    local_service_lock = asyncio.Lock()

    async def local_service_status(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True,
                             "data": await local_services.status(resolve(store).config)})

    async def local_service_control(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        if talk.running or controller.speech.speaking:
            return JSONResponse({"ok": False, "error":
                                 "对话或播音正在进行，结束后再管理模型"}, 409)
        if local_service_lock.locked():
            return JSONResponse({"ok": False, "error": "上一个服务操作仍在进行"}, 409)
        async with local_service_lock:
            try:
                await local_services.control(resolve(store).config,
                                             body.get("service"), body.get("action"))
            except ValueError as exc:
                logger.warning("local service control failed: %s", exc)
                return JSONResponse({"ok": False, "error": str(exc)}, 400)
        return JSONResponse({"ok": True,
                             "data": await local_services.status(resolve(store).config)})

    async def talk_state(_request: Request) -> JSONResponse:
        payload = talk.state()
        payload["wake"] = wake.status()
        return JSONResponse(payload)

    async def open_conversation(continuous: bool = True) -> dict | None:
        """Start a conversation. Returns an error payload, or None on success.

        The one way a conversation begins, whether a person pressed the button
        or called the robot's name — two paths would drift apart.
        """
        from ..mcp.server import build_brain
        from ..tools.registry import brain_surface

        began = time.perf_counter()
        resolved = resolve(store)
        await _ensure_selected_voice()
        # The voice and the ear too, before a word is spoken or heard. These
        # used to be fixed at process start: somebody selected the local voice,
        # saved it, talked to the robot and heard the cloud one, with nothing
        # anywhere saying a restart was needed.
        apply_audio_providers(resolved.config)
        # Built per start, like the vision provider: the songs the robot can
        # sing change while the console is open.
        surface = brain_surface(
            controller, store=store,
            # Built per call, like the console's own button: a changed model
            # takes effect without a restart.
            vision=lambda: vision_provider(resolve(store).config),
        )
        try:
            brain = build_brain(resolved.config, surface.specs)
        except Exception as exc:
            return {
                "code": "MODEL_FAILED",
                "message": str(exc).strip() or type(exc).__name__,
                "remedy": "先在「对话」卡里选好决策方式并填 Key。",
            }
        from ..agent.barge_in import BargeInSettings, chars_per_second

        agent = resolved.config.agent
        await talk.start(
            brain,
            tools=surface,
            listen_seconds=agent.listen_seconds,
            cover_wait=agent.cover_wait,
            continuous=continuous,
            barge_in=BargeInSettings(bar_rms=agent.barge_in_bar) if agent.barge_in else None,
            chars_per_s=chars_per_second(resolved.config.audio.doubao_speed),
            streaming=agent.streaming,
        )
        # In a quiet room turns follow one another from here: the microphone
        # reopens as soon as the robot stops speaking. In a loud one they must
        # not — the room clears the voice threshold on its own, and a
        # conversation that opens its own microphone spends the day answering
        # the room. There, one press is one turn.
        if continuous:
            await talk.converse()
        logger.info("conversation setup in %.0f ms; first turn %s",
                    (time.perf_counter() - began) * 1000,
                    "scheduled" if continuous else "waiting for a button")
        return None

    async def talk_start(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        error = await open_conversation(body.get("continuous", True) is not False)
        if error:
            return JSONResponse({"ok": False, "error": error})
        return JSONResponse({"ok": True, "state": talk.state()})

    # Calling the robot's name. It owns only the waiting; what follows is the
    # conversation above, started the same way the button starts it.
    from ..wake.service import WakeService

    async def _woken() -> str | None:
        error = await open_conversation(True)
        return error["message"] if error else None

    wake = WakeService(
        controller, talk,
        settings=lambda: resolve(store).config.wake,
        open_conversation=_woken,
    )

    async def talk_skip(_request: Request) -> JSONResponse:
        """Drop this turn, keep the conversation."""
        return JSONResponse({"ok": True, "skipped": await talk.skip_turn()})

    async def talk_turn(_request: Request) -> JSONResponse:
        if not talk.running:
            return JSONResponse({"ok": False, "error": {
                "code": "NOT_STARTED", "message": "对话还没开始。",
                "remedy": "先点「开始对话」。",
            }})
        started = await talk.take_turn()
        return JSONResponse({"ok": True, "started": started})

    async def talk_stop(_request: Request) -> JSONResponse:
        await talk.stop()
        return JSONResponse({"ok": True})

    # -- music ----------------------------------------------------------
    def music_dir() -> Path:
        return Path(resolve(store).config.music.directory)

    # -- the voices the robot can be --------------------------------------
    #
    # A local voice is a recording plus what that recording says, not a
    # setting. Everything here exists to make both arrive together: cloning
    # lines the audio up against its transcript, and given the wrong words it
    # copies a timbre and mumbles the rhythm.

    def voice_dir() -> Path:
        # Beside the model and the reference recordings rather than beside the
        # database, because the synthesis service reads these files and sees
        # that directory. See deploy/cosyvoice_service.py.
        return Path(resolve(store).config.voice.directory).expanduser()

    async def voice_list(_request: Request) -> JSONResponse:
        from ..audio.tts.cosyvoice import DEFAULT_VOICE
        from ..core.config import LEGACY_VOICE
        from ..store.voices import FAST_REFERENCE_SECONDS, MAX_SECONDS, MIN_SECONDS, VoiceLibrary

        config = resolve(store).config
        known = [v.to_dict() for v in VoiceLibrary(store).all()]
        for voice in known:
            voice["current"] = voice["id"] == config.voice.profile
        return JSONResponse({
            "ok": True, "voices": known, "current": config.voice.profile,
            "default": {"id": DEFAULT_VOICE, "name": "CosyVoice 默认音色",
                        "current": config.voice.profile == DEFAULT_VOICE or (
                            config.voice.profile == LEGACY_VOICE
                            and config.audio.tts_provider.lower() in ("cosyvoice", "cosy"))},
            "seconds": {"min": MIN_SECONDS, "max": MAX_SECONDS},
            "fast_reference_seconds": FAST_REFERENCE_SECONDS,
            "songs_follow_the_voice": True,
        })

    async def voice_upload(request: Request) -> JSONResponse:
        """Take a recording and what it says, and keep both."""
        from ..audio.music import IngestError, ingest
        from ..store.voices import MAX_SECONDS, MIN_SECONDS, VoiceLibrary

        form = await request.form()
        upload = form.get("file")
        name = str(form.get("name") or "").strip()
        said = str(form.get("said") or "").strip()
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "没有收到录音文件"}, 400)
        if not said:
            return JSONResponse({"ok": False, "error":
                                 "要填这段录音说的是什么。克隆要拿文字和声音对齐，"
                                 "少了它音色像、节奏不像"}, 400)

        data = await upload.read()
        source = getattr(upload, "filename", "") or "upload"
        voice_id = uuid.uuid4().hex[:12]
        try:
            # The synthesiser's rate, not the speaker's: this file is analysed,
            # never played.
            result = await ingest(data, voice_dir() / f"{voice_id}.wav",
                                  max_seconds=MAX_SECONDS, rate=24000)
        except IngestError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, 400)
        if result.seconds < MIN_SECONDS:
            result.path.unlink(missing_ok=True)
            return JSONResponse({"ok": False, "error":
                                 f"录音只有 {result.seconds:.1f} 秒，太短了。"
                                 f"{MIN_SECONDS:.0f}–{MAX_SECONDS:.0f} 秒、"
                                 f"安静环境、一口气说完最好"}, 400)

        voice = VoiceLibrary(store).add(
            name=name or Path(source).stem, said=said,
            seconds=result.seconds, source=source)
        result.path.rename(voice_dir() / f"{voice.id}.wav")
        return JSONResponse({"ok": True, "voice": voice.to_dict()})

    async def _teach_the_service(voice) -> dict | None:
        """Hand a voice to the synthesiser. Returns an error payload, or None.

        Registering is what makes a sentence cost only its own text: the
        speaker features are derived once here rather than on every request,
        which is worth about 400ms a sentence.
        """
        import httpx

        config = resolve(store).config
        url = (config.audio.cosyvoice_url or COSYVOICE_URL).rstrip("/")
        # The path as the service sees it. The container has the same files
        # under a different root, and sending ours would have it look in a
        # directory that does not exist inside it.
        inside = f"{config.voice.service_directory.rstrip('/')}/{voice.id}.wav"
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
                payload = {"id": voice.id, "path": inside, "said": voice.said}
                if voice.reference_seconds:
                    payload["reference_seconds"] = voice.reference_seconds
                reply = await client.post(f"{url}/voice", json=payload)
            got = reply.json()
        except Exception as exc:
            return {"message": f"本地合成服务没有应答（{url}）：{exc}",
                    "remedy": "先把容器里的 cosyvoice_service 起起来，再点克隆。"}
        if not got.get("ok"):
            return {"message": str(got.get("error"))[:300],
                    "remedy": "检查参考录音和它的文本。"}
        if voice.reference_seconds and got.get("reference_seconds") != voice.reference_seconds:
            return {"message": "本地合成服务还不支持快速参考，未更改音色设置。",
                    "remedy": "更新并重启 CosyVoice 服务后再试。"}
        return None

    async def _ensure_selected_voice() -> None:
        """A restarted on-demand service forgets the voices held in memory."""
        from ..store.voices import VoiceLibrary

        config = resolve(store).config
        if not any(name.lower() in ("cosyvoice", "cosy") for name in (
            config.audio.tts_provider, config.audio.tts_fallback,
        )):
            return
        voice = VoiceLibrary(store).get(config.voice.profile)
        if voice is None:
            return
        import httpx

        url = (config.audio.cosyvoice_url or COSYVOICE_URL).rstrip("/")
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                response = await client.get(f"{url}/healthz")
                response.raise_for_status()
                health = response.json()
                if (voice.id in health.get("voices", [])
                        and health.get("reference_seconds", {}).get(voice.id, 0)
                        == voice.reference_seconds):
                    return
        except (httpx.HTTPError, ValueError):
            # The ordinary TTS fallback handles an unavailable local service.
            return
        failed = await _teach_the_service(voice)
        if failed:
            logger.warning("could not restore selected voice")

    async def voice_clone(request: Request) -> JSONResponse:
        """Teach the synthesiser this voice, and say one sentence in it."""
        from ..store.voices import VoiceLibrary

        voice_id = request.path_params["voice_id"]
        voice = VoiceLibrary(store).get(voice_id)
        if voice is None:
            return JSONResponse({"ok": False, "error": "没有这个音色"}, 404)

        failed = await _teach_the_service(voice)
        if failed:
            return JSONResponse({"ok": False, "error": failed}, 400)

        try:
            body = await request.json()
        except Exception:
            body = {}
        text = (body.get("text") or DEFAULT_TEST_PHRASE).strip()

        from ..audio.tts.cosyvoice import CosyVoiceTTS

        config = resolve(store).config
        provider = CosyVoiceTTS(config.audio.cosyvoice_url,
                                network=config.audio.network, voice=voice.id)
        original = controller.speech.use(provider)
        try:
            result = await controller.speak(text)
        finally:
            controller.speech.use(original)
            await provider.aclose()
        payload = result.to_dict()
        payload["voice"] = voice.to_dict()
        return JSONResponse(payload)

    async def voice_use(request: Request) -> JSONResponse:
        """Make this the robot's voice — and, with it, what it may sing."""
        from dataclasses import replace
        from ..store.music import SONG, MusicLibrary
        from ..store.voices import FAST_REFERENCE_SECONDS, VoiceLibrary
        from ..audio.tts.cosyvoice import DEFAULT_VOICE

        voice_id = request.path_params["voice_id"]
        if voice_id == DEFAULT_VOICE:
            store.set_many({"voice.profile": DEFAULT_VOICE}, secrets=set(SECRET_KEYS))
            if not talk.state().get("running"):
                apply_audio_providers(resolve(store).config)
            singable = MusicLibrary(store).choose(kind=SONG, voice=DEFAULT_VOICE)
            return JSONResponse({
                "ok": True,
                "voice": {"id": DEFAULT_VOICE, "name": "CosyVoice 默认音色"},
                "songs": len(singable),
                "note": "已切回 CosyVoice 默认音色。克隆音色仍保留在音色库中。"
                        + ("当前对话结束后生效。" if talk.state().get("running") else ""),
            })
        voice = VoiceLibrary(store).get(voice_id)
        if voice is None:
            return JSONResponse({"ok": False, "error": "没有这个音色"}, 404)

        try:
            body = await request.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            return JSONResponse({"ok": False, "error": "音色设置格式不正确"}, 400)
        reference_seconds = body.get("reference_seconds", voice.reference_seconds)
        if (type(reference_seconds) not in (int, float)
                or reference_seconds not in (0.0, FAST_REFERENCE_SECONDS)):
            return JSONResponse({"ok": False, "error": "请选择完整参考或快速参考"}, 400)
        changed_reference = reference_seconds != voice.reference_seconds
        if changed_reference and talk.state().get("running"):
            return JSONResponse({"ok": False, "error": "请等当前对话结束，再切换参考方式"}, 409)
        voice = replace(voice, reference_seconds=float(reference_seconds))
        failed = await _teach_the_service(voice)
        if failed:
            return JSONResponse({"ok": False, "error": failed}, 400)
        if changed_reference:
            VoiceLibrary(store).set_reference_seconds(voice.id, voice.reference_seconds)

        store.set_many({"voice.profile": voice.id}, secrets=set(SECRET_KEYS))
        if not talk.state().get("running"):
            apply_audio_providers(resolve(store).config)
        singable = MusicLibrary(store).choose(kind=SONG, voice=voice.id)
        return JSONResponse({
            "ok": True, "voice": voice.to_dict(),
            # Said plainly rather than discovered later: songs are tagged with
            # the voice that sang them, so switching voices silently takes the
            # old ones away.
            "songs": len(singable),
            "note": (f"换成「{voice.name}」了。这个音色现在能唱 {len(singable)} 首歌"
                     if singable else
                     f"换成「{voice.name}」了。**它还没有歌**——"
                     f"歌曲按音色绑定，旧的歌是别的声音唱的，不会再放")
                    + ("。已启用快速参考：保留完整录音提取的音色特征，"
                       f"合成时使用前 {FAST_REFERENCE_SECONDS:g} 秒声音作参考。"
                       "声音是否满意请试听，随时可恢复完整参考。"
                       if voice.reference_seconds else ""),
        })

    async def voice_delete(request: Request) -> JSONResponse:
        from ..store.voices import VoiceLibrary

        voice_id = request.path_params["voice_id"]
        if resolve(store).config.voice.profile == voice_id:
            return JSONResponse({"ok": False, "error":
                                 "这是机器人现在的声音，先换一个再删"}, 400)
        (voice_dir() / f"{voice_id}.wav").unlink(missing_ok=True)
        return JSONResponse({"ok": VoiceLibrary(store).remove(voice_id)})

    def singable_voices(current: str) -> list[dict[str, object]]:
        """Who a song can be filed under, for the upload page to offer.

        The cloned voices, plus whatever the robot is using right now — that
        one may not be in the table at all. The voice in a fresh database is
        a cloud profile nobody uploaded, and it is the one most uploads
        belong to, so leaving it out would leave the page unable to offer
        the common answer.
        """
        from ..store.voices import VoiceLibrary

        known = [{"id": v.id, "name": v.name, "current": v.id == current}
                 for v in VoiceLibrary(store).all()]
        if current and not any(v["id"] == current for v in known):
            from ..audio.tts.cosyvoice import DEFAULT_VOICE
            known.insert(0, {"id": current,
                             "name": ("CosyVoice 默认音色" if current == DEFAULT_VOICE
                                      else current), "current": True})
        return known

    async def music_list(_request: Request) -> JSONResponse:
        from ..store.music import MusicLibrary, emotions, kinds

        labels = {
            "happy": "开心", "confused": "困惑", "excited": "兴奋",
            "curious": "好奇", "sad": "难过", "surprised": "惊讶",
        }
        current = resolve(store).config.voice.profile
        return JSONResponse({
            "tracks": [t.to_dict() for t in MusicLibrary(store).all()],
            "voice": current,
            "voices": singable_voices(current),
            "emotions": [
                {"name": e, "label": labels.get(e, e)} for e in emotions()
            ],
            "kinds": [{"name": n, "label": label} for n, label in kinds()],
        })

    async def music_upload(request: Request) -> JSONResponse:
        """Decode and normalise here, once, so playing is only a file read."""
        from ..audio.music import IngestError, ingest
        from ..store.music import SONG, MusicLibrary, emotions, kinds

        form = await request.form()
        upload = form.get("file")
        emotion = str(form.get("emotion") or "").strip()
        title = str(form.get("title") or "").strip()
        kind = str(form.get("kind") or SONG).strip()
        # Absent means "the voice in use", which is what uploading a song the
        # robot just learned to sing means. An explicit empty string is the
        # other answer: an instrumental, singable in any voice.
        current = resolve(store).config.voice.profile
        voice = str(form["voice"]).strip() if "voice" in form else current
        if voice and not any(v["id"] == voice
                             for v in singable_voices(current)):
            # A song filed under a voice nobody has will simply never play,
            # and nothing in the library says why.
            return JSONResponse(
                {"ok": False, "error": f"没有「{voice}」这个音色"}, 400)
        if upload is None or not hasattr(upload, "read"):
            return JSONResponse({"ok": False, "error": "没有收到文件"}, 400)
        if emotion not in emotions():
            # Required rather than defaulted: an untagged library is how you
            # end up listening to everything again later to tag it.
            return JSONResponse(
                {"ok": False, "error": f"要选一个情绪：{', '.join(emotions())}"}, 400
            )
        if kind not in {name for name, _ in kinds()}:
            return JSONResponse({"ok": False, "error": "要选歌曲或背景音乐"}, 400)

        data = await upload.read()
        source = getattr(upload, "filename", "") or "upload"
        library = MusicLibrary(store)
        track_id = uuid.uuid4().hex[:12]
        config = resolve(store).config.music
        try:
            result = await ingest(
                data, Path(config.directory) / f"{track_id}.wav",
                max_seconds=config.max_seconds,
                loudness_lufs=config.loudness_lufs,
            )
        except IngestError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, 400)

        track = library.add(
            title=title or Path(source).stem, emotion=emotion, kind=kind,
            seconds=result.seconds, source=source, voice=voice,
        )
        # The id the file was written under has to be the id in the table.
        result.path.rename(Path(config.directory) / f"{track.id}.wav")
        return JSONResponse({"ok": True, "track": track.to_dict()})

    async def music_delete(request: Request) -> JSONResponse:
        from ..store.music import MusicLibrary

        track_id = request.path_params["track_id"]
        (music_dir() / f"{track_id}.wav").unlink(missing_ok=True)
        return JSONResponse({"ok": MusicLibrary(store).remove(track_id)})

    async def music_play(request: Request) -> JSONResponse:
        import random

        from ..store.music import SONG, MusicLibrary

        try:
            body = await request.json()
        except Exception:
            body = {}
        library = MusicLibrary(store)
        emotion = (body.get("emotion") or "").strip()
        kind = (body.get("kind") or "").strip()
        track_id = (body.get("id") or "").strip()
        # Absent means "do whatever this kind of track deserves". Auditioning
        # a file on the library page is not a performance, so that page says
        # so explicitly.
        announce = bool(body["sing"]) if "sing" in body else None

        if track_id:
            track = library.get(track_id)
        else:
            # Random, and random within a mood once one is asked for — which
            # is why every track carries one from the moment it arrives.
            pool = library.choose(emotion=emotion, kind=kind)
            track = random.choice(pool) if pool else None
        if track is None:
            return JSONResponse({"ok": False, "error": {
                "code": "NOT_FOUND",
                "message": "曲库里没有符合条件的曲子。",
                "remedy": "去「歌曲」页上传一首，并选好情绪和类别。",
            }})

        path = music_dir() / f"{track.id}.wav"
        introduce = track.kind == SONG if announce is None else announce
        # Resolved per press: these are settings somebody changes in order to
        # watch the difference, and reading them from the config the
        # controller was built with made three of them do nothing.
        configured = resolve(store).config
        if introduce:
            apply_audio_providers(configured)
        motion = configured.motion
        async with _Stage("唱歌" if introduce else "放音乐"):
            result = await (
                controller.sing(path, seconds=track.seconds, title=track.title,
                                style=motion.sing_style, speed=motion.sing_speed,
                                intensity=motion.sing_intensity,
                                choice=motion.sing_dance)
                if introduce else
                controller.play_track(
                    path, seconds=track.seconds, title=track.title, dance=True,
                    style=motion.sing_style, speed=motion.sing_speed,
                    intensity=motion.sing_intensity, choice=motion.sing_dance,
                )
            )
        payload = result.to_dict()
        payload["track"] = track.to_dict()
        return JSONResponse(payload)

    async def music_stop(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "stopped": await controller.music.stop()})

    async def demo_dance(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        async with _Stage("跳舞"):
            return JSONResponse(
                (await controller.dance(float(body.get("seconds") or 8.0))).to_dict()
            )

    async def demo_actions(_request: Request) -> JSONResponse:
        from ..motion.presets import AGENT_MOTIONS, PRESETS, Category

        def label(name: str) -> str:
            return {
                "nod": "点头", "shake_head": "摇头",
                "look_left": "看左", "look_right": "看右",
                "look_up": "抬头", "look_down": "低头",
                "look_center": "看中间", "antenna_wiggle": "天线摆动",
                "neutral": "回中立位",
                "happy": "开心", "confused": "困惑", "excited": "兴奋",
                "curious": "好奇", "sad": "难过", "surprised": "惊讶",
                "greet": "打招呼", "sleepy": "犯困",
            }.get(name, name)

        motions, emotions = [], []
        for name in AGENT_MOTIONS:
            entry = {"name": name, "label": label(name)}
            if PRESETS[name].category is Category.EXPRESSION:
                emotions.append(entry)
            else:
                motions.append(entry)
        from ..audio.emotion import emotions as voice_emotions

        return JSONResponse({
            "motions": motions,
            "emotions": emotions,
            "voice_emotions": [
                {"name": n, "label": lb} for n, lb in voice_emotions()
            ],
            "default_phrase": DEFAULT_TEST_PHRASE,
        })

    async def test_motion(_request: Request) -> JSONResponse:
        return JSONResponse((await controller.play_motion("nod")).to_dict())

    async def test_asr(request: Request) -> JSONResponse:
        """Record and transcribe with the settings on the screen, saved or not.

        The same reason as the voice above: a recogniser whose model is not on
        this machine should say so while you are still looking at the field,
        not after it has become what the next conversation listens with.
        """
        try:
            body = await request.json()
        except Exception:
            body = {}
        seconds = float(body.get("seconds") or 4.0)

        from ..mcp.server import build_asr

        resolved = resolve(store)
        config, rejected = with_overrides(resolved.config, body.get("settings"))
        if rejected:
            return JSONResponse({"ok": False, "error": {
                "message": "；".join(f"{k}: {v}" for k, v in rejected.items()),
                "remedy": "先把这几项改对，再试。",
            }}, 400)
        try:
            provider = build_asr(config)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, 400)

        original = controller.listening._asr
        controller.listening._asr = provider
        try:
            warmup = getattr(provider, "warmup", None)
            if warmup is not None:
                await warmup()
            result = await controller.listen(seconds)
        finally:
            controller.listening._asr = original

        payload = result.to_dict()
        payload["provider"] = getattr(provider, "name", "?")
        return JSONResponse(payload)

    # -- raw capture, for building a corpus ----------------------------
    # Two calls rather than one, because the machine that makes the sound is
    # not this one: a second computer a metre away plays a phrase and has to
    # know the microphone is already listening before it starts. Measured on
    # 2026-09-19, a single call plus a fixed 1.5s wait still cut the opening
    # 「北京」 off the first sentence.
    capture_state: dict[str, Any] = {"open": None, "name": ""}

    def corpus_dir() -> Path:
        # Under results/, which is already ignored by git: these recordings are
        # a room and the people in it, and they do not belong in the history.
        folder = Path("results") / "asr-corpus"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return folder

    async def record_start(request: Request) -> JSONResponse:
        """Start recording. Answers only once audio is being kept."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        name = str(body.get("name") or "").strip() or time.strftime("%H%M%S")
        if Path(name).name != name or name in (".", "..") or "\x00" in name:
            return JSONResponse({"ok": False, "error": {
                "code": "INVALID_NAME", "message": "请使用不含路径的录音名称"}}, 400)
        if capture_state["open"] is not None:
            return JSONResponse({"ok": False, "error": {
                "code": "BUSY", "message": f"已经在录 {capture_state['name']}",
                "remedy": "先 POST /api/record/stop",
            }}, 409)
        if not await controller.ensure_live():
            return JSONResponse({"ok": False, "error": {
                "code": "ROBOT_UNREACHABLE", "message": "机器人连不上"}}, 503)

        # The wake listener steps aside for as long as this stays open.
        holder = controller.microphone.foreground()
        await holder.__aenter__()
        try:
            capture = await controller.listening.source.start_capture()
        except Exception as exc:
            await holder.__aexit__(None, None, None)
            return JSONResponse({"ok": False, "error": {
                "code": "INTERNAL", "message": str(exc)}}, 500)
        capture_state.update(open=capture, name=name, holder=holder)
        logger.info("recording started")
        return JSONResponse({"ok": True, "recording": True, "name": name})

    async def record_stop(_request: Request) -> JSONResponse:
        """Stop, write a 16 kHz mono WAV, and report what was captured."""
        import wave

        import numpy as np

        capture = capture_state.get("open")
        if capture is None:
            return JSONResponse({"ok": False, "error": {
                "code": "NOT_RECORDING", "message": "现在没有在录"}}, 409)
        name = capture_state["name"]
        holder = capture_state.get("holder")
        try:
            recording = await capture.stop()
        finally:
            capture_state.update(open=None, name="", holder=None)
            if holder is not None:
                await holder.__aexit__(None, None, None)

        path = corpus_dir() / f"{name}.wav"
        audio = np.clip(recording.audio, -1.0, 1.0)
        try:
            output = create_private(path)
        except FileExistsError:
            return JSONResponse({"ok": False, "error": {
                "code": "EXISTS", "message": "录音名称已存在，请换一个名称"}}, 409)
        with output, wave.open(output, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(recording.sample_rate)
            f.writeframes((audio * 32767).astype("<i2").tobytes())
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        logger.info("saved recording (%.2fs, peak %.4f)", recording.captured_s, peak)
        return JSONResponse({"ok": True, "path": str(path),
                             "seconds": recording.captured_s,
                             "rms": recording.rms, "peak": round(peak, 4),
                             "chunks": recording.chunks})

    # One vision client, kept open. Building it per press looked harmless and
    # cost about 1.5s of TLS handshake every time: measured, the same model
    # answered with a first token at 955ms on a warm connection and 2.6s on a
    # cold one. It is rebuilt only when the settings that define it change.
    vision_cache: dict[str, Any] = {"key": None, "provider": None}

    def vision_provider(config: Any) -> Any:
        from ..mcp.server import build_vision

        m = config.model
        key = "|".join(str(x) for x in (
            m.provider, m.api_key, m.vision_model, m.base_url,
            m.thinking, m.max_tokens, m.timeout_s, m.network,
            m.ollama_model, m.ollama_base_url,
        ))
        if vision_cache["key"] != key:
            old = vision_cache["provider"]
            if old is not None:
                asyncio.ensure_future(old.aclose())
            vision_cache["provider"] = build_vision(config)
            vision_cache["key"] = key
        return vision_cache["provider"]

    # The voice key covers the whole audio section: a new TTS setting must
    # never silently keep the old provider. The recogniser key is narrower,
    # because loading two local models again during a voice change delays the
    # first recording after a wake.
    def _audio_key(config: Any) -> str:
        from dataclasses import fields

        return "|".join(f"{f.name}={getattr(config.audio, f.name)!r}"
                        for f in fields(config.audio))

    def _voice_key(config: Any) -> str:
        return f"{_audio_key(config)}|voice.profile={config.voice.profile!r}"

    def _ear_key(config: Any) -> str:
        # Voice speed and voice profile do not change the recogniser. The
        # whole audio section used to rebuild and rewarm both local ASR models
        # whenever someone adjusted CosyVoice, right before the first listen.
        # Keep this list aligned with the inputs to mcp.server._one_asr.
        audio = config.audio
        names = (
            "asr_provider", "asr_fallback", "asr_model", "asr_language",
            "sherpa_model", "sherpa_refine_model", "sherpa_refine_ms",
            "sherpa_punct_model", "doubao_asr_endpoint",
            "doubao_asr_resource_id", "doubao_asr_api_key",
            "doubao_asr_app_id", "doubao_asr_access_token", "network",
        )
        return "|".join(f"{name}={getattr(audio, name)!r}" for name in names)

    # Seeded with what startup already built from this same database, so the
    # first conversation does not throw away a warm recogniser to build the
    # identical one.
    _started_with = _ear_key(resolve(store).config)
    voice_cache: dict[str, Any] = {
        "key": _voice_key(resolve(store).config),
        "provider": getattr(controller.speech, "_tts", None)}
    ear_cache: dict[str, Any] = {
        "key": _started_with, "provider": getattr(controller.listening, "_asr", None)}

    def apply_audio_providers(config: Any) -> None:
        """Put the configured voice and recogniser on the running robot."""
        from ..mcp.server import build_asr, build_tts

        key = _ear_key(config)
        voice_key = _voice_key(config)
        if voice_cache["key"] != voice_key:
            try:
                voice_cache["provider"] = build_tts(config)
            except Exception as exc:
                logger.warning("keeping the current voice: %s", exc)
            else:
                controller.use_voice(voice_cache["provider"])
                voice_cache["key"] = voice_key
        if ear_cache["key"] != key:
            try:
                ear_cache["provider"] = build_asr(config)
            except Exception as exc:
                logger.warning("keeping the current recogniser: %s", exc)
            else:
                controller.use_ear(ear_cache["provider"])
                ear_cache["key"] = key

    async def close_vision() -> None:
        provider = vision_cache["provider"]
        if provider is not None:
            await provider.aclose()

    def _readable_errors(handler):
        """Turn an unhandled exception into something the page can show.

        Starlette answers a crash with the plain text "Internal Server Error",
        which the console renders as "请求失败" and nothing else — no name, no
        line, nothing to act on. A test button exists to tell somebody what is
        wrong; it must not become the least informative thing on the page.
        """
        async def wrapped(request: Request) -> JSONResponse:
            try:
                return await handler(request)
            except Exception as exc:
                logger.exception("%s failed", getattr(handler, "__name__", "test"))
                return JSONResponse({
                    "ok": False,
                    "error": {
                        "message": f"{type(exc).__name__}: {str(exc)[:200]}",
                        "remedy": "这是 Bridge 自己的错误，不是配置问题。看终端里的完整堆栈。",
                    },
                }, 500)

        wrapped.__name__ = getattr(handler, "__name__", "wrapped")
        return wrapped

    async def test_brain(request: Request) -> JSONResponse:
        """Ask one named endpoint a question and report what came back.

        Named rather than "whichever is selected", because the point of the
        button is to check the one you have just filled in — a backup you
        cannot test until the primary fails is a backup you find out about at
        the stand.

        Reachability is the easy half. The half that actually goes wrong is
        the format: the contract that makes the robot speak a sentence rather
        than read JSON aloud was written against one model, and a different
        one may simply not follow it. So the reply is parsed the way a real
        turn parses it, and what the robot would have said is reported.
        """
        which = request.query_params.get("which", "")
        from ..mcp.server import _one_brain

        resolved = resolve(store)
        try:
            brain = _one_brain(resolved.config, which)
        except Exception as exc:
            return JSONResponse({
                "ok": False,
                "error": str(exc).strip() or type(exc).__name__,
                "remedy": "先把这张卡里的字段填完。",
            }, 400)

        started = time.perf_counter()
        try:
            reply = await brain.respond("你好，你是谁？简单说一句。", [])
        except BaseException as exc:
            return JSONResponse({
                "ok": False,
                "provider": getattr(brain, "name", which),
                "error": str(exc).strip()[:300] or type(exc).__name__,
                "remedy": "检查 Key、模型 ID 和接入点；境内的接入点「网络」要选直连。",
            })
        finally:
            try:
                await brain.aclose()
            except Exception:
                pass

        ms = round((time.perf_counter() - started) * 1000)
        said = (reply.text or "").strip()
        # An empty sentence means the model answered and the parser found
        # nothing it could use — the format failure, which reads as a robot
        # that goes silent rather than one that is broken.
        return JSONResponse({
            "ok": bool(said),
            "provider": getattr(brain, "name", which),
            # Under "data" like every other test on this page, so one renderer
            # serves all of them.
            "data": {
                "text": said,
                "emotion": reply.emotion,
                "actions": reply.actions,
                "model_ms": ms,
            },
            "error": None if said else {
                "message": "模型答了，但没按约定的格式回答，解析不出可说的话。",
                "remedy": "这个模型不遵守输出格式。换一个，或者只拿它当备选——"
                          "备选只在主力连不上时才会用到。",
            },
        })

    async def test_vision(_request: Request) -> JSONResponse:
        """Take a frame and describe it with the stored settings.

        Reports the model's own latency separately from everything else: the
        question this button has to answer is whether the model fits inside
        the gap before the robot speaks, and a single total hides that.
        """
        resolved = resolve(store)
        try:
            provider = vision_provider(resolved.config)
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, 400)

        envelope, jpeg = await controller.capture_image()
        if jpeg is None:
            payload = envelope.to_dict()
            payload["provider"] = getattr(provider, "name", "?")
            return JSONResponse(payload)

        try:
            described = await provider.describe(
                jpeg, resolved.config.model.describe_prompt
            )
        except Exception as exc:
            # Logged as well as returned: a failure the page shows and the log
            # does not record leaves nothing to look at afterwards.
            message = str(exc).strip() or type(exc).__name__
            logger.warning("vision test failed: %s", type(exc).__name__)
            return JSONResponse({
                "ok": False,
                "provider": getattr(provider, "name", "?"),
                "error": {
                    "code": "MODEL_FAILED",
                    "message": message,
                    "remedy": "检查「视觉模型」卡里的 Key、模型 ID 与「网络」；"
                              "若是超时，先把深度思考关掉。",
                },
            })

        payload = envelope.to_dict()
        payload["provider"] = getattr(provider, "name", "?")
        payload["data"] = dict(payload.get("data") or {}, **{
            "text": described.text,
            "model": described.model,
            "model_ms": round(described.latency_ms),
            "first_token_ms": (
                round(described.first_token_ms)
                if described.first_token_ms is not None else None
            ),
            "thought": described.thought,
            "input_tokens": described.input_tokens,
            "output_tokens": described.output_tokens,
        })
        return JSONResponse(payload)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def lifespan(_app):
        # Not in config-only mode: that process holds no robot, and a service
        # waiting for a microphone that does not exist would report an error
        # the page cannot explain.
        if not config_only:
            wake.start()
        yield
        await wake.stop()
        await talk.stop()
        await close_vision()

    return Starlette(lifespan=lifespan, routes=[
        Route("/", index),
        Route("/api/status", get_status),
        Route("/api/local-services", local_service_status),
        Route("/api/local-services/control", local_service_control,
              methods=["POST"]),
        Route("/api/config", get_config),
        Route("/api/config", put_config, methods=["PUT"]),
        Route("/api/test/tts", test_tts, methods=["POST"]),
        Route("/api/test/motion", test_motion, methods=["POST"]),
        Route("/api/test/asr", test_asr, methods=["POST"]),
        Route("/api/record/start", record_start, methods=["POST"]),
        Route("/api/record/stop", record_stop, methods=["POST"]),
        Route("/api/test/vision", test_vision, methods=["POST"]),
        Route("/api/test/brain", _readable_errors(test_brain), methods=["POST"]),
        Route("/api/netcheck", netcheck, methods=["POST"]),
        Route("/api/demo/busy", demo_busy),
        Route("/api/demo/actions", demo_actions),
        Route("/api/demo/motion", demo_motion, methods=["POST"]),
        Route("/api/demo/speak", demo_speak, methods=["POST"]),
        Route("/api/demo/photo", demo_photo, methods=["POST"]),
        Route("/api/demo/follow", demo_follow, methods=["POST"]),
        Route("/api/demo/look-and-say", demo_look_and_say, methods=["POST"]),
        Route("/api/demo/dance", demo_dance, methods=["POST"]),
        Route("/api/demo/body-turn", demo_body_turn, methods=["POST"]),
        Route("/api/robot/volume", robot_volume, methods=["GET", "POST"]),
        Route("/api/robot/voice-speed", robot_voice_speed,
              methods=["GET", "POST"]),
        Route("/api/robot/stop-all", robot_stop_all, methods=["POST"]),
        Route("/api/robot/power-off", robot_power_off, methods=["POST"]),
        Route("/api/robot/find", robot_find, methods=["POST"]),
        Route("/api/robot/repair", robot_repair, methods=["POST"]),
        Route("/api/robot/reconnect", robot_reconnect, methods=["POST"]),
        Route("/api/robot/restore", robot_restore, methods=["POST"]),
        Route("/api/talk", talk_state),
        Route("/api/talk/start", talk_start, methods=["POST"]),
        Route("/api/talk/turn", talk_turn, methods=["POST"]),
        Route("/api/talk/skip", talk_skip, methods=["POST"]),
        Route("/api/talk/stop", talk_stop, methods=["POST"]),
        Route("/api/music", music_list),
        Route("/api/music", music_upload, methods=["POST"]),
        # Before the {track_id} route: "play" is a verb here, not an id.
        Route("/api/music/play", music_play, methods=["POST"]),
        Route("/api/music/stop", music_stop, methods=["POST"]),
        Route("/api/music/{track_id}", music_delete, methods=["DELETE"]),
        Route("/api/voices", voice_list),
        Route("/api/voices", voice_upload, methods=["POST"]),
        # Before the {voice_id} routes, as "play" is before a track id.
        Route("/api/voices/{voice_id}/clone", _readable_errors(voice_clone),
              methods=["POST"]),
        Route("/api/voices/{voice_id}/use", _readable_errors(voice_use),
              methods=["POST"]),
        Route("/api/voices/{voice_id}", voice_delete, methods=["DELETE"]),
    ])
