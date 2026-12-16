"""The MCP server.

Startup runs preflight before touching the robot.  That ordering matters: a
proxy misconfiguration or the Control app holding the robot would otherwise
surface to the agent as mysterious tool failures, and debugging would start in
the wrong layer.  Failing here, loudly, with the fixing command, is the point.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from ..backend.fake import FakeBackend
from ..backend.reachy import ReachyBackend
from ..core.config import Config
from ..core.controller import ReachyController
from ..core.preflight import Severity, run_preflight
from . import resources, tools

logger = logging.getLogger("reachy_claw.mcp")

INSTRUCTIONS = """\
You control a physical Reachy Mini robot that is in the room with the user.

Movement is a form of expression, not decoration. Nod to agree or acknowledge,
shake the head to disagree, look in a direction the user refers to. At most two
deliberate movements per reply — a robot that fidgets constantly reads as
broken, not alive.

Every tool returns {ok, request_id, state, data|error}. An outcome of "merged"
or "superseded" still means success: the robot did what you meant. On failure,
read error.remedy before retrying, and call reachy_status if you are unsure
whether the robot is reachable.

You never specify angles or joints. Ask for the movement you intend."""


def build_controller(config: Config, *, fake: bool = False) -> ReachyController:
    backend: Any
    if fake:
        backend = FakeBackend(speed=1.0)
    else:
        backend = ReachyBackend(
            config.robot.host,
            config.robot.port,
            connect_timeout_s=config.robot.connect_timeout_s,
        )
    return ReachyController(
        config, backend, tts=build_tts(config), asr=build_asr(config)
    )


def build_tts(config: Config) -> Any:
    """Pick the TTS provider named in config, wrapped in its fallback."""
    primary = _one_tts(config, config.audio.tts_provider)
    backup_name = (config.audio.tts_fallback or "").strip()
    if not backup_name or backup_name.lower() == config.audio.tts_provider.lower():
        return primary
    try:
        backup = _one_tts(config, backup_name)
    except Exception as exc:
        logger.warning("voice fallback %r unavailable: %s", backup_name, exc)
        return primary

    from ..audio.tts.fallback import FallbackTTS

    return FallbackTTS(primary, backup)


def _one_tts(config: Config, name: str) -> Any:
    """Build one provider by name.

    An unknown name warns rather than failing silently: a robot that emits a
    tone when you configured a voice is a confusing thing to debug.
    """
    name = (name or "").lower()
    if name in ("system", "say", "macos"):
        from ..audio.tts.system import SystemTTS, available

        if not available():
            raise RuntimeError("`say` is not on this machine")
        return SystemTTS()
    if name in ("piper", "local"):
        from ..audio.tts.piper import PiperTTS

        return PiperTTS(config.audio.piper_model)
    if name in ("cosyvoice", "cosy"):
        from ..audio.tts.cosyvoice import DEFAULT_VOICE, CosyVoiceTTS
        from ..core.config import LEGACY_VOICE

        # The voice profile is the same one the song library filters on: what
        # the robot sounds like and what it may sing are one decision.
        #
        # The rate is read here for the same reason the cloud voice reads it:
        # without it the console's control worked once and then undid itself.
        # It sets the rate on the provider that is running — which is right,
        # rate is judged by ear — but the provider is rebuilt at the start of
        # every conversation, and this one was rebuilt at 1.0 every time.
        # Reported as "语速对豆包有效，对 cosyvoice 没有效果". The setting is
        # still named doubao_speed; it is the robot's speaking rate, and
        # renaming it would orphan the value in everybody's database.
        return CosyVoiceTTS(config.audio.cosyvoice_url,
                            network=config.audio.network,
                            voice=(DEFAULT_VOICE if config.voice.profile == LEGACY_VOICE
                                   else config.voice.profile),
                            speed=config.audio.doubao_speed)
    if name in ("doubao_ws", "doubao-ws", "bidirection"):
        from ..audio.tts.doubao_ws import DoubaoStreamTTS

        return DoubaoStreamTTS(
            config.audio.doubao_api_key,
            app_id=config.audio.doubao_app_id,
            access_token=config.audio.doubao_access_token,
            voice=config.audio.doubao_voice,
            speed=config.audio.doubao_speed,
            resource_id=config.audio.doubao_tts_resource_id,
            network=config.audio.network,
        )
    if name in ("doubao", "volcano", "seed-tts"):
        from ..audio.tts.doubao import DoubaoTTS

        return DoubaoTTS(
            config.audio.doubao_api_key,
            app_id=config.audio.doubao_app_id,
            access_token=config.audio.doubao_access_token,
            voice=config.audio.doubao_voice,
            speed=config.audio.doubao_speed,
            network=config.audio.network,
        )
    if name != "fake":
        logger.warning(
            "unknown tts_provider %r; falling back to the placeholder tone. "
            "Implement a provider in audio/tts/ and register it here.", name,
        )
    from ..audio.tts.fake import FakeTTS

    return FakeTTS()


def build_vision(config: Config) -> Any:
    """Pick the vision model named in config."""
    name = (config.model.provider or "").lower()
    if name in ("doubao", "ark", "volcano"):
        from ..model.doubao import DoubaoVision

        return DoubaoVision(
            config.model.api_key,
            model=config.model.vision_model,
            base_url=config.model.base_url,
            thinking=config.model.thinking,
            max_tokens=config.model.max_tokens,
            timeout_s=config.model.timeout_s,
            network=config.model.network,
        )
    if name == "ollama":
        from ..model.ollama import OllamaVision

        return OllamaVision(
            model=config.model.ollama_model,
            base_url=config.model.ollama_base_url,
            thinking=config.model.thinking,
            max_tokens=config.model.max_tokens,
            timeout_s=config.model.timeout_s,
        )
    if name != "fake":
        logger.warning(
            "unknown model.provider %r; falling back to the placeholder "
            "description. Implement a provider in model/ and register it here.",
            name,
        )
    from ..model.fake import FakeVision

    return FakeVision()


def build_brain(config: Config, tools=()) -> Any:
    """Pick the thing that decides what to say, wrapped in its fallback.

    `tools` are descriptions only — see ToolSurface. A brain that is handed a
    way to run them instead of a way to ask for them stops being swappable
    with an external agent, which is the whole reason it sits behind a seam.
    """
    primary = _one_brain(config, config.agent.brain, tools)
    backup_name = (config.agent.fallback or "").strip()
    if not backup_name or backup_name.lower() == config.agent.brain.lower():
        return primary
    try:
        backup = _one_brain(config, backup_name, tools)
    except Exception as exc:
        logger.warning("brain fallback %r unavailable: %s", backup_name, exc)
        return primary

    from ..agent.fallback import FallbackBrain

    return FallbackBrain(primary, backup)


def _one_brain(config: Config, name: str, tools=()) -> Any:
    name = (name or "").lower()
    if name in ("direct", "doubao", "ark"):
        from ..agent.direct import DirectBrain

        # Same Ark account as the vision model, so an empty key here borrows
        # that one rather than making the same string be typed twice.
        return DirectBrain(
            config.agent.api_key or config.model.api_key,
            model=config.agent.model,
            base_url=config.agent.base_url,
            thinking=config.agent.thinking,
            max_tokens=config.agent.max_tokens,
            temperature=config.agent.temperature,
            timeout_s=config.agent.timeout_s,
            history_turns=config.agent.history_turns,
            persona=config.agent.persona,
            knowledge=config.agent.knowledge,
            network=config.agent.network,
            tools=tools,
        )
    if name in ("ollama", "local"):
        from ..agent.direct import DirectBrain

        if not config.agent.ollama_model:
            raise ValueError("agent.ollama_model is empty")
        # Same client — Ollama serves the OpenAI shape — with no key, and
        # never through a proxy: it is on this machine, and a proxy that
        # intercepts localhost is a way to make a local model unreachable.
        return DirectBrain(
            "",
            model=config.agent.ollama_model,
            base_url=config.agent.ollama_base_url,
            thinking="none",
            max_tokens=config.agent.max_tokens,
            temperature=config.agent.temperature,
            timeout_s=max(config.agent.timeout_s, 60.0),
            history_turns=config.agent.history_turns,
            persona=config.agent.persona,
            knowledge=config.agent.knowledge,
            network="direct",
            tools=tools,
            label="ollama",
            needs_key=False,
            compact_metadata=True,
        )
    if name in ("openai", "gpt", "compatible"):
        from ..agent.direct import DirectBrain

        if not config.agent.openai_model:
            raise ValueError("agent.openai_model is empty")
        # The same client: this call is OpenAI-shaped either way. What differs
        # is that Ark's `thinking` field must not be sent — an endpoint that
        # does not know it rejects the whole request.
        return DirectBrain(
            config.agent.openai_api_key,
            model=config.agent.openai_model,
            base_url=config.agent.openai_base_url,
            thinking="none",
            max_tokens=config.agent.max_tokens,
            temperature=config.agent.temperature,
            timeout_s=config.agent.timeout_s,
            history_turns=config.agent.history_turns,
            persona=config.agent.persona,
            knowledge=config.agent.knowledge,
            network=config.agent.network,
            tools=tools,
            label="openai",
        )
    if name != "fake":
        logger.warning(
            "unknown agent brain %r; falling back to the placeholder. "
            "Implement one in agent/ and register it here.", name,
        )
    from ..agent.fake import FakeBrain

    return FakeBrain()



def build_asr(config: Config) -> Any:
    """Pick the ASR provider named in config, wrapped in its fallback."""
    primary = _one_asr(config, config.audio.asr_provider)
    backup_name = (config.audio.asr_fallback or "").strip()
    if not backup_name or backup_name.lower() == config.audio.asr_provider.lower():
        return primary
    try:
        backup = _one_asr(config, backup_name)
    except Exception as exc:
        logger.warning("fallback %r unavailable: %s", backup_name, exc)
        return primary

    from ..audio.asr.fallback import FallbackASR

    return FallbackASR(primary, backup)


def _one_asr(config: Config, name: str) -> Any:
    name = (name or "").lower()
    if name in ("doubao", "volcano", "bigmodel"):
        from ..audio.asr.doubao import DoubaoASR

        return DoubaoASR(
            endpoint=config.audio.doubao_asr_endpoint,
            resource_id=config.audio.doubao_asr_resource_id,
            api_key=config.audio.doubao_asr_api_key,
            app_id=config.audio.doubao_asr_app_id,
            access_token=config.audio.doubao_asr_access_token,
            language=config.audio.asr_language,
            network=config.audio.network,
        )
    if name in ("sherpa", "sherpa-onnx", "sherpa_onnx", "local"):
        from ..audio.asr.sherpa import SherpaASR

        return SherpaASR(
            config.audio.sherpa_model,
            config.audio.sherpa_refine_model,
            refine_ms=config.audio.sherpa_refine_ms,
            language=config.audio.asr_language,
            punct_model=config.audio.sherpa_punct_model,
        )
    if name in ("faster-whisper", "faster_whisper"):
        from ..audio.asr.whisper_faster import FasterWhisperASR

        return FasterWhisperASR(
            config.audio.asr_model, language=config.audio.asr_language
        )
    if name in ("whisper", "mlx-whisper", "mlx_whisper"):
        # "whisper" means "the local one this machine can run". mlx is Apple
        # Silicon only, and on the exhibition laptop the fallback would
        # otherwise be configured, installed, and dead — leaving recognition,
        # thinking, seeing and speaking all dependent on a venue's network.
        try:
            import mlx_whisper  # noqa: F401
        except Exception:
            from ..audio.asr.whisper_faster import FasterWhisperASR

            logger.info("mlx is unavailable here; using faster-whisper")
            return FasterWhisperASR(
                config.audio.asr_model, language=config.audio.asr_language
            )
        from ..audio.asr.whisper_mlx import MLXWhisperASR

        return MLXWhisperASR(
            config.audio.asr_model, language=config.audio.asr_language
        )
    if name != "fake":
        logger.warning("unknown asr provider %r; using the fake provider", name)
    from ..audio.asr.fake import FakeASR

    return FakeASR()


def check_environment(config: Config, *, skip: bool = False) -> None:
    """Run preflight and refuse to start on a blocking problem."""
    if skip:
        logger.warning("preflight skipped by request")
        return

    failures = [
        c for c in run_preflight(config, include_robot=True, include_gstreamer=True)
        if c.severity is Severity.FAIL
    ]
    if not failures:
        logger.info("preflight passed")
        return

    lines = ["Preflight failed; the Bridge will not start:"]
    for c in failures:
        lines.append(f"  [{c.name}] {c.detail}")
        if c.remedy:
            lines.append(f"    fix: {c.remedy}")
    raise SystemExit("\n".join(lines))


def create_server(
    config: Config | None = None,
    *,
    fake: bool = False,
    skip_preflight: bool = False,
    store: Any = None,
    controller: Any = None,
) -> Any:
    """Build the MCP server.

    `store` unlocks the tools that read settings — which songs exist, how the
    robot should move while singing. `controller` lets a caller that already
    owns the robot hand it over instead of a second one being built, which is
    what makes serving MCP and the console from one process possible: only one
    process may hold the robot at a time.
    """
    from mcp.server.mcpserver import MCPServer

    cfg = config or Config()
    check_environment(cfg, skip=skip_preflight or fake)
    borrowed = controller is not None
    controller = controller or build_controller(cfg, fake=fake)

    @asynccontextmanager
    async def lifespan(_server: Any) -> AsyncIterator[None]:
        # A borrowed controller belongs to whoever lent it: starting or
        # stopping it here would be tearing down someone else's robot.
        if not borrowed:
            await controller.start()
        logger.info("MCP server ready (robot=%s)", cfg.robot.host)
        try:
            yield
        finally:
            if not borrowed:
                await controller.stop()

    server = MCPServer(
        name="reachy-claw",
        title="ReachyStudio",
        version="1.0.0",
        instructions=INSTRUCTIONS,
        lifespan=lifespan,
    )
    tools.register(server, controller, store=store)
    resources.register(server, controller)

    server.reachy_controller = controller  # type: ignore[attr-defined]
    return server
