"""Configuration. Defaults match the Sprint 0 verified baseline."""

from __future__ import annotations

import dataclasses
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """A config file the user has to fix, reported so they can fix it.

    A mistyped key used to raise a bare TypeError, a mistyped section was
    silently ignored, and a wrong type was accepted and blew up much later
    somewhere unrelated. Configuration is edited by hand, so each of those
    has to name the file, the place, and what is allowed instead.
    """


def _coerce(value: Any, target: type, where: str) -> Any:
    if target is Any or value is None:
        return value
    if target is bool:
        if isinstance(value, bool):
            return value
        # The settings also arrive from a web form, where every value is a
        # string. Only the two canonical spellings are accepted: "yes", "1"
        # and "on" all mean true to somebody, and guessing which is how a
        # setting ends up meaning the opposite of what was typed.
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
        raise ConfigError(f"{where}: expected true or false, got {value!r}")
    if target in (int, float):
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        try:
            return target(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}: expected a number, got {value!r}") from None
    if target is str:
        return value if isinstance(value, str) else str(value)
    return value


def _build(cls: type, raw: Any, section: str, path: str) -> Any:
    """Instantiate a config dataclass, rejecting unknown keys and bad types."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: section '{section}' must be a mapping, got {raw!r}")

    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ConfigError(
            f"{path}: unknown option(s) {', '.join(repr(u) for u in unknown)} "
            f"in section '{section}'. Valid options: {', '.join(sorted(fields))}"
        )

    values = {}
    for key, value in raw.items():
        annotation = fields[key].type
        target = {"float": float, "int": int, "bool": bool, "str": str}.get(
            annotation if isinstance(annotation, str) else getattr(annotation, "__name__", "")
        )
        values[key] = (
            _coerce(value, target, f"{path}: {section}.{key}") if target else value
        )
    return cls(**values)

# The exact SDK/daemon pair every Sprint 0 probe passed against.
VERIFIED_SDK_VERSION = "1.10.0"
VERIFIED_DAEMON_VERSION = "1.8.4"


@dataclass(slots=True)
class RobotConfig:
    #: The wired address. Changed from the Wi-Fi one on 2026-09-07: measured
    #: over the cable the link is 2.0 ms with 0.10 ms of jitter, against
    #: 147 ms with 162 ms of jitter over Wi-Fi — and jitter, not bandwidth, is
    #: what a person hears as stuttering speech.
    host: str = "reachy-mini.local"
    port: int = 8000
    connect_timeout_s: float = 8.0
    #: For the one thing the daemon has no endpoint for: shutting the robot
    #: down. The daemon can restart itself and stop itself, but it cannot
    #: power off the machine it runs on, so that goes over SSH.
    ssh_user: str = "pollen"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(slots=True)
class TimeoutConfig:
    rest_s: float = 5.0
    motion_max_s: float = 5.0
    reconnect_backoff_s: list[float] = field(
        default_factory=lambda: [0.5, 1.0, 2.0, 4.0, 8.0]
    )


@dataclass(slots=True)
class StateConfig:
    thinking_watchdog_s: float = 10.0
    speaking_watchdog_s: float = 30.0


@dataclass(slots=True)
class MotionConfig:
    min_interval_s: float = 0.08
    default_intensity: float = 0.6
    #: Let the daemon add its audio-reactive wobble while the robot speaks,
    #: instead of playing a fixed loop of our own. Its movement follows the
    #: actual waveform, which a loop cannot.
    speech_wobble: bool = True
    #: What the robot does with its body while it sings.
    #: "slow"   — the dances, run slower. Watched on the robot the dances are
    #:            the right size over a song and the wrong tempo.
    #: "gentle" — a smaller sway at its own tempo.
    #: "dance"  — the dances at full speed, as they are on their own.
    #: Which reads better is a judgement about a robot in a room, so both are
    #: kept and this switches between them.
    sing_style: str = "slow"
    sing_speed: float = 0.6
    #: How big the singing choreography is, 0-1. Separate from
    #: default_intensity, which is what the agent's nods and shakes use — one
    #: slider for both would mean toning down a song and toning down a nod at
    #: the same time.
    sing_intensity: float = 1.0
    #: Which choreography, or empty for a random one from the style's set.
    #: Random is right for a demonstration and wrong for comparing settings:
    #: the three dances have different natural tempos, so the same speed looks
    #: different depending on which one came up.
    sing_dance: str = ""
    #: Turn towards whoever just spoke, using the microphone array's own
    #: direction of arrival.
    look_at_speaker: bool = True


@dataclass(slots=True)
class VisionConfig:
    poll_interval_s: float = 0.03
    max_width: int = 1024
    jpeg_quality: int = 75
    # Probe C saw stalls up to 4.1s, so anything older than this means the
    # stream is genuinely broken rather than briefly hiccuping.
    stale_after_s: float = 5.0
    first_frame_timeout_s: float = 10.0


@dataclass(slots=True)
class AudioConfig:
    #: How far ahead of real time to push audio. Too much overruns the robot's
    #: buffer, too little leaves audible gaps.
    lead_s: float = 0.25
    #: One utterance handed over as text. The guard is against an agent
    #: passing the robot an essay to read aloud.
    max_utterance_s: float = 60.0
    #: A whole answer, spoken a sentence at a time while the model is still
    #: writing. It needs its own, larger ceiling: the sixty above was set when
    #: every utterance was one sentence, and a story told at the local voice's
    #: pace runs past it — measured, a thirteen-sentence answer was cut at
    #: "playback exceeded 60s" with a paragraph still to say, which from the
    #: room looks like the robot losing its thread. This length is already
    #: bounded by agent.max_tokens, so this is a runaway guard rather than a
    #: budget: 600 tokens cannot become more than about 150 seconds of speech.
    max_answer_s: float = 240.0
    #: "direct" or "system", as for the vision model. Both voice endpoints are
    #: domestic, and this machine's proxy exists to reach services abroad:
    #: measured, first audio went from ~800ms direct to 1708ms through it.
    #: httpx and websockets both read the environment unless told not to.
    network: str = "direct"
    max_text_chars: int = 500
    tts_provider: str = "fake"
    #: Used when the main voice cannot be reached. "system" is macOS `say`:
    #: local, Chinese, no key, no network, and already the right format.
    #:
    #: Thinking, seeing, hearing and speaking all reach a cloud, and at a
    #: venue the network is the thing least likely to hold. A robot that
    #: cannot think can still nod and one that cannot see can say so — one
    #: that cannot speak is a prop. The voice will not be the cloned one and
    #: everybody will hear that; it is still the difference between a
    #: different voice and no voice.
    #: macOS has `say`; Linux has neither it nor anything like it, which left
    #: this robot able to hear and not answer whenever the network went. So
    #: the default is chosen per platform rather than being one name that is
    #: wrong on half the machines.
    tts_fallback: str = field(default_factory=lambda:
        "system" if platform.system() == "Darwin" else "piper")
    #: Empty means "look under ~/tts-voices". 63MB of weights is not source
    #: and does not belong in the database either, so it sits beside the songs.
    piper_model: str = ""
    #: Where CosyVoice answers. It runs in a container with torch and nine
    #: gigabytes of weights; the Bridge stays CPU-only and talks to it over
    #: HTTP, so that a dead GPU service costs the robot its voice quality and
    #: not its voice. Empty uses the loopback port published by Docker.
    cosyvoice_url: str = ""
    doubao_api_key: str = ""
    doubao_app_id: str = ""
    doubao_access_token: str = ""
    doubao_voice: str = ""
    #: seed-tts-2.0 for the public voices, seed-icl-2.0 for cloned ones. Not
    #: interchangeable: a cloned speaker on the public resource is rejected.
    doubao_tts_resource_id: str = "seed-tts-2.0"
    #: Judged by ear on the robot: 1.0 reads as hurried in a room, and the
    #: status page can change it on the live voice for the next sentence.
    doubao_speed: float = 0.9
    asr_provider: str = "fake"          # "whisper" (local) or "doubao" (cloud)
    asr_model: str = "mlx-community/whisper-small-mlx"
    asr_language: str | None = "zh"
    default_listen_s: float = 5.0
    #: End a turn when the speaker stops rather than when the clock runs out.
    #: The window a person needs is the length of what they were going to say,
    #: which nobody knows in advance.
    vad_enabled: bool = True
    #: How much louder than the room counts as a voice. A ratio, because the
    #: room is what changes: measured 0.004 rms in a quiet office and 0.02
    #: with a laptop playing across the desk.
    vad_threshold: float = 3.0
    #: A floor under the measured room level, so a quiet moment cannot set the
    #: bar where the room itself trips it — and a ceiling over it, so a voice
    #: arriving during the first moment of a turn cannot set a bar it then
    #: fails to clear. In the office the room reads 0.001 to 0.007, far under
    #: the floor, so the floor is what decides; a hall full of people is the
    #: case the ratio is there for, and the case these two exist to retune.
    vad_floor_rms: float = 0.002
    vad_ceiling_rms: float = 0.02
    #: How long silence has to persist before the turn ends. People pause
    #: inside sentences; ending on the first quiet frame makes three turns out
    #: of one, each reaching the model without the rest of what was said.
    #: How long a voice must fill before it counts. Long enough that the
    #: robot's own servos cannot supply the frames — see audio/vad.py.
    vad_start_ms: int = 400
    vad_silence_ms: int = 700
    #: How long to wait for somebody to start.
    vad_max_wait_s: float = 8.0
    #: And the longest one turn may run.
    vad_max_speech_s: float = 20.0

    # Cloud ASR. Keeping the local engine configured as a fallback matters
    # more than it looks: with both ears and mouth in the cloud, a venue with
    # bad wifi leaves the robot deaf and mute at the same time.
    #: Chosen per platform for the same reason the voice fallback is: on
    #: Linux, whisper means faster-whisper, which this project has never
    #: declared as a dependency — so the configured fallback was installed
    #: nowhere and the robot stayed deaf whenever the network went. sherpa is
    #: already here for the wake word. A machine with no local models simply
    #: has no fallback; `build_asr` warns and keeps the primary.
    asr_fallback: str = field(default_factory=lambda:
        "whisper" if platform.system() == "Darwin" else "sherpa")
    #: Local recognition (sherpa-onnx). Empty means "look under ~/asr-models":
    #: 700MB of weights is not source, so they sit beside the songs and the
    #: Piper voices rather than in git or in the database.
    sherpa_model: str = ""
    sherpa_refine_model: str = ""
    #: How long the second pass may spend before the streamed text is used
    #: instead. It runs after the person stops talking, so every millisecond
    #: is silence they are sitting through; measured 47-96 ms for a normal
    #: sentence, so this is headroom rather than a budget.
    sherpa_refine_ms: int = 300
    #: Neither recogniser writes punctuation, so what reaches the model is one
    #: long run of characters. Empty looks for the model beside the others;
    #: "off" turns it off. Costs 1-4ms a sentence, measured.
    sherpa_punct_model: str = ""
    doubao_asr_endpoint: str = (
        "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
    )
    # 2.0 小时版. 1.0 uses volc.bigasr.*, the concurrent tier .concurrent.
    doubao_asr_resource_id: str = "volc.seedasr.sauc.duration"
    doubao_asr_api_key: str = ""
    doubao_asr_app_id: str = ""
    doubao_asr_access_token: str = ""


@dataclass(slots=True)
class AgentConfig:
    """The thing that decides what to say.

    A direct model call is the default because a desk companion's turns are
    mostly one step, and every extra round trip is about a second of a robot
    standing silent. An agent framework is stronger at multi-step work and
    slower at everything; when one is wired up it plugs in here, and the two
    get measured on the same loop rather than argued about.
    """

    #: "direct" or "fake". A second vendor is a base_url, a model id and a key
    #: — the call is OpenAI-shaped either way. Set `thinking` to "none" for
    #: anything that is not Ark, which rejects the unknown parameter.
    brain: str = "fake"
    #: Used when the primary cannot be reached at all. Empty means no
    #: fallback: a model that answered badly is not retried elsewhere.
    fallback: str = ""

    # -- Ark (Doubao) --------------------------------------------------
    api_key: str = ""
    model: str = "doubao-seed-2-1-pro-260628"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    thinking: str = "disabled"

    # -- OpenAI-shaped -------------------------------------------------
    #: Any endpoint that speaks /chat/completions with a Bearer key. The
    #: `thinking` field is Ark's own and is never sent to this one.
    openai_api_key: str = ""
    openai_model: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    #: A model running on this machine. Its own fields rather than the OpenAI
    #: ones because both speak the same protocol and would otherwise fight
    #: over a single set — and the point of having three is being able to name
    #: three different things.
    #:
    #: No key: Ollama does not check one, and sending an empty bearer token
    #: makes some builds reject the request rather than ignore it.
    ollama_model: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    #: 600 rather than 300 since the persona was allowed 150 characters:
    #: a Chinese character costs one to two tokens, and the header line and
    #: any tool call come out of the same budget.
    max_tokens: int = 600
    #: Left to the endpoint unless set. Nobody had ever set it, which meant
    #: every model answered at whatever its own default was — around 0.7 for
    #: the local ones. Deciding whether to call a tool is close to a yes/no,
    #: and at 0.7 a borderline one flips between runs: the same sentence with
    #: the same prompt danced 12 times out of 15 and then 9 out of 15.
    #: -1 means "say nothing and let the endpoint choose", as before.
    temperature: float = -1.0
    timeout_s: float = 20.0
    network: str = "direct"
    #: How many past exchanges the brain is reminded of. Long enough to
    #: follow "and the other one?", short enough not to pay for the whole
    #: afternoon on every turn.
    history_turns: int = 6
    #: Store transcript text only after explicit opt-in.
    keep_transcripts: bool = False
    #: Stop talking when the person starts. On since 2026-09-16, when the
    #: user tried it at the robot: interrupting a reply and stopping a song
    #: both worked, with no reply stopped by itself. What made it safe to
    #: default on is that a level trigger has to produce a recognised word
    #: before the robot stops. See agent/barge_in.py.
    barge_in: bool = True
    #: How loud a voice has to be, held for most of 400 ms, to count. The
    #: robot's own voice peaked at 0.028 through the echo canceller; a person
    #: at a metre sat at 0.07-0.21. Raise it if the robot stops by itself.
    barge_in_bar: float = 0.02
    #: Start speaking once the model has written its first sentence, instead
    #: of when it has written the whole answer. On: it costs a short answer
    #: nothing and saves a long one the time the rest takes to write. Off
    #: exists to tell, when something sounds wrong, whether streaming is the
    #: cause. See agent/streaming.py.
    streaming: bool = True
    #: Cover the wait with a prepared line while the brain thinks.
    #: Make a short sound while the brain is still thinking.
    #:
    #: On. What was worth cutting was not the mechanism but the words: the
    #: robot has already moved by the time this is said — acknowledge() runs
    #: before anything is understood — so a clause announcing that it is
    #: thinking repeats what the body said and puts the real answer behind it.
    #: A breath does not. See THINKING_LINES.
    cover_wait: bool = True
    #: How long each turn records for. Until there is voice detection, a turn
    #: is a fixed window opened by a button rather than by someone speaking.
    listen_seconds: float = 5.0
    #: Who the robot is and how it talks — the half of the prompt meant to be
    #: edited. The format contract the parser depends on is appended by the
    #: code and is deliberately not editable: removed by accident, the robot
    #: would quietly stop moving and stop colouring its voice.
    persona: str = ""
    #: Material the robot should know: what this stand is showing, who built
    #: it, what the product does. Kept apart from the persona because they are
    #: different things — the persona is who it is, this is what it knows —
    #: and because material needs instructions of its own about how to use it.
    #:
    #: Deliberately the whole text rather than a retrieval index. At a couple
    #: of thousand characters the model can see all of it, which beats the top
    #: few passages a search would return, and retrieval's own failure — a
    #: wrong passage confidently used — cannot happen. Past roughly ten
    #: thousand characters that trade reverses.
    knowledge: str = ""


#: The name a song is tagged with when nobody said which voice sang it, and
#: what the songs already in the library are moved to. Kept as a name rather
#: than a flag so the next voice is one more profile, not a special case.
LEGACY_VOICE = "doubao-legacy"


@dataclass(slots=True)
class VoiceConfig:
    """Which voice the robot has — spoken and sung, which must be one voice.

    The six songs in the library were sung by the cloud voice that was in use
    when they were made. Point the robot at a different voice and it speaks as
    one person and sings as another, which is worse than not singing. So a
    song is tagged with the voice that sang it, and only the current voice's
    songs — plus any tagged with none — are ever played.

    A profile names a voice in both places it has to exist: the cloud voice id
    for the hosted provider, and a reference recording for the local one. The
    same human recording is cloned into both, so the robot sounds like itself
    whichever provider is switched on.
    """

    #: The profile in use. Songs tagged with it, and songs tagged with nothing,
    #: are the ones the robot may sing.
    profile: str = LEGACY_VOICE
    #: Zero-shot cloning needs the reference audio *and* what is said in it.
    #: Both live beside the database, like the songs: a WAV does not belong in
    #: a file whose promise is "copy this and the machine is configured".
    reference_audio: str = ""
    reference_text: str = ""
    #: Where the recordings to clone from are kept. Beside the model rather
    #: than beside the database, because the synthesis service reads them and
    #: it sees that directory — the Bridge writes here, the container reads
    #: the same files under `service_directory`.
    directory: str = "~/tts/voices"
    #: The same directory as the container sees it. Sending our path would
    #: have it look somewhere that does not exist inside it.
    service_directory: str = "/tts/voices"


@dataclass(slots=True)
class MusicConfig:
    """Pre-processed music, played straight from disk.

    Everything expensive happens once, on upload: decode, downmix, resample to
    the speaker's rate and normalise. Playback then costs a file read, which
    is the difference between a button that plays and a button that thinks
    about it first.
    """

    #: Audio lives beside the database rather than inside it. Worth knowing
    #: when moving machines: the database alone no longer carries everything.
    directory: str = "music"
    #: How far ahead of the speaker to push. Larger survives a network hiccup
    #: without a gap; smaller makes the stop button bite sooner, since audio
    #: already in the robot still plays. Music can afford the buffer — nobody
    #: is waiting on a song to answer them — so it is thicker than speech's.
    lead_s: float = 1.0
    #: Long enough for a demo clip, short enough that a stuck track cannot
    #: hold the speaker for the rest of the afternoon.
    max_seconds: float = 120.0
    #: Uploads are normalised to this so a track does not arrive twice as loud
    #: as the robot's own voice.
    loudness_lufs: float = -16.0


@dataclass(slots=True)
class ModelConfig:
    """The vision model that turns a camera frame into something to say.

    Two settings here decide whether the feature works at all, and neither is
    about the model's ability. `thinking` is the first: a reasoning model that
    deliberates before answering spends seconds doing it, and the whole budget
    between pressing the button and the robot speaking is about 1.5s once TTS
    takes its 0.8s. `max_tokens` is the second: asked an open question, a model
    with a 64k output limit will happily write an essay, and the robot will
    read all of it out loud.
    """

    provider: str = "fake"              # "doubao", "ollama" or "fake"
    api_key: str = ""
    #: Seed 1.6 vision is in the vendor's "Retiring" list and 404s;
    #: the current generation is seed-2.x. Whichever you pick has to be
    #: 开通 on the account first, or every call returns ModelNotOpen.
    vision_model: str = "doubao-seed-2-1-pro-260628"
    base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    #: "disabled" | "enabled" | "auto". Disabled unless someone asks for it:
    #: see the class docstring for why.
    thinking: str = "disabled"
    max_tokens: int = 200
    timeout_s: float = 20.0
    #: "direct" or "system". Measured against this machine's proxy: the Ark
    #: endpoint through it failed every call with an empty ConnectError after
    #: 5.2s; direct, the same request answered in 21ms. The proxy here exists
    #: to reach services abroad, and every provider configured so far is
    #: domestic — but this stays a setting, because an overseas model would
    #: need the opposite answer.
    network: str = "direct"
    #: A vision model on this machine, served by Ollama. Kept apart from the
    #: cloud fields so switching provider is one setting rather than four, and
    #: so switching back does not mean typing the Ark endpoint in again.
    ollama_model: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    #: The instruction does more for how this lands than the model choice does.
    #: Without the length limit the robot reads a paragraph to a waiting room.
    describe_prompt: str = (
        "用一句口语化的中文说出你看到的最有意思的东西，不超过30个字，"
        "不要罗列清单，不要以「图中」开头。"
    )
    #: Used instead of `describe_prompt` when somebody asked something
    #: specific. "Say the most interesting thing you see" is the right
    #: instruction for the console's 看一眼 button, which is asked nothing —
    #: and the wrong one in a conversation, where the most interesting thing
    #: in frame is rarely what the person is holding up. Reported as "the
    #: demo button is accurate, the conversation is not": same model, same
    #: frame, a question the eye never heard. `{question}` is filled in with
    #: what the brain says the person wants to know.
    answer_prompt: str = (
        "先看清这张图，然后用口语化的中文回答这个问题：{question}\n"
        "只说你真的看见的东西，看不清就直说看不清，不要猜。"
        "不超过40个字，不要罗列清单，不要以「图中」开头。"
    )


@dataclass
class WakeConfig:
    """Start a conversation by calling the robot's name.

    On since 2026-09-16. Measured on the user's voice through the robot's
    microphone it caught all three phrases 5 times out of 5 and never woke on
    the robot's own voice; three hours of a quiet office and fifteen minutes
    of dense Chinese speech that never said 小智 produced no false wake. Turn
    it off for a robot left in a room where nobody means to talk to it: a wake
    word that fires by accident answers a room nobody spoke to.
    """

    enabled: bool = True
    #: One phrase per line, in the model's own units: pinyin initial plus toned
    #: final for Chinese, ARPAbet for English, then @ and a name. Checked
    #: against the model's vocabulary before use, because the native library
    #: kills the process on a unit it does not have.
    keywords: str = (
        "n ǐ h ǎo x iǎo zh ì @你好小智\n"
        "x iǎo zh ì t óng x ué @小智同学\n"
        "HH AH0 L OW1 x iǎo zh ì @hello小智"
    )
    #: 0.25 as measured. Lower wakes more easily; 0.15 changed nothing on the
    #: real recording.
    threshold: float = 0.25
    #: Said the moment it wakes, before listening. Empty says nothing and only
    #: moves. Short on purpose: the person is about to talk.
    reply: str = "我在"


@dataclass(slots=True)
class LoggingConfig:
    level: str = "INFO"
    json: bool = False


#: Settings that must never be echoed back by an API or written to a log.
SECRET_KEYS: frozenset[str] = frozenset({
    "audio.doubao_api_key", "audio.doubao_access_token",
    "audio.doubao_asr_api_key", "audio.doubao_asr_access_token",
    "model.api_key", "agent.api_key", "agent.openai_api_key",
})


@dataclass(slots=True)
class Config:
    robot: RobotConfig = field(default_factory=RobotConfig)
    timeouts: TimeoutConfig = field(default_factory=TimeoutConfig)
    state: StateConfig = field(default_factory=StateConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    wake: WakeConfig = field(default_factory=WakeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Load YAML if present, then apply REACHY_CLAW_* env overrides."""
        raw: dict[str, Any] = {}
        name = str(path) if path is not None else "<defaults>"
        if path is not None:
            p = Path(path)
            if p.exists():
                try:
                    raw = yaml.safe_load(p.read_text()) or {}
                except yaml.YAMLError as exc:
                    raise ConfigError(f"{name}: could not parse YAML — {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"{name}: the top level must be a mapping")

        sections = {
            "robot": RobotConfig, "timeouts": TimeoutConfig, "state": StateConfig,
            "motion": MotionConfig, "vision": VisionConfig, "audio": AudioConfig,
            "model": ModelConfig, "music": MusicConfig,
            "agent": AgentConfig, "logging": LoggingConfig,
        }
        unknown = sorted(set(raw) - set(sections))
        if unknown:
            # Silently ignoring these is the worst outcome: the user believes
            # the setting applied and the robot quietly uses the default.
            raise ConfigError(
                f"{name}: unknown section(s) {', '.join(repr(u) for u in unknown)}. "
                f"Valid sections: {', '.join(sorted(sections))}"
            )

        cfg = cls(**{
            key: _build(dc, raw.get(key), key, name) for key, dc in sections.items()
        })
        if host := os.environ.get("REACHY_CLAW_HOST"):
            cfg.robot.host = host
        if port := os.environ.get("REACHY_CLAW_PORT"):
            cfg.robot.port = int(port)
        if level := os.environ.get("REACHY_CLAW_LOG_LEVEL"):
            cfg.logging.level = level
        return cfg

    # -- flat view, used by the store and the config API -----------------
    def flatten(self) -> dict[str, Any]:
        """``section.key -> value`` for every setting."""
        flat: dict[str, Any] = {}
        for section in dataclasses.fields(self):
            value = getattr(self, section.name)
            for field in dataclasses.fields(value):
                flat[f"{section.name}.{field.name}"] = getattr(value, field.name)
        return flat

    def apply(self, key: str, value: Any) -> None:
        """Set one ``section.key``, validating the type as the loader does."""
        section_name, _, field_name = key.partition(".")
        section = getattr(self, section_name, None)
        if not _ or section is None or not dataclasses.is_dataclass(section):
            raise ConfigError(f"unknown setting {key!r}")
        fields = {f.name: f for f in dataclasses.fields(section)}
        if field_name not in fields:
            raise ConfigError(
                f"unknown setting {key!r}. Valid keys in '{section_name}': "
                f"{', '.join(sorted(fields))}"
            )
        annotation = fields[field_name].type
        target = {"float": float, "int": int, "bool": bool, "str": str}.get(
            annotation if isinstance(annotation, str)
            else getattr(annotation, "__name__", "")
        )
        setattr(section, field_name, _coerce(value, target, key) if target else value)
