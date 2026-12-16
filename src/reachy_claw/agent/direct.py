"""One model call per turn.

The fast path, and the default. A desk companion's turns are mostly one step
— "what's the weather", "look at this", "sing something" — and running those
through a planner pays for planning that was never needed. Every extra model
round trip is about a second of a robot standing silent in front of someone,
and the budget between "they stopped talking" and "it starts answering" is
already mostly spent on recognition and synthesis.

The reply comes back as JSON so the emotion and the gestures arrive with the
sentence rather than needing a second call to ask for them. A model that
returns prose instead is not an error: the prose becomes the sentence, plainly
delivered, because a robot that says something flat is better than one that
says nothing while a parser is unhappy.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from .actions import allowed, clean
from .base import Reply, ToolCall, Turn
from .streaming import (
    HeadReader,
    header_line,
    prose_call_pending,
    speakable,
    tool_in_prose,
    without_prose_call,
)

logger = logging.getLogger("reachy_claw.agent.direct")

BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
DEFAULT_MODEL = "doubao-seed-2-1-pro-260628"

#: The half you are meant to edit: who the robot is and how it talks. It is a
#: setting because it is the one thing that changes what the robot is like,
#: and it travels in the database with everything else.
DEFAULT_PERSONA = """你是一个叫小智的桌面机器人，有一个可以转动的头和两根天线。
你在和面前的人说话，用中文，口语化，像朋友聊天。
一般说两三句话，不超过150个字；对方要求详细说的时候可以多说。
你说的话会被念出来，长了对方会不耐烦。"""

#: The half nobody edits: what the reply has to look like for the emotion and
#: the gestures to survive. Kept out of the editable persona on purpose —
#: edited away by accident, the robot would quietly stop moving and stop
#: colouring its voice, with nothing reporting that anything had changed.
FORMAT_CONTRACT = """
不要用书面语，不要罗列条目，不要用 Markdown。
你有身体，可以做动作。合适的时候把动作名放进 actions 里。
绝对不要在 text 里描写自己的动作。不要写「（晃了晃天线）」「（歪头）」这类旁白——
那些会被原样念出来。想做什么动作，就放进 actions。
如果对方要结束对话，把 farewell 设为 true，这一轮不要调用任何工具。
这些都算要结束：再见、拜拜、不聊了、退下、退出、你先忙、不用你了、先这样。

只输出一个 JSON 对象。不要在它前面或后面写任何字，不要先用白话说一遍再附上对象。格式：
{"text": "要说的话", "emotion": "情绪", "actions": ["动作"], "farewell": false}

emotion 从这些里选：neutral happy excited curious confused sad surprised greet sleepy
actions 从这些里选（可以为空数组）：%s
"""

#: The same contract for an answer that is spoken while it is written: what
#: the body needs first, on a line of its own, then the words as plain text.
#: Worded as in the measurement that chose it (DeepSeek 12/12, Doubao 9/12
#: kept it); see agent/streaming.py for what happens when a model does not.
STREAM_FORMAT_CONTRACT = """
不要用书面语，不要罗列条目，不要用 Markdown。
你有身体，可以做动作。合适的时候把动作名放进 actions 里。
绝对不要在要说的话里描写自己的动作。不要写「（晃了晃天线）」「（歪头）」这类旁白——那些会被原样念出来。
如果对方要结束对话，把 farewell 设为 true，这一轮不要调用任何工具。
这些都算要结束：再见、拜拜、不聊了、退下、退出、你先忙、不用你了、先这样。

回答分两部分，顺序不能变：
第一行只写一个 JSON 对象，说明情绪、动作、是否结束对话，写完立刻换行：
{"emotion": "情绪", "actions": ["动作"], "farewell": false}
从第二行开始，直接写你要说的话。纯文字，不加引号，不要再写任何 JSON 或符号。

emotion 从这些里选：neutral happy excited curious confused sad surprised greet sleepy
actions 从这些里选（可以为空数组）：%s
"""

# Local streaming replies can omit default-valued fields. The parser already
# supplies them; spending tokens on them delays the first speakable words.
COMPACT_STREAM_NOTE = """
第一行的 emotion 必须保留。有动作才写 actions；要结束对话才写 farewell:true。
省略 actions 表示没有动作，省略 farewell 表示继续对话；合适时仍应安排动作。
普通回答的最短第一行例如：{"emotion":"happy"}
有动作例如：{"emotion":"happy","actions":["nod"]}
结束对话例如：{"emotion":"neutral","farewell":true}
"""


#: Positive rather than negative on purpose, and that turned out to matter far
#: more than expected. This used to end with "只在真的需要时才用；能直接答的就
#: 直接答" — and deleting that line alone moved the measured tool-call rate from
#: 0/15 to 1/15. Replacing it with what to *do* moved it to 11/15. Told only
#: what to avoid, the model has nothing to act on; told when to call, it calls.
#:
#: The last line is what keeps that from becoming over-use: measured across
#: seven ordinary chat turns ("你好呀", "一加一等于几", "我有点累了"), no tool
#: was called at all.
TOOL_CONTRACT = """
你还可以先做一件事再回答。需要的时候，输出：
{"tool": {"name": "工具名", "arguments": {}}}
这一轮就只输出这个对象，不要同时给 text——结果会回给你，你再说话。

别人明确要你做某件你有工具的事（唱歌、跳舞、看东西），就调工具。
光说「好啊我唱」而不调工具，等于答应了不做——那是坏掉，不是有个性。
没有调工具，就不能说自己看到了什么、唱过了、跳过了，那是编造。
闲聊、能直接答的问题，就直接答，别调工具。
可用的工具：
%s
"""


#: The same instruction as TOOL_CONTRACT, minus the part about writing a JSON
#: object, for when the tools are handed to the API rather than described in
#: the prompt. The descriptions themselves travel in the `tools` field.
NATIVE_TOOL_GUIDE = """
你可以调用工具来做事。别人明确要你做某件你有工具的事（唱歌、跳舞、看东西），就调用对应的工具。
光说「好啊我唱」「我看看」而不调用工具，等于答应了不做——那是坏掉，不是有个性。
没有调用工具，就不能说自己看到了什么、唱过了、跳过了，那是编造。
闲聊、能直接答的问题，就直接答，不要调用工具。
"""


def api_tools(tools) -> list[dict[str, Any]]:
    """The tool descriptions in the OpenAI `tools` shape every endpoint here takes."""
    return [{
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": {
                "type": "object",
                "properties": spec.get("parameters") or {},
                "required": [],
            },
        },
    } for spec in tools]


def _tool_lines(tools) -> str:
    lines = []
    for spec in tools:
        args = spec.get("parameters") or {}
        shape = ("，参数：" + "、".join(sorted(args))) if args else "，无参数"
        lines.append(f"- {spec['name']}：{spec['description']}{shape}")
    return "\n".join(lines)


KNOWLEDGE_CONTRACT = """
下面是关于这台机器人、这个项目或它主人的资料。

有人问到相关内容时，**用你自己的话讲出来**，不要照念资料的原文，也不要说
「根据资料」「资料显示」这类话——你是在聊天，不是在念稿。
资料里没有的，就照常回答，不要硬往资料上靠。
一次只说要紧的那一两句，剩下的等人追问再说。

【资料】
%s
【资料结束】
"""


def system_prompt(persona: str = "", tools=(), knowledge: str = "",
                  native: bool = False, streaming: bool = False,
                  compact_metadata: bool = False) -> str:
    """The persona the user wrote, plus the contract the parser depends on.

    The tool section is added only when there are tools. An empty list of
    verbs is worse than no section: it invites the model to invent one. The
    same is true of an empty material section, which invites a robot to
    apologise for having nothing to consult.

    The material goes in whole rather than through a search. At a couple of
    thousand characters the model sees all of it, which beats the top few
    passages retrieval would hand back, and retrieval's own failure mode — a
    wrong passage used with confidence — cannot arise. The instructions above
    it matter as much as the text: without them the robot reads the material
    aloud like a brochure, or drags it into questions it has nothing to do
    with.
    """
    contract = STREAM_FORMAT_CONTRACT if streaming else FORMAT_CONTRACT
    prompt = (persona.strip() or DEFAULT_PERSONA) + contract % " ".join(allowed())
    if streaming and compact_metadata:
        prompt += COMPACT_STREAM_NOTE
    if tools:
        prompt += NATIVE_TOOL_GUIDE if native else TOOL_CONTRACT % _tool_lines(tools)
    if knowledge and knowledge.strip():
        prompt += KNOWLEDGE_CONTRACT % knowledge.strip()
    return prompt




#: Settings that all mean "do not reason before answering". 「关」 in the
#: console is `disabled`, which read as an Ark-only word and so was sent only
#: as Ark's switch — and an endpoint that does not know that word reasons
#: anyway. They are the same instruction and now send the same thing.
_NO_THINKING = ("none", "disabled", "off", "")


class DirectBrainError(RuntimeError):
    """Raised with the vendor's own message, so the cause is visible."""


class DirectBrain:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        base_url: str = BASE_URL,
        thinking: str = "disabled",
        max_tokens: int = 300,
        temperature: float = -1.0,
        timeout_s: float = 20.0,
        history_turns: int = 6,
        persona: str = "",
        knowledge: str = "",
        tools=(),
        network: str = "direct",
        label: str = "direct",
        client: httpx.AsyncClient | None = None,
        needs_key: bool = True,
        compact_metadata: bool = False,
    ) -> None:
        # A model on this machine has no key to check, and refusing to start
        # without one would make the offline brain the one thing that cannot
        # run offline. Every cloud endpoint still has to have it: an empty key
        # there fails on the first turn, in front of somebody, instead of at
        # startup where it can be read.
        if needs_key and not api_key:
            raise DirectBrainError(f"{label} 对话模型没有配置 API Key。")
        self._api_key = api_key
        #: None until the endpoint has been asked once: True if it accepted
        #: the switches that turn reasoning off, False if it refused them.
        #: Remembered so the retry is paid once per process, not per turn.
        self._quiet_thinking: bool | None = None
        #: Whether tools go to the API as functions. None until the endpoint
        #: has been asked once, False for good after it refuses them — a local
        #: model without tool support, say — and then the tools are described
        #: in the prompt instead, the way they always were.
        #:
        #: Why this is the default, measured 2026-09-14 with the shipped tools,
        #: persona and knowledge, interleaved against the prompt: DeepSeek
        #: v4-flash called reachy_see 12/12 natively against 10/12 described —
        #: the two misses were "我得先看看再说" with nothing looked at — and
        #: equal elsewhere (sing 12/12, dance 9/9, 24/24 chat with no stray
        #: call); Doubao 2.1 pro equal everywhere and slightly faster. Never
        #: worse. It also takes the tool call out of the JSON reply, which is
        #: what a streamed answer needs.
        self._native_tools: bool | None = None
        #: The calls made so far this turn, so each observation the loop hands
        #: back is answered as the result of the call that asked for it.
        self._turn_calls: list[dict[str, Any]] = []
        #: What the model said before each of those calls, streamed. Replayed
        #: with the call so the answer after the tool does not say it again.
        self._turn_said: list[str] = []
        self._turn_key: tuple[int, str] | None = None
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._thinking = thinking
        self._max_tokens = max_tokens
        #: Negative means "do not send one", which is how it behaved before
        #: this existed. See AgentConfig.temperature.
        self._temperature = temperature
        self._history_turns = history_turns
        self._persona = persona
        self._knowledge = knowledge
        #: Descriptions only. The brain never receives a way to run one.
        self._tools = list(tools)
        self._label = label
        self._compact_metadata = compact_metadata
        # One client, kept open: a handshake per turn lands on the silence the
        # person is already sitting through.
        self._client = client or httpx.AsyncClient(
            timeout=timeout_s, trust_env=(network == "system")
        )
        self._owns_client = client is None

    @property
    def name(self) -> str:
        return f"{self._label}:{self._model}"

    def _messages(
        self, heard: str, history: list[Turn], observations: list[str] = (),
        *, streaming: bool = False,
    ) -> list[dict[str, str]]:
        native = bool(self._tools) and self._native_tools is not False
        messages: list[dict[str, Any]] = [{
            "role": "system",
            "content": system_prompt(self._persona, self._tools, self._knowledge,
                                     native=native, streaming=streaming,
                                     compact_metadata=self._compact_metadata),
        }]
        for turn in history[-self._history_turns:]:
            messages.append({"role": "user", "content": turn.heard})
            if turn.said and streaming:
                # Replayed in the shape it is being asked for, for the same
                # reason as below: the model copies what it sees itself do.
                messages.append({"role": "assistant", "content": (
                    header_line(turn.emotion, turn.actions,
                                compact=self._compact_metadata) + "\n" + turn.said)})
            elif turn.said:
                # Replayed as the object it was, not as prose. Feeding past
                # replies back as plain text teaches the model that plain
                # text is acceptable, and it drifts out of the format within
                # two turns — measured: by the second reply the actions field
                # was empty and the gestures had become parenthetical stage
                # directions inside the sentence, which get read aloud.
                messages.append({"role": "assistant", "content": json.dumps({
                    "text": turn.said,
                    "emotion": turn.emotion,
                    "actions": turn.actions,
                    "farewell": False,
                }, ensure_ascii=False)})
        messages.append({"role": "user", "content": heard})
        if native and len(self._turn_calls) == len(observations):
            # Each result answers the call that asked for it, the way the API
            # expects: the model's call, then the tool's reply to that call.
            for call, said, seen in zip(self._turn_calls, self._turn_said, observations):
                messages.append({"role": "assistant", "content": said,
                                 "tool_calls": [call]})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": seen})
            return messages
        for seen in observations:
            # Framed as a result rather than as something the person said, so
            # the model answers about it instead of replying to it. Also the
            # path when the calls and results do not line up — the backup
            # brain answering a turn whose tool the primary asked for.
            messages.append({"role": "user", "content": f"[工具结果] {seen}"})
        return messages

    def _payload(self, heard: str, history: list[Turn], observations,
                 *, streaming: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": self._messages(heard, history, observations, streaming=streaming),
        }
        if self._temperature >= 0:
            payload["temperature"] = self._temperature
        if streaming:
            payload["stream"] = True
        if self._tools and self._native_tools is not False:
            payload["tools"] = api_tools(self._tools)
            payload["tool_choice"] = "auto"
        if self._thinking not in _NO_THINKING:
            payload["thinking"] = {"type": self._thinking}
        elif self._quiet_thinking is not False:
            # "none" used to mean send nothing and let the endpoint decide.
            # Measured against DeepSeek v4-flash, the endpoint decides to
            # think: 57 completion tokens of reasoning and zero of answer,
            # with finish_reason "stop" — the model considers itself finished
            # having only thought. It is not a reliable failure either; the
            # same prompt answers fine when it happens to think less, which
            # at a stand is worse than never working.
            #
            # Only these two switch it off rather than merely trim it
            # (measured: reasoning_tokens becomes absent, not smaller), and
            # both are needed because endpoints honour different ones.
            # Measured against Ollama on 2026-09-20, qwen3.8:27b, one
            # question: `thinking: {"type": "disabled"}` alone left it
            # thinking — 75 characters of reasoning nobody reads, 79
            # completion tokens; `reasoning_effort: "none"` switched it off,
            # 30 tokens. Sending only the first is what "关" in the console
            # used to do, so the local brain reasoned on every turn, spent
            # the time, and charged it to `agent.max_tokens`.
            payload["thinking"] = {"type": "disabled"}
            payload["reasoning_effort"] = "none"
        return payload

    def _refused(self, payload: dict[str, Any], exc: DirectBrainError) -> str:
        """What a refusal means for the next attempt: "tools", "thinking" or "".

        Shared by the whole and the streamed request, so the two cannot learn
        different things about the same endpoint.
        """
        if "tools" in payload and self._native_tools is None and _refuses_tools(exc):
            # Same arrangement as the thinking switches below: tried once,
            # given up for good on refusal, and the turn still answered.
            # Only on a refusal that names tools — a timeout or a wrong
            # key on the first turn says nothing about tool support, and
            # treating it as a refusal would switch this off for good.
            logger.info("%s does not take tools as functions (%s); "
                        "describing them in the prompt instead", self._label, exc)
            self._native_tools = False
            return "tools"
        # An endpoint that has never heard of these rejects the whole
        # request, which is why they were not sent before. So they are
        # sent once, and dropped for good on the first refusal.
        if self._quiet_thinking is not None or "thinking" not in payload:
            return ""
        logger.info(
            "%s does not take the thinking switches; asking without them",
            self._label,
        )
        self._quiet_thinking = False
        payload.pop("thinking", None)
        payload.pop("reasoning_effort", None)
        return "thinking"

    def _accepted(self, payload: dict[str, Any]) -> None:
        if self._quiet_thinking is None and "thinking" in payload:
            self._quiet_thinking = True
        if "tools" in payload and self._native_tools is None:
            self._native_tools = True

    async def respond(
        self, heard: str, history: list[Turn], observations: list[str] = (),
    ) -> Reply:
        key = (len(history), heard)
        if self._turn_key != key:
            self._turn_key = key
            self._turn_calls, self._turn_said = [], []
        payload = self._payload(heard, history, observations)

        try:
            body = await self._ask(payload)
        except DirectBrainError as exc:
            refused = self._refused(payload, exc)
            if refused == "tools":
                return await self.respond(heard, history, observations)
            if not refused:
                raise
            body = await self._ask(payload)
        self._accepted(payload)
        try:
            message = body["choices"][0]["message"]
            content = (message.get("content") or "").strip()
        except (KeyError, IndexError, TypeError):
            raise DirectBrainError(f"回复里没有内容：{str(body)[:300]}") from None
        calls = message.get("tool_calls") or []
        if calls:
            return self._tool_reply(calls[0])
        if not content:
            raise DirectBrainError("模型返回了空回答")
        return parse(content)

    def _names(self) -> set[str]:
        """The tools this brain was given, by name."""
        return {str(spec.get("name")) for spec in self._tools or ()}

    def _tool_reply(self, call: dict[str, Any], said: str = "") -> Reply:
        """One call at a time: the loop runs one, then asks again, and a budget
        of two per turn is counted in calls. Extra calls in the same message are
        dropped rather than run without being asked about."""
        function = call.get("function") or {}
        raw = function.get("arguments") or "{}"
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            logger.warning("unreadable tool arguments; calling with none")
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        name = function.get("name") or ""
        self._turn_said.append(said)
        self._turn_calls.append({
            "id": call.get("id") or f"call_{len(self._turn_calls)}",
            "type": "function",
            "function": {"name": name,
                         "arguments": json.dumps(arguments, ensure_ascii=False)},
        })
        return Reply(tool=ToolCall(name=name, arguments=arguments))

    async def respond_stream(
        self, heard: str, history: list[Turn], observations: list[str] = (),
    ) -> Reply:
        """The same decision as respond(), returned as soon as it is a decision.

        Returns once the first line has arrived — emotion, gestures, farewell
        — with the sentence still being written in `Reply.stream`; or, when
        the model asks for a tool, once the call is complete, with no stream.
        Everything before that point can still fail and fall back; nothing
        after it can, because by then the robot may be talking.

        Tools described in the prompt put the call inside the reply's JSON,
        where it cannot be streamed around, so an endpoint without function
        tools gets the whole-reply path.
        """
        key = (len(history), heard)
        if self._turn_key != key:
            self._turn_key = key
            self._turn_calls, self._turn_said = [], []
        if self._tools and self._native_tools is False:
            return await self.respond(heard, history, observations)
        payload = self._payload(heard, history, observations, streaming=True)
        try:
            response = await self._open(payload)
        except DirectBrainError as exc:
            refused = self._refused(payload, exc)
            if refused == "tools":
                return await self.respond(heard, history, observations)
            if not refused:
                raise
            response = await self._open(payload)
        self._accepted(payload)

        events = _events(response)
        head = HeadReader()
        calls: dict[int, dict[str, Any]] = {}
        #: Speech already past the first line, not yet handed over.
        said = ""
        #: Everything the model wrote, first line included, as it wrote it.
        raw = ""
        try:
            async for delta in events:
                for part in delta.get("tool_calls") or []:
                    _gather_call(calls, part)
                content = delta.get("content")
                if content:
                    raw += content
                    piece = head.feed(content)
                    if piece:
                        said += piece
                # A call written into the answer rather than made: run it,
                # and say none of it. See streaming._PROSE_CALL.
                named = tool_in_prose(said, self._names())
                if named and not calls:
                    return self._tool_reply(
                        {"function": {"name": named, "arguments": "{}"}},
                        without_prose_call(said).strip(),
                    )
                # Handed over at the first words, not at the first line.
                # Measured against DeepSeek: it writes the first line and
                # *then* calls the tool, so returning on the line alone lost
                # every see and every song (0/4 streamed against 4/4 whole).
                # Nothing is lost by waiting — there is nothing to say yet.
                spoken = without_prose_call(said)
                if head.decided and not calls and speakable(spoken) \
                        and not prose_call_pending(said):
                    reply = head.head

                    def late(call: dict[str, Any], written: str, reply=reply) -> None:
                        reply.tool = self._tool_reply(call, written).tool

                    reply.stream = _rest(spoken, events, head, raw,
                                         late, self._names())
                    return reply
            if calls:
                return self._tool_reply(calls[min(calls)], raw.strip() if speakable(said) else "")
            said += head.finish()
            named = tool_in_prose(said, self._names())
            if named:
                return self._tool_reply(
                    {"function": {"name": named, "arguments": "{}"}},
                    without_prose_call(said).strip(),
                )
            # An announcement for a tool nobody has is still not speech.
            said = without_prose_call(said)
        except BaseException:
            await events.aclose()
            raise
        reply = head.head
        if reply is not None and not speakable(said) and (reply.actions or reply.farewell):
            # A nod is an answer, and so is leaving. Told 再见, qwen3:32b writes
            # the first line with farewell set and stops — a decision, not an
            # empty reply. Raising here threw the goodbye away and spent a
            # round trip on the fallback brain to be told the same thing.
            return reply
        if reply is None or not speakable(said):
            raise DirectBrainError("模型返回了空回答")

        async def once():
            yield said

        reply.stream = once()
        return reply

    async def _open(self, payload: dict[str, Any]) -> httpx.Response:
        """Start a streamed request, raising the vendor's refusal like `_ask`."""
        request = self._client.build_request(
            "POST", f"{self._base_url}/chat/completions",
            headers=({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}),
            json=payload,
        )
        try:
            response = await self._client.send(request, stream=True)
        except httpx.HTTPError as exc:
            text = str(exc).strip() or type(exc).__name__
            raise DirectBrainError(
                f"{text} — 连不上接入点。本机代理是最常见的原因：国内接入点要直连。"
            ) from exc
        streamed = "event-stream" in response.headers.get("content-type", "")
        if response.status_code < 400 and streamed:
            return response
        try:
            raw = await response.aread()
        finally:
            await response.aclose()
        try:
            body = json.loads(raw)
        except Exception:
            raise DirectBrainError(f"HTTP {response.status_code}: {raw[:200]!r}") from None
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            vendor = body["error"]
            raise DirectBrainError(f"{vendor.get('code', '')}: {vendor.get('message', vendor)}")
        if response.status_code >= 400:
            raise DirectBrainError(f"HTTP {response.status_code}: {str(body)[:300]}")
        # An endpoint that ignored "stream" and answered whole. Still an answer.
        return httpx.Response(200, json=body, headers={"content-type": "application/json"})

    async def _ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                # No header at all when there is no key. A local model does
                # not check one, and an empty bearer token is rejected by some
                # implementations rather than ignored.
                headers=(
                    {"Authorization": f"Bearer {self._api_key}"}
                    if self._api_key else {}
                ),
                json=payload,
            )
        except httpx.HTTPError as exc:
            text = str(exc).strip() or type(exc).__name__
            raise DirectBrainError(
                f"{text} — 连不上接入点。本机代理是最常见的原因：国内接入点要直连。"
            ) from exc
        try:
            body = response.json()
        except Exception:
            raise DirectBrainError(
                f"HTTP {response.status_code}: {response.text[:200]}"
            ) from None
        if isinstance(body.get("error"), dict):
            vendor = body["error"]
            raise DirectBrainError(
                f"{vendor.get('code', '')}: {vendor.get('message', vendor)}"
            )
        if response.status_code >= 400:
            raise DirectBrainError(f"HTTP {response.status_code}: {str(body)[:300]}")
        return body

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


async def _events(response: httpx.Response) -> AsyncIterator[dict[str, Any]]:
    """The deltas of a streamed completion, in order. Closes the response."""
    try:
        if "event-stream" not in response.headers.get("content-type", ""):
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
            calls = [dict(call, index=i) for i, call in enumerate(message.get("tool_calls") or [])]
            yield {"content": message.get("content") or "", "tool_calls": calls}
            return
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                body = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(body.get("error"), dict):
                vendor = body["error"]
                raise DirectBrainError(f"{vendor.get('code', '')}: {vendor.get('message', vendor)}")
            for choice in body.get("choices") or []:
                yield choice.get("delta") or {}
    except httpx.HTTPError as exc:
        raise DirectBrainError(f"回答中途断了：{str(exc).strip() or type(exc).__name__}") from exc
    finally:
        await response.aclose()


def _gather_call(calls: dict[int, dict[str, Any]], part: dict[str, Any]) -> None:
    """A streamed tool call arrives in pieces: id and name first, arguments after."""
    call = calls.setdefault(int(part.get("index") or 0),
                            {"id": "", "type": "function",
                             "function": {"name": "", "arguments": ""}})
    if part.get("id"):
        call["id"] = part["id"]
    function = part.get("function") or {}
    if function.get("name") and not call["function"]["name"]:
        call["function"]["name"] = function["name"]
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        call["function"]["arguments"] += arguments
    elif isinstance(arguments, dict):
        call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)


async def _rest(first: str, events, head: HeadReader, raw: str, on_call,
                names=()) -> AsyncIterator[str]:
    """The sentence after the first line, as the model writes it.

    A failure halfway is raised and ends the sentence where it got to. It
    cannot fall back: part of it may already have been said.

    A tool call after the words is reported through `on_call` once the stream
    has ended, never before: measured, DeepSeek asked to sing writes
    "好嘞，这就开唱。" and then calls the song, 8 times out of 8. So the line
    is said and the song still sung. A stream closed early — the person talked
    over it — reports nothing, and nothing gets run.
    """
    calls: dict[int, dict[str, Any]] = {}
    #: Text an announcement might still be growing into. Held back rather than
    #: said, and only while the opening bracket is unmatched.
    held = ""
    try:
        if first:
            yield first
        async for delta in events:
            for part in delta.get("tool_calls") or []:
                _gather_call(calls, part)
            content = delta.get("content")
            if content:
                raw += content
                piece = head.feed(content)
                if piece:
                    held += piece
                    if not prose_call_pending(held):
                        speech = without_prose_call(held)
                        held = ""
                        if speech:
                            yield speech
        if held:
            yield without_prose_call(held)
        if calls:
            on_call(calls[min(calls)], raw.strip())
        else:
            # Written into the answer instead of called. Late, but the loop
            # runs it the same way it runs DeepSeek's after-the-line call.
            named = tool_in_prose(raw, names)
            if named:
                on_call({"function": {"name": named, "arguments": "{}"}},
                        without_prose_call(raw).strip())
    finally:
        await events.aclose()


def _refuses_tools(exc: Exception) -> bool:
    """Does this error say the endpoint does not take function tools?

    Ollama words it "does not support tools"; OpenAI-compatible servers name
    the field. Anything that does not mention tools is some other problem.
    """
    text = str(exc).lower()
    return any(word in text for word in ("tool", "function"))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.S)


def _objects(text: str):
    """Yield every balanced {...} in the text, outermost first.

    Not a regex, because a sentence can contain braces and a JSON string can
    contain them too. Brace matching that ignores what is inside quotes gets
    this right; a regex gets it right until the day it does not.
    """
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                yield text[start:i + 1]
                start = -1
            elif depth < 0:
                depth = 0


def parse(content: str) -> Reply:
    """Turn the model's answer into a Reply, and never fail doing it.

    The object is looked for anywhere in the reply, not only at the start.
    Measured against the live model: it sometimes writes the sentence in prose
    and *then* appends the object, and treating that as prose made the robot
    read its own JSON out loud.

    A reply that really is only prose still becomes the sentence, delivered
    plainly — a model ignoring the format is not worth a silent robot.
    """
    text = content.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    data: Any = None
    for candidate in _objects(text):
        try:
            found = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        # "tool" as well as "text": a turn where the brain wants to look
        # before it speaks has no sentence in it at all, and matching on
        # "text" alone dropped it and fell through to reading the object out.
        if isinstance(found, dict) and ("text" in found or "tool" in found):
            data = found
            break

    if data is None and text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # A truncated object still has a usable sentence in it, and the
            # closing quote may be missing too — a robot reading its own
            # braces aloud is worse than a sentence that stops early.
            said = re.search(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)("|$)', text)
            if said and said.group(1):
                try:
                    return Reply(text=json.loads(f'"{said.group(1)}"'))
                except json.JSONDecodeError:
                    return Reply(text=said.group(1))
            logger.warning("unparseable object from the model (%d characters)", len(text))
            return Reply()
    if not isinstance(data, dict):
        logger.info("the model did not return an object; speaking it as-is")
        return Reply(text=_prose(content))

    return Reply(
        text=str(data.get("text") or "").strip(),
        emotion=str(data.get("emotion") or "neutral").strip().lower(),
        actions=clean(data.get("actions") if isinstance(data.get("actions"), list) else []),
        farewell=bool(data.get("farewell")),
        tool=_tool_call(data.get("tool")),
    )


def _tool_call(raw: Any) -> ToolCall | None:
    """A tool request, or None. Never raises: a malformed one costs the tool,
    not the turn — the loop asks again without it and the brain answers."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    args = raw.get("arguments")
    return ToolCall(name=name, arguments=args if isinstance(args, dict) else {})


def _prose(content: str) -> str:
    """The sentence from a reply that was not an object, with any braces gone.

    Whatever is left after removing brace-delimited blocks: a model that
    writes prose and then thinks better of it leaves the object behind, and
    the robot must not read that aloud.
    """
    text = content.strip()
    for block in _objects(text):
        text = text.replace(block, " ")
    fenced = _FENCE.sub(" ", text)
    return " ".join(fenced.split()).strip()
