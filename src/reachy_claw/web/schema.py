"""How the control page is laid out.

Grouped into provider cards rather than one flat table, because the fields
that matter are the ones you fill in together and then want to test as a unit.

Field notes carry the traps. Volcano Engine's two consoles authenticate
differently and sending both schemes fails with a credentials error that says
nothing about the real cause — so the page says so where the fields are,
rather than leaving it to be rediscovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Field:
    key: str
    label: str
    note: str = ""
    kind: str = "text"                 # text | secret | number | select
    options: tuple[tuple[str, str], ...] = ()
    placeholder: str = ""


@dataclass(frozen=True, slots=True)
class Card:
    id: str
    title: str
    subtitle: str = ""
    note: str = ""
    fields: tuple[Field, ...] = ()
    test: str = ""                     # endpoint for this card's test button
    test_label: str = "测试连接"


CARDS: tuple[Card, ...] = (
    Card(
        id="robot",
        title="机器人",
        subtitle="Reachy Mini daemon",
        note="这台机器人不响应 ping（ICMP 被禁），用 daemon 的 REST 端口判断在线。",
        fields=(
            Field("robot.host", "IP 地址", "固定局域网 IP，不要用 mDNS 域名"),
            Field("robot.port", "daemon 端口", kind="number"),
            Field("robot.connect_timeout_s", "连接超时（秒）", kind="number"),
        ),
        test="/api/test/motion",
        test_label="让它点个头",
    ),
    Card(
        id="tts",
        title="语音合成 TTS",
        subtitle="文字 → 声音，机器人开口说话",
        note="鉴权两套二选一：新版控制台只填 API Key；旧版控制台填 APP ID + Access "
             "Token。两套同时填时只发新版，绝不会同时发送（同时发会被按旧版校验并报鉴权失败）。"
             "单向和双向的区别只在长回答上：实测一句话的回答双向不省时间（-18ms），"
             "三句话的回答省 3.3 秒。现在的按钮都是一句话，所以默认用单向。",
        fields=(
            Field("audio.tts_provider", "服务商", kind="select", options=(
                ("fake", "占位提示音（不发声，仅测通路）"),
                ("doubao", "豆包 单向流式（HTTP，整句送）"),
                ("doubao_ws", "豆包 双向流式（WebSocket，长回答才更快）"),
                ("piper", "Piper 本地合成（离线、纯 CPU，但音色是通用女声）"),
                ("cosyvoice", "CosyVoice 本地合成（能克隆音色、有情绪，首包约 1.4 秒）"),
            )),
            Field("audio.cosyvoice_url", "本地合成服务地址",
                  "CosyVoice 跑在容器里，留空用本机容器默认地址。"
                  "服务没起来时这一项会在「试听一句」里直接报错",
                  kind="text"),
            Field("audio.tts_fallback", "云端不通时用什么说话",
                  "本地、无需 Key、不联网。音色和豆包不同，但总好过一声不吭。"
                  "Linux 上用 Piper（默认），macOS 上用系统自带的 say",
                  kind="select",
                  options=(("piper", "Piper 本地语音（Linux 推荐）"),
                           ("system", "macOS 本地语音"),
                           ("", "不兜底"))),
            Field("audio.piper_model", "Piper 音色文件",
                  "留空就在 ~/tts-voices 下自己找。中文可用 zh_CN-huayan-medium，"
                  "从 rhasspy/piper-voices 下载，约 63MB"),
            Field("audio.doubao_tts_resource_id", "资源 ID",
                  "公版音色用 seed-tts-2.0；声音复刻出来的音色要用 seed-icl-2.0，"
                  "两者不能混", kind="select", options=(
                ("seed-tts-2.0", "seed-tts-2.0（公版音色）"),
                ("seed-icl-2.0", "seed-icl-2.0（复刻音色）"),
            )),
            Field("audio.doubao_api_key", "API Key", "新版控制台，推荐", kind="secret"),
            Field("audio.doubao_app_id", "APP ID", "旧版控制台，与 API Key 二选一"),
            Field("audio.doubao_access_token", "Access Token", "旧版控制台，配合 APP ID",
                  kind="secret"),
            Field("audio.doubao_voice", "音色", "留空用服务端默认音色"),
            Field("audio.doubao_speed", "语速", "1.0 为正常", kind="number"),
            Field("audio.network", "网络", "语音合成与识别共用。国内接入点走本机"
                  "代理会变慢——实测首音从 800ms 涨到 1708ms", kind="select",
                  options=(
                ("direct", "直连（推荐）"),
                ("system", "跟随本机代理设置"),
            )),
        ),
        test="/api/test/tts",
        test_label="试听一句",
    ),
    Card(
        id="asr",
        title="语音识别 ASR",
        subtitle="声音 → 文字，机器人听懂你说话",
        note="鉴权与 TTS 相同：两套二选一，同时填时只发新版。"
             "云端识别中文更准，但网络断了机器人就聋了——所以保留本地引擎作为降级，"
             "在展会这类网络不稳的场合尤其重要。",
        fields=(
            Field("audio.asr_provider", "服务商", kind="select", options=(
                ("doubao", "豆包 流式识别 2.0（云端，中文更准）"),
                ("sherpa", "本地流式识别（离线，边说边出字；纯 CPU）"),
                ("whisper", "本地 whisper（离线；Apple 芯片用 mlx，Intel 自动换 faster-whisper）"),
                ("fake", "固定台词（仅测通路）"),
            )),
            Field("audio.asr_fallback", "降级服务商",
                  "云端连不上时改用它；留空则不降级。Linux 上选本地流式识别——"
                  "whisper 在这里其实没装", kind="select", options=(
                ("sherpa", "本地流式识别（Linux 推荐）"),
                ("whisper", "本地 whisper（离线）"),
                ("", "不降级，直接报错"),
            )),
            Field("audio.doubao_asr_api_key", "API Key", "新版控制台，推荐",
                  kind="secret"),
            Field("audio.doubao_asr_app_id", "APP ID", "旧版控制台，与 API Key 二选一"),
            Field("audio.doubao_asr_access_token", "Access Token",
                  "旧版控制台，配合 APP ID", kind="secret"),
            Field("audio.doubao_asr_resource_id", "Resource ID",
                  "2.0 小时版 volc.seedasr.sauc.duration；并发版 .concurrent；"
                  "1.0 用 volc.bigasr.sauc.*", kind="select", options=(
                ("volc.seedasr.sauc.duration", "2.0 小时版"),
                ("volc.seedasr.sauc.concurrent", "2.0 并发版"),
                ("volc.bigasr.sauc.duration", "1.0 小时版"),
                ("volc.bigasr.sauc.concurrent", "1.0 并发版"),
            )),
            Field("audio.doubao_asr_endpoint", "WebSocket 地址"),
            Field("audio.asr_model", "本地 whisper 模型", "选 whisper 时用"),
            Field("audio.sherpa_model", "本地流式模型目录",
                  "留空就在 ~/asr-models 下自己找。实测选 "
                  "streaming-paraformer-bilingual-zh-en"),
            Field("audio.sherpa_refine_model", "本地精修模型目录",
                  "说完之后再读一遍整句，明显更准（长句字错率 38% → 14%）。"
                  "留空自动找 SenseVoice；填 off 则只用流式结果"),
            Field("audio.sherpa_punct_model", "标点模型",
                  "本地识别不带标点，模型读到的是一长串没断句的字。"
                  "留空＝用 ~/asr-models/punct-ct-transformer，填 off 关掉。"
                  "每句只要 1–4ms", kind="text"),
            Field("audio.sherpa_refine_ms", "精修最多等多久（毫秒）",
                  "超时就先用边说边出的那版文字。实测一句话只要 47–96 毫秒",
                  kind="number"),
            Field("audio.asr_language", "语言", "zh 为中文；留空则自动判断"),
            Field("audio.default_listen_s", "默认录音时长（秒）",
                  "关掉「按说完自动结束」时才用它", kind="number"),
            Field("audio.vad_enabled", "按说完自动结束",
                  "开：说完自然停就结束这一轮。关：固定录满上面那个时长",
                  kind="select", options=(("true", "开（推荐）"), ("false", "关"))),
            Field("audio.vad_silence_ms", "停多久算说完（毫秒）",
                  "太短会把一句话切成三句；700 大约是一个自然停顿", kind="number"),
            Field("audio.vad_threshold", "比环境噪音响几倍算人声",
                  "比例而不是绝对值，因为会变的是房间", kind="number"),
            Field("audio.vad_floor_rms", "人声音量下限（安静房间用这个）",
                  "房间比这还安静时，就用这个值乘上面的倍数当门槛。"
                  "办公室实测 0.001–0.007，所以平时是它在起作用", kind="number"),
            Field("audio.vad_ceiling_rms", "人声音量上限（嘈杂时用这个）",
                  "防止开口瞬间的人声被当成房间噪音，"
                  "把门槛顶到他自己都够不着", kind="number"),
            Field("audio.vad_max_wait_s", "等人开口最多几秒", kind="number"),
            Field("audio.vad_max_speech_s", "一轮最长几秒", kind="number"),
        ),
        test="/api/test/asr",
        test_label="录一句试试",
    ),
    Card(
        id="model",
        title="视觉模型",
        subtitle="看一眼 → 说出来",
        note="按下按钮到机器人开口，超过 2.5 秒就开始尴尬；TTS 首音已经要 0.8 秒，"
             "留给模型的预算约 1.5 秒。所以「深度思考」默认是关的——它想得越久，"
             "演示越冷场。字数上限同理：不限的话它会写一段作文，机器人会全部念出来。",
        fields=(
            Field("model.provider", "服务商", kind="select", options=(
                ("fake", "占位描述（不联网，仅测通路）"),
                ("doubao", "豆包 方舟（Volcengine Ark）"),
                ("ollama", "本机 Ollama（离线）"),
            )),
            Field("model.api_key", "API Key",
                  "方舟控制台的 ark-... 。注意：官网文档里的 curl 示例会自动填入"
                  "你的真实 Key，复制粘贴到别处前先想一下", kind="secret"),
            Field("model.vision_model", "模型 ID",
                  "必须先在方舟控制台开通，否则每次都返回 ModelNotOpen；"
                  "退役型号会返回 NotFound"),
            Field("model.base_url", "接入点", "方舟 v3 根地址，不要带 /chat/completions"),
            Field("model.thinking", "深度思考", "关掉最快；打开更准但会拖慢演示",
                  kind="select", options=(
                ("disabled", "关闭（推荐，演示用）"),
                ("auto", "由模型自己决定"),
                ("enabled", "始终开启（会明显变慢）"),
            )),
            Field("model.max_tokens", "回答长度上限", "按 token 算，200 约等于百来字",
                  kind="number"),
            Field("model.network", "网络",
                  "国内接入点走本机代理会连不上，且报错为空", kind="select",
                  options=(
                ("direct", "直连（推荐，国内接入点）"),
                ("system", "跟随本机代理设置（海外模型才需要）"),
            )),
            Field("model.timeout_s", "超时（秒）", kind="number"),
            Field("model.ollama_model", "本机模型",
                  "服务商选「本机 Ollama」才用得上。要带 vision 能力，"
                  "用 ollama show <名字> 看能力位里有没有 vision"),
            Field("model.ollama_base_url", "本机接入点",
                  "服务商选「本机 Ollama」才用得上"),
            Field("model.describe_prompt", "看图提示词 · 没人问的时候",
                  "演示页的「看一眼」和「你看看周围」用这条。"
                  "这一条对效果的影响比换模型还大"),
            Field("model.answer_prompt", "看图提示词 · 有人问的时候",
                  "对话里有具体问题时用这条，`{question}` 会换成对方问的话。"
                  "「说出最有意思的东西」放在这里是错的——画面里最有意思的，"
                  "往往不是对方举起来给你看的那个"),
        ),
        test="/api/test/vision",
        test_label="看一眼并描述",
    ),
    Card(
        id="agent",
        title="对话 · 选谁来回答",
        subtitle="听到之后，谁来决定说什么",
        note="先在这里选主力和备选，再去下面对应的那张卡填 Key。\n"
             "选「豆包 方舟」就填方舟那张，选「OpenAI 形式」就填 DeepSeek 那张，"
             "三张互不影响——它们各有各的字段，不会互相覆盖。\n"
             "注意：机器人说话时麦克风是被压住的，所以对话严格轮流——它说完才听得见你。",
        fields=(
            Field("agent.brain", "主力", "一轮一次模型往返", kind="select", options=(
                ("direct", "豆包 方舟（推荐）"),
                ("openai", "OpenAI 形式（DeepSeek 等）"),
                ("ollama", "本机 Ollama（离线）"),
                ("fake", "占位回答（不联网，仅测通路）"),
            )),
            Field("agent.fallback", "备选", "主力连不上时才用；答得不好不会换人",
                  kind="select", options=(
                ("", "不降级，直接报错"),
                ("openai", "OpenAI 形式（DeepSeek 等）"),
                ("ollama", "本机 Ollama（离线）"),
                ("direct", "豆包 方舟"),
            )),
            Field("agent.persona", "人设",
                  "它是谁、怎么说话。只写人设：输出格式那段由代码拼在后面，"
                  "不在这里编辑——删掉了它会安静地不动、不带情绪，而且不报错",
                  kind="multiline"),
            Field("agent.cover_wait", "思考时先说句垫场话",
                  "开：模型超过 0.4 秒没答上来时先「嗯……」一声。"
                  "关：只靠身子动一下表示收到",
                  kind="select", options=(("true", "开（推荐）"), ("false", "关"))),
            Field("agent.listen_seconds", "每轮录音时长（秒）",
                  "只在关掉「按说完自动结束」时起作用。开着时对话会一直录到你说完，最长 20 秒",
                  kind="number"),
        ),
    ),
    Card(
        id="brain_ark",
        title="接入点 · 豆包 方舟",
        subtitle="主力或备选选了「豆包 方舟」才需要填",
        note="火山方舟的接入点。上面「视觉模型」那张卡是另一套配置，两者互不相干——"
             "同一个模型也要各填一次。",
        fields=(
            Field("agent.api_key", "API Key",
                  "留空就借用「视觉模型」那张卡的 Key", kind="secret"),
            Field("agent.model", "模型 ID", "例如 doubao-seed-2-1-pro-…"),
            Field("agent.base_url", "接入点"),
            Field("agent.thinking", "深度思考",
                  "方舟专有。其它接入点不会收到这个字段——发过去会被整个请求拒绝",
                  kind="select",
                  options=(("disabled", "关"), ("enabled", "开"), ("auto", "自动"))),
        ),
        test="/api/test/brain?which=direct",
        test_label="问它一句",
    ),
    Card(
        id="brain_openai",
        title="接入点 · OpenAI 形式（DeepSeek 等）",
        subtitle="主力或备选选了「OpenAI 形式」才需要填",
        note="任何 OpenAI 兼容的接口都填这里：DeepSeek、GPT、以及各种转发端点。\n"
             "代码会自己在接入点后面拼 /chat/completions，所以填到 /v1 那一层。",
        fields=(
            Field("agent.openai_api_key", "API Key", kind="secret"),
            Field("agent.openai_model", "模型 ID",
                  "DeepSeek 目前是 deepseek-v4-flash 或 deepseek-v4-pro。"
                  "备选建议用 flash——它更快，而且不带推理模式；"
                  "推理模型爱先输出一段思考，会把我们要的 JSON 格式带偏"),
            Field("agent.openai_base_url", "接入点",
                  "DeepSeek 填 https://api.deepseek.com/v1"),
        ),
        test="/api/test/brain?which=openai",
        test_label="问它一句",
    ),
    Card(
        id="brain_ollama",
        title="接入点 · 本机 Ollama",
        subtitle="主力或备选选了「本机 Ollama」才需要填",
        note="跑在这台机器上的模型，不需要 Key，也不走网络。\n"
             "本地模型守 JSON 格式的能力通常不如云端——它答得不好不会触发降级，"
             "只有连不上才会。先小规模试一轮再上。",
        fields=(
            Field("agent.ollama_model", "模型",
                  "例如 qwen3:8b。要先在这台机器上 ollama pull 下来"),
            Field("agent.ollama_base_url", "接入点",
                  "默认就是 Ollama 的地址，一般不用改"),
        ),
        test="/api/test/brain?which=ollama",
        test_label="问它一句",
    ),
    Card(
        id="brain_limits",
        title="对话 · 细节参数",
        subtitle="一般不用动",
        note="",
        fields=(
            Field("agent.keep_transcripts", "保存对话原文",
                  "默认关闭，仅记录字数和耗时。开启后将问答明文写入本机运行库。关闭后不删除旧记录。",
                  kind="select", options=(("false", "关"), ("true", "开"))),
            Field("agent.history_turns", "记住几轮",
                  "越多越连贯，也越费 token", kind="number"),
            Field("agent.max_tokens", "回答长度上限", kind="number"),
            Field("agent.temperature", "随机度",
                  "-1 是不管，用模型自己的默认值（通常 0.7）。"
                  "本地模型实测：0.2 时该调工具的调了 89%（默认 75%），"
                  "说「退下」判成结束对话 90/90 全对（默认 81/90）；"
                  "云端两种设置都是满分。代价是回答的花样会少一些",
                  kind="number"),
            Field("agent.timeout_s", "超时（秒）", kind="number"),
            Field("agent.network", "网络",
                  "境内接入点一律直连。走代理实测让首字延迟从 350ms 涨到 1708ms",
                  kind="select",
                  options=(("direct", "直连"), ("system", "走系统代理"))),
            Field("agent.streaming", "边想边说",
                  "默认开：模型写出第一句就开始念，回答越长省得越多。排查声音或回答异常时可以先关掉对比",
                  kind="select", options=(("true", "开"), ("false", "关"))),
        ),
    ),
    Card(
        id="barge_in",
        title="打断",
        subtitle="它在说话时你开口，它就停下来听你说",
        note=("默认开，2026-09-16 真人验证：打断回答和打断唱歌都正常，也没有自己停下来过。"
              "声音够响只是提名，还要真的识别出字才会停，所以环境噪声不会让它误停——"
              "代价是小声插话可能漏掉，多说两个字就行。垫场词「嗯……」不会被打断。"),
        fields=(
            Field("agent.barge_in", "开关", "默认开",
                  kind="select", options=(("false", "关"), ("true", "开"))),
            Field("agent.barge_in_bar", "触发门槛",
                  "0.02 为实测值。机器人会自己停下就调高，喊了它不停就调低", kind="number"),
        ),
    ),
    Card(
        id="voice_profile",
        title="音色档案",
        subtitle="说话和唱歌得是同一个人",
        note=("音色档案是给当前这把嗓子取的名字。歌曲按档案绑定：只有当前档案的歌、"
              "以及没写档案的歌（比如纯伴奏）才会被唱。换了档案又没有对应的歌时，"
              "机器人会说这首还不会唱，而不是用别人的声音唱出来。\n"
              "换成本地合成时，同一份真人录音会分别克隆到云端和本地，所以两边听起来是一个人。"),
        fields=(
            Field("voice.profile", "当前档案",
                  "换名字等于换嗓子：旧档案的歌立刻不再唱。"
                  "现有歌曲属于 doubao-legacy"),
            Field("voice.reference_audio", "本地克隆参考录音",
                  "WAV 路径，和歌曲一样放在数据库外面。本地合成（CosyVoice）用它克隆音色"),
            Field("voice.reference_text", "参考录音的文字",
                  "零样本克隆要的是录音加它念的那句话，只给录音不够"),
        ),
    ),
    Card(
        id="wake",
        title="唤醒词",
        subtitle="叫它的名字，它就开始跟你对话",
        note=("打开后机器人一直在听，听到名字就说「我在」然后开始对话；对话自己结束后回到等待。"
              "对话进行中不听名字。实测（安静办公室、一米）三个词各 5/5 都能叫醒，"
              "机器人自己说这些词不会把自己叫醒；「小芝同学」这种只差声调的会误醒。"),
        fields=(
            Field("wake.enabled", "开关",
                  "默认开。放在没人打算跟它说话的房间里时关掉——误唤醒会让它回答空房间",
                  kind="select", options=(("false", "关"), ("true", "开"))),
            Field("wake.keywords", "唤醒词",
                  "一行一个，写法：拼音声母 + 带调韵母，英文用音素，最后 @名字。"
                  "例：x iǎo zh ì t óng x ué @小智同学。写错会在这里报出来，不会影响别的功能",
                  kind="multiline"),
            Field("wake.threshold", "灵敏度门槛", "0.25 为实测值，越小越容易被叫醒", kind="number"),
            Field("wake.reply", "被叫醒时说", "留空就只动不说话。短一点，对方马上要开口", ),
        ),
    ),
    Card(
        id="behaviour",
        title="行为与限制",
        subtitle="动作、视觉、状态机",
        fields=(
            Field("motion.default_intensity", "动作幅度",
                  "0–1。只影响点头、摇头这类动作，不影响唱歌和跳舞的编排"),
            Field("motion.sing_style", "唱歌时的动作",
                  "哪个更好看是看着机器人定的，不是算出来的——三个都留着，"
                  "换着试",
                  kind="select", options=(
                ("slow", "跳舞动作放慢（推荐）"),
                ("gentle", "小幅度左右摇 + 天线轻动"),
                ("dance", "跳舞动作原速"),
            )),
            Field("motion.sing_speed", "唱歌 · 放慢到几倍速",
                  "只在选「跳舞动作放慢」时生效。0.6 约等于慢一半，越小越慢",
                  kind="number"),
            Field("motion.sing_intensity", "唱歌 · 动作幅度",
                  "0–1，缩放唱歌时的编排。跳舞按钮不受影响", kind="number"),
            Field("motion.sing_dance", "唱歌 · 用哪支编排",
                  "随机适合演示，不适合对比——三支舞的自然节奏不同，"
                  "同一个速度看起来会不一样。要比较设置就固定一支",
                  kind="select", options=(
                ("", "随机"),
                ("dance_bob", "点头式（放慢/原速时）"),
                ("dance_sway", "转身式（放慢/原速时）"),
                ("dance_step", "踏步式（放慢/原速时）"),
                ("sway_soft", "轻摇 · 大（小幅度时）"),
                ("sway_softer", "轻摇 · 小（小幅度时）"),
            )),
            Field("timeouts.motion_max_s", "单个动作上限（秒）", "超时自动回中立位",
                  kind="number"),
            Field("state.thinking_watchdog_s", "思考超时（秒）",
                  "超过这个时间没有新调用就回到待机，避免卡在思考动画里", kind="number"),
            Field("vision.max_width", "图像宽度", "越小越省流量", kind="number"),
            Field("vision.stale_after_s", "画面过期（秒）",
                  "超过则拒绝返回旧画面，而不是让模型对着过期场景作答", kind="number"),
            Field("audio.max_text_chars", "单次朗读上限（字）", kind="number"),
            Field("audio.lead_s", "说话缓冲（秒）",
                  "往机器人里预推多少音频。大了抗网络抖动、声音不容易一顿一顿，"
                  "但按停之后还会多说这么久", kind="number"),
            Field("music.lead_s", "音乐缓冲（秒）",
                  "同上。音乐可以给厚一点——没人等着一首歌回答问题", kind="number"),
        ),
    ),
    Card(
        "knowledge", "知识填充",
        "让它知道一些它本来不知道的事",
        "把资料贴进来——展台介绍、产品说明、你自己的情况都行。"
        "有人问到相关内容时，它会用自己的话讲出来，而不是照念；"
        "资料里没有的，它照常回答，不会硬往上靠。",
        (
            Field("agent.knowledge", "资料",
                  "两千字以内最合适。这一整段都会交给模型，所以它看得到全部内容，"
                  "不是检索出来的片段——也就没有「检索错段落」这种失败。"
                  "超过一万字才需要考虑换成检索",
                  kind="multiline",
                  placeholder="例如：本次展示的是 ReachyStudio，一套让大模型控制桌面机器人的软件……"),
        ),
    ),
)


def layout() -> list[dict[str, Any]]:
    return [
        {
            "id": card.id, "title": card.title, "subtitle": card.subtitle,
            "note": card.note, "test": card.test, "test_label": card.test_label,
            "fields": [
                {
                    "key": f.key, "label": f.label, "note": f.note, "kind": f.kind,
                    "options": [{"value": v, "label": l} for v, l in f.options],
                    "placeholder": f.placeholder,
                }
                for f in card.fields
            ],
        }
        for card in CARDS
    ]


def known_keys() -> set[str]:
    return {f.key for card in CARDS for f in card.fields}
