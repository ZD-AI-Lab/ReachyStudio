# ReachyStudio

**简体中文** · [English](README_EN.md)

**用中文和 Reachy Mini 对话，在一个 Web 控制台里配置它的声音、视觉和动作。**

A local-first web console for Reachy Mini Wireless with Chinese voice interaction, vision, expressive motion and MCP. Tested on NVIDIA DGX Spark.

[实机视频](#实机视频) · [系统架构](#平台系统架构) · [快速开始](#快速开始) · [环境检测](#环境检测) · [有线连接](#机器人连接推荐网线) · [真机测试](docs/HARDWARE_TEST.md) · [实测性能](#实测性能) · [在线项目介绍](https://icon.zhiding.cn/special/ai/robot/index.html)

ReachyStudio 由[至顶 AI 实验室](https://www.zhiding.cn/zd-ai-lab/)开发，面向 Reachy Mini Wireless。你可以让机器人讲解展品、回答追问、看一眼手里的物品，或通过 MCP 把自己的 Agent 接到机器人上。语音、对话和视觉服务可分别选择本地或云端。

## 实机视频

**小智还记得我喜欢什么颜色吗？ · 00:56**

两段视频均可在 GitHub 页面内播放。若没有声音，点击播放器的扬声器图标取消静音。

“我最喜欢黑色，请你帮我记住。”几轮对话后，我问小智该买什么颜色的杯子。它推荐了黑色，还解释了理由。最有意思的是，跳完一段舞，它又主动聊回了那只杯子。

https://github.com/user-attachments/assets/fe537622-b820-4c16-b017-38acee879520

[下载 56 秒精剪版 · MP4 · 31 MB](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-demo-56s.mp4)

精剪版缩短了部分等待。想看唤醒、唱歌和拍照问答，可以接着看[综合介绍](#项目介绍与展示)。两段视频均为实机录制，画外提问和插话已重新配音，机器人回答保留现场原声。

## 选择使用方式

| 想先做什么 | 从这里开始 |
|---|---|
| 先看控制台 | 选择 [demo](#快速开始)，无需机器人、模型、GPU 或 API Key |
| 用豆包语音和火山方舟对话 | 选择 [cloud](docs/CLOUD.md)，准备机器人和自己的服务凭据 |
| 在 Linux 主机上运行全本地模型 | 选择 [local](docs/DEPLOYMENT.md#本地模型)，准备 sherpa-onnx、Ollama 和 CosyVoice |
| 让已有的 Agent 操作机器人 | [配置 MCP](#mcp)，复用机器人的语音、视觉和动作工具 |

**DGX Spark 真机记录**　使用 Qwen3.8 27B Q4，24 轮固定中文合成语音输入均成功向真机 SDK 提交了回复音频。首轮耗时 6.876 秒，其余 23 轮中位数为 **3.512 秒**。计时从开始识别整段语音到提交首段音频，未测量真人说完话到扬声器出声的时间。[查看测试方法和逐轮数据](docs/HARDWARE_TEST.md)

## 项目介绍与展示

### 认识小智和至顶 AI 实验室 · 02:16

从一句“小智同学”开始，听它介绍自己和实验室。**01:10** 请它唱歌，**01:27** 叫停，**01:44** 请它看看镜头前有什么。录制时项目还叫 ReachyClaw Bridge，现已更名为 ReachyStudio。

https://github.com/user-attachments/assets/660ad97f-8e24-44dd-b651-9138b89833c9

[下载综合介绍 · MP4 · 68 MB](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-111-1080p.mp4) · [中文字幕 SRT](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-111-1080p.srt)

### 从对话到真实动作

把一段展品介绍填入“小智同学”的知识设置，先问“这个展品有什么用”，再追问“可以举个例子吗”。它会结合本次会话和你提供的资料回答。想让它看实物时，把物品放在镜头前，请它拍照描述。

你可以修改默认的人设、提示词和知识。语音交互支持唤醒、连续追问、插话打断和听声转向。调试时，打开“快速演示”就能分别测试点头、摆天线、语音合成和拍照。

![ReachyStudio 快速演示页，包含动作、情绪、说话与拍照控件](docs/images/console-demo.png)

*截图来自独立的[仅配置环境](docs/images/README.md)。连接真机后才能执行动作、拍照和播放语音。*

<!-- 在此插入插话与恢复视频。 -->

### 按场景组合云端与本地组件

混合部署时，可以让 sherpa-onnx 在本地识别语音，交给方舟生成回答，再用本地的 CosyVoice 合成声音。切换对话模型时，原有的人设、讲解资料与动作规则仍可继续使用。

| 环节 | 云端选项 | 本地选项 |
|---|---|---|
| 语音识别 | 豆包 ASR | sherpa-onnx 两阶段识别 |
| 对话 | 方舟或 OpenAI 兼容接口 | Ollama 或自建兼容接口 |
| 看图理解 | 方舟视觉模型 | 支持图像的 Ollama 模型 |
| 语音合成 | 豆包 TTS | CosyVoice，可选 Piper 备选 |

<details>
<summary>查看豆包语音配置页面</summary>

![ReachyStudio 基础设置中的豆包 TTS 配置，凭据为空](docs/images/console-config.png)

请填写自己账户的凭据、模型和音色。控制台的本地模型管理按钮使用配置中的 Ollama 模型名称，外部 llama-server 需单独管理。

</details>

<!-- 在此插入保留局域网、断开互联网后的全本地演示。 -->

### 歌曲与音色

**初始曲库为空。** 在 Web 控制台打开「歌曲」，选择原创或已获授权的音频文件，填写曲名，选择「歌曲」类别、情绪和当前音色，点击「上传」。控制台会通过 FFmpeg 转码并统一响度。连接机器人后，可以点「试听」，也可以说“给我唱首歌”。

**想让机器人用你的声音唱歌？** 上传前，可用外部 AI 歌声转换工具，以自己的录音为参考，把歌曲的人声转换成自己的音色，再与伴奏混合并上传成品。机器人会配合动作播放这段录音。控制台中的音色选择只负责筛选曲目，不会自动改变歌声。

「音色」页默认使用合成服务的内置音色。需要自定义时，可上传本人或已获授权的参考录音及准确文本，用于本地语音合成。[查看上传步骤和素材说明](MEDIA.md)

<details>
<summary>查看歌曲库与音色设置</summary>

*截图展示上传歌曲后的效果，演示曲目不随项目分发。*

![ReachyStudio 歌曲库与音色归属](docs/images/console-music.png)

![参考录音与文本上传控件](docs/images/console-voices.png)

</details>

<!-- 在此插入经授权的歌曲与动作片段。 -->

## 平台系统架构

在 Web 控制台点击“点头”，或让外部 Agent 通过 [MCP](#mcp) 请求小智点头，两个入口使用同一套动作控制。Agent 只需指定动作，ReachyStudio 负责协调执行顺序，再通过 SDK 将动作交给机器人。

![ReachyStudio 平台系统架构图。MCP 服务与 Web 控制台共享能力接口，平台按需调用语音、视觉、对话等组件，并协调动作和连接恢复。](docs/images/architecture.png)

以“看看我手里是什么”为例，语音识别先把问题转成文字。对话模型请求拍照后，视觉模型分析这一帧画面，语音合成再把回答读出来。各环节可以分别使用[云端或本地组件](#按场景组合云端与本地组件)。

如果机器人正在播放待机动画，点头请求会优先执行。需要安全复位时，复位动作优先级最高。图中的动作仲裁只协调运动请求，音频和图像有各自的传输路径。

## 至顶 AI 实验室

至顶 AI 实验室是至顶科技旗下的 AI 评测与应用实践团队。我们通过实际部署和使用，记录 AI 模型、工具与算力硬件在真实场景中的表现、使用方法和能力边界。[了解实验室与更多评测](https://www.zhiding.cn/zd-ai-lab/)

## 支持范围

| 环境 | 状态 |
|---|---|
| Linux / DGX Spark / GB10 ARM64 | 完成独立安装与短时[真机测试](docs/HARDWARE_TEST.md) |
| 其他 Linux / NVIDIA GPU | 未逐机验证，尤其要检查 CUDA、PyTorch 和 GStreamer 插件 |
| macOS Apple Silicon | 保留兼容实现；早期云端链路曾验证，本次发布未在 Mac 回归 |
| macOS 全本地 / Intel | 实验性，不承诺可直接部署 |

Python 3.12，SDK 固定为 `reachy-mini==1.10.0`。实测 daemon 1.8.4 时出现版本差异警告，其他版本组合需要另行验证。机器人与主机通过局域网通信，建议使用网线以减少音视频抖动。

## 机器人连接（推荐网线）

**正式展示、长时间语音互动和延迟测量推荐有线连接。** 过去在本项目现场的 Wi-Fi 测试中出现过明显延迟、抖动与丢包，可能表现为声音断续、识别漏字或动作反应慢；这不代表所有无线网络都会有相同表现。

Reachy Mini **Wireless** 需要机器人端的 **USB-C 转以太网适配器 + 网线**；普通 USB-C 数据线不是本项目的网络控制连接方式。不要与 Lite 版的连接方式混淆。[官方连接排查说明](https://huggingface.co/docs/reachy_mini/troubleshooting)

最省事的方式是让主机与机器人接入同一路由器/交换机所在的有线局域网，由路由器分配地址，然后在控制台填写机器人的有线 IP。没有路由器时，可以用独立网卡进行点对点直连：

```text
主机独立以太网口 ← 网线 → USB-C 转以太网适配器 ← Reachy Mini Wireless
```

| 直连示例 | 主机 | 机器人 |
|---|---|---|
| IPv4 地址 | 192.168.50.10 | 192.168.50.20 |
| 前缀 / 子网掩码 | /24 / 255.255.255.0 | /24 / 255.255.255.0 |
| 默认网关与 DNS | 留空 | 留空 |

这些只是示例地址，需选用与现有网络、VPN 不冲突的网段。**只修改专用于机器人的网卡，不改主机正在上网的连接；直连网卡不设置默认网关**，以免抢走原有上网路由。机器人有线接口也要配置，不能假定它出厂已经有上述 IP。

接好后将控制台的机器人地址改为 `192.168.50.20`，daemon 端口一般为 `8000`。先确认有线 REST/SSH 可访问，再考虑关闭机器人的 Wi-Fi，避免 WebRTC 音视频仍选择无线链路。不要在仅靠 Wi-Fi 连接时直接关闭无线。检查音视频流量确实经过网线，不能只看控制请求延迟。

Linux / macOS 的设置步骤、机器人侧配置及恢复方法见[机器人有线连接说明](docs/ROBOT_CONNECTION.md)。

## 环境检测

先决定要运行哪一部分。**只想看看 Web 控制台，选 demo 即可，无需机器人、GPU、模型或 API Key。** 在 GitHub 选择 **Code → Download ZIP** 并解压，或克隆仓库。进入包含 `pyproject.toml` 的目录。

| 使用方式 | 需要提前准备 | 检测范围 |
|---|---|---|
| 演示控制台 `demo` | Python 3.12、[uv](https://docs.astral.sh/uv/getting-started/installation/)、浏览器和[系统依赖](#快速开始) | 应用依赖、SDK、歌曲与音色索引。FFmpeg 用于上传转码 |
| 豆包云端 `cloud` | 另需 Reachy Mini Wireless、局域网、媒体插件、外网及自己的豆包语音和方舟凭据 | 检查 ASR、TTS、对话、视觉的配置是否齐全，不发请求验证密钥 |
| 全本地 `local` | 另需机器人、媒体插件、中文 ASR 权重、Ollama 模型、CosyVoice 服务。本仓库的 GPU 容器以 GB10 为基线 | 检查 ASR 文件、本机模型和视觉能力、合成服务、CUDA 及有无备选服务 |

只打开配置页面也要能安装 SDK。真机音视频额外要求 GStreamer 的 `webrtcsrc` 插件。模型权重和 Docker 镜像需要单独下载，显存、内存和磁盘需求随模型、上下文、容器变化。[本机实测数据](docs/BENCHMARKS.md)可用于选型。

## 快速开始

### 1. 安装应用并检查基础环境

**Ubuntu 24.04 首次安装，即使只运行 demo，也请先执行下面两条命令。** 控制台依赖 Reachy Mini SDK，安装 Python 包时需要系统媒体库和编译工具。其他发行版请按[系统依赖说明](docs/DEPLOYMENT.md#主机与媒体依赖)安装对应软件包。

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1 libportaudio2 \
  build-essential pkg-config python3-dev libcairo2-dev libgirepository1.0-dev libglib2.0-dev \
  gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  gstreamer1.0-nice
```

安装完成后，在包含 `pyproject.toml` 的项目根目录创建 Python 环境。

```bash
uv venv --python 3.12
uv pip install -e .
.venv/bin/python scripts/check_env.py
```

Linux ARM64 复现本次测试可选用[锁定依赖](docs/DEPLOYMENT.md#arm64-依赖复现)。如安装失败，先检查 Python 版本、编译依赖及软件源。检测脚本缺依赖时会提示安装方法。

### 2. 三种配置选一种

```bash
# 首次使用只执行一条，默认推荐先看演示
.venv/bin/python scripts/init_config.py --profile demo
# .venv/bin/python scripts/init_config.py --profile cloud
# .venv/bin/python scripts/init_config.py --profile local

.venv/bin/reachystudio web --config-only
```

打开 <http://127.0.0.1:8765>。演示使用占位服务，可以查看设置和素材。仅配置模式不连接机器人。**只想预览的用户可以停在这里。** 真机用户在此填写机器人有线地址、模型和服务参数，保存后按 Ctrl+C 退出配置进程。

为兼容已有脚本，命令行入口同时支持 `reachystudio` 和 `reachy-claw`。初始化会在当前项目建立私有工作库 `reachy-claw.db`，保留人设、知识、交互参数和默认音色设置，拒绝覆盖已有文件。想换方案时可在控制台改配置，也可另建库，例如 `scripts/init_config.py --profile local --db local.db`（使用上述虚拟环境的 Python 运行）。此后检测、配置页及真机启动都要指定同一个 `--db local.db`。

### 3. 检测服务，再连接机器人

```bash
# 按已选择的方案运行一条。去掉 --robot 就不访问机器人
.venv/bin/python scripts/check_env.py --profile cloud --db reachy-claw.db --robot
# .venv/bin/python scripts/check_env.py --profile local --db reachy-claw.db --robot
```

- `PASS` 表示该项通过。`WARN` 提示可选能力或性能限制。`FAIL` 会说明缺少什么，退出码为 1。解决后重新检测，全部必需项通过时返回 0。
- 缺省不读工作库，只检查公开模板。云端模板的凭据为空，未配置时会报告缺项。检测不会打印 Key、发送云端请求、加载模型或操作机器人。全本地检测只查询本机服务元数据。加 `--robot` 才会查询配置的局域网 daemon 状态。
- 这三组检查针对随包方案。自定义混合方案需按所选服务单独核验。检测不验证计费权限、模型实际回答、音视频质量或动作安全。

确认机器人周围有足够活动空间，且没有其他控制进程占用它，再运行：

```bash
.venv/bin/reachystudio web --db reachy-claw.db
```

首先在现场测试收音、合成、动作和视觉，再开启唤醒。遇到问题可运行 `.venv/bin/reachystudio doctor --offline` 检查 SDK、媒体环境与进程冲突。更多排查方法见[部署与验收清单](docs/DEPLOYMENT.md)。

### 推荐云端：豆包

在配置页分别填写：

| 能力 | 配置 |
|---|---|
| ASR | 豆包；填语音识别 API Key，默认资源 `volc.seedasr.sauc.duration` |
| TTS | 豆包；填语音合成 API Key，公共音色与 `seed-tts-2.0` |
| 对话 | 豆包/方舟；填方舟 API Key 和账户已开通的模型 ID |
| 视觉 | 豆包；填方舟 API Key 和支持图像输入的模型 ID |

语音控制台凭据与方舟凭据分别配置，不能假定同一个 Key 通用。新版语音鉴权优先用 API Key；旧版 App ID + Access Token 是另一套方式。默认音色为公开音色；克隆音色需用户自行开通，不能沿用作者账户的声音 ID。示例模型名来自开发配置，可能变更，必须按自己账户可用列表调整。

详见[豆包配置](docs/CLOUD.md)。本项目推荐豆包是因为已实现相应接入，不附带服务额度或可用性保证。

### 全本地

选择 local 后，仍需准备 ASR 模型、Ollama 对话/视觉模型和 CosyVoice 服务。权重不随仓库分发；部署步骤见[本地部署](docs/DEPLOYMENT.md)。只把对话模型切为 Ollama 不代表完全离线。完成下载后，禁用所有云端备选再进行断网实机验收。

### MCP

复制 `.mcp.json.example` 为 `.mcp.json`，填写当前安装目录的绝对路径及机器人地址。外部客户端使用 `reachystudio serve --db /absolute/path/reachy-claw.db`。内置控制台与 MCP 服务不要分别占用同一机器人；可用 `reachystudio serve --console` 在一个进程中提供两者。

## 实测性能

DGX Spark GB10，Ubuntu 24.04 ARM64，Ollama 0.33.0，8192 上下文，单用户。两组各完成 20 次预热后短问答。**优先推荐 Q4 作为这台设备的对话起点。** 下表测试了本机安装的具体模型包，推理后端的优化也影响结果。

| 指标 | Qwen3.8 27B Q4_K_M | Qwen3.8 27B Q8_0 |
|---|---:|---:|
| 首段非空文字 p50 / 样本 p95 | 235 / 291 ms | 277 / 354 ms |
| 生成速度中位数 | 22.70 token/s | 8.26 token/s |
| Ollama 报告的模型驻留量 | 16.24 GiB | 26.51 GiB |
| 从文字提问到模拟播放器收到首段回答音频 | 4.91–9.31 s | 9.64–10.53 s |

最后一行每组仅 3 次，包含人设、生成、分句、CosyVoice 情绪合成及播放缓冲。它不含真人说话、麦克风识别、网络传输到机器人或扬声器出声。首段文字时间不能用作机器人开口延迟。

**有线真机测试**　使用 Q4 和 12 段固定中文合成语音，跑了两组共 24 轮。每轮都成功向真机 SDK 提交了回复音频。从开始识别整段语音到提交首段音频，首轮 6.876 秒，其余 23 轮中位数 **3.512 秒**，P95 为 **7.471 秒**。这项计时不含真人收音、断句及扬声器实际出声。两组故事追问都未命中预期关键词。详见[真机测试与逐轮数据](docs/HARDWARE_TEST.md)。

[详细性能数据、测试语句与复现方法](docs/BENCHMARKS.md) · [发布验证记录](docs/VALIDATION.md) · [与现用版本的差异](docs/COMPARISON.md)

开发者可在独立测试目录运行软件测试。建议避免使用已存入个人凭据的工作目录。

```bash
uv pip install -e '.[dev]'
.venv/bin/python -m pytest tests/unit tests/adversarial -q
```

## 能力边界

视觉为拍照理解，可能识别错误；当前上下文是会话内上下文，跨会话长期记忆、持续视频理解与主动提醒不属于已交付功能。插话和唤醒受噪声、回声及识别效果影响。CosyVoice 长回答采用音频准备缓冲，首句可能等待较久。自检与自动重连不能修复所有硬件或网络故障。

## 数据与发布

示例库含“小智同学”的人设和实验室介绍。曲库和自定义音色库初始均为空。动作规则随源码提供。录制演示可参考[拍摄清单](docs/VIDEO_PLAN.md)。

**默认不保存对话原文。** 控制台「对话 · 细节参数」中的「保存对话原文」控制本机运行库。关闭时只记字数、耗时和服务信息，开启后会保存问答明文。更改从下一次写入生效，关闭不会删除已有记录。实时对话仍会显示在控制台。使用云端服务时，音频、文字或照片会按所选功能发送给服务商。

配置库和运行库的文件权限为 `0600`。配置库含本机凭据，请勿分享。公开种子库仅使用 `examples/reachy-claw.example.db`。可运行 `.venv/bin/python scripts/package_release.py` 将 Git 索引内的文件打包，运行文件和虚拟环境不进入压缩包。详见[安全与数据说明](SECURITY.md)、[素材说明](MEDIA.md)和[第三方说明](THIRD_PARTY_NOTICES.md)。

源码采用 MIT 许可证；歌曲、声音录音和第三方模型不自动适用源码许可。公开发布前须核实这些素材的再分发权限，不能仅凭“由 AI 生成或翻唱”认定可自由分发。
