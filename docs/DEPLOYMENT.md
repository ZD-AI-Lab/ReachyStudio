# Linux 部署

机器人网线连接、直连 IP、路由和媒体链路检查见 [ROBOT_CONNECTION.md](ROBOT_CONNECTION.md)。先选 [README 的三种运行方式](../README.md#环境检测) 之一。云端用户可直接使用[豆包配置](CLOUD.md)，无需安装下面的 GPU 推理服务。

## 主机与媒体依赖

开发环境为 DGX Spark / GB10 ARM64，Python 3.12。其他架构不要直接拷贝 ARM64 二进制。

Ubuntu 可先准备系统媒体依赖：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1 libportaudio2 \
  build-essential pkg-config python3-dev libcairo2-dev libgirepository1.0-dev libglib2.0-dev \
  gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  gstreamer1.0-nice
```

安装上面的系统依赖后按 [快速开始](../README.md#快速开始) 创建 Python 虚拟环境、安装应用、初始化一种配置并保存设置。开发机使用 Ubuntu 24.04 ARM64，其他发行版的系统包名称可能不同。

标准插件包不一定带 SDK 所需的 Rust `webrtcsrc`。代码会在 `~/gst-plugins-rs/gstreamer-1.0` 及标准安装位置寻找 `libgstrswebrtc.so`。使用与主机架构、GStreamer ABI 兼容的 gst-plugins-rs 构建；当前 ARM64 环境曾使用机器人 `/opt/gst-plugins-rs` 下的插件。自行复制前先核对目录与动态库依赖，不要对 x86_64 使用机器人 ARM64 的库。

```bash
.venv/bin/reachystudio doctor --offline
```

这里的 `--offline` 只跳过机器人探测。还需按所选服务运行 `scripts/check_env.py`。配置页退出后再检查，避免把它计作另一个 ReachyStudio。已有应用占用机器人时，先确认可以安全退出再启动新的 ReachyStudio。真机连接后验证动作、收音、喇叭与摄像头；仅 daemon 能连上不代表媒体链路可用。

## 本地模型

先安装 ReachyStudio 并用 `--profile local` 初始化。该配置保留当前机器的人设、动作及推理参数，但使用通用路径和空凭据，不包含作者的代理/模型网关。

### CPU ASR

两套基础模型合计下载约 475 MB，不含可选标点模型。以下下载命令使用与本机权重对应的固定版本。第一次部署在项目根目录执行，已有模型时先核对，不要覆盖自己的文件。如果没有 `.venv/bin/hf`，先用 `uv pip install huggingface-hub` 安装下载工具。

```bash
.venv/bin/hf download csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en \
  encoder.int8.onnx decoder.int8.onnx tokens.txt \
  --revision 8e40c43232a1c5c66c82111efc5820d3accca11b \
  --local-dir "$HOME/asr-models/streaming-paraformer"
.venv/bin/hf download csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09 \
  model.int8.onnx tokens.txt \
  --revision 355f4d4884d8afd08aef04b9007a8556d7b463b2 \
  --local-dir "$HOME/asr-models/sensevoice-2025"
```

也可从 [sherpa-onnx 官方发布](https://github.com/k2-fsa/sherpa-onnx/releases)下载兼容的中文流式 Paraformer 与 SenseVoice int8 模型，分别解压至：

- `~/asr-models/streaming-paraformer/`：`encoder*.onnx`、`decoder*.onnx`、`tokens.txt`。
- `~/asr-models/sensevoice-2025/`：`model.int8.onnx`、`tokens.txt`。
- 可选 `~/asr-models/punct-ct-transformer/`：`model*.onnx` 标点模型。

也可在控制台明确填写 `audio.sherpa_model`、`audio.sherpa_refine_model` 和 `audio.sherpa_punct_model`。标点不使用时填 `off`。模型包命名会变化，检查实际内容而不是只照目录名创建空文件夹。

### Ollama

安装 [Ollama](https://ollama.com/download/linux)，下载需要的对话模型；视觉必须选择支持图像的模型。示例中保留开发配置的模型名，若当前仓库没有该名称，换成自己已下载的模型，并在控制台同步修改 `agent.ollama_model` 与 `model.ollama_model`。

```bash
ollama list
curl --fail http://127.0.0.1:11434/api/tags
```

ReachyStudio 使用 OpenAI 兼容地址 `http://localhost:11434/v1`。无需云端 Key。模型首次加载与预热后的耗时分别记录。

### CosyVoice

当前 Dockerfile 需要支持 BuildKit 的 Docker，面向 CUDA 13 / GB10，不是适用于所有显卡的通用镜像。构建需要网络、大量磁盘以及匹配的 NVIDIA Container Toolkit。先按上游说明获取代码与模型：

```bash
mkdir -p "$HOME/tts/models"
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git "$HOME/tts/CosyVoice"
git -C "$HOME/tts/CosyVoice" checkout --detach 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git -C "$HOME/tts/CosyVoice" submodule update --init --recursive
cp deploy/cosyvoice_service.py "$HOME/tts/cosyvoice_service.py"
docker build -t reachy-cosyvoice -f deploy/cosyvoice.Dockerfile .
```

确认 [CosyVoice 3 权重](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) 的许可并获取对应版本。下载量约 9.7 GB（本机模型目录约 9.1 GiB），镜像、缓存和 Ollama 模型另计。

```bash
.venv/bin/hf download FunAudioLLM/Fun-CosyVoice3-0.5B-2512 \
  --revision 29e01c4e8d000f4bcd70751be16fa94bf3d85a18 \
  --local-dir "$HOME/tts/models/Fun-CosyVoice3-0.5B"
```

上面的 Git 提交固定服务依赖的 CosyVoice 代码，hf 命令固定权重。已比对主要权重及子目录中的分词文件。本机原有目录与该版本的 README 和仓库属性文件有差异，且少一个根目录 config.json，未宣称整个目录逐文件相同。接下来启动服务。

```bash
docker run --name cv-build --gpus all -d \
  -p 127.0.0.1:8020:8020 -v "$HOME/tts:/tts" \
  -v "$PWD/voices:/tts/voices:ro" reachy-cosyvoice

docker exec --workdir /tts cv-build /venv/bin/uvicorn \
  cosyvoice_service:app --host 0.0.0.0 --port 8020
```

在项目根目录执行。这里将 ReachyStudio 的声音目录只读挂载给容器，后续从控制台上传的文件可直接用于登记。如果调整 `voice.directory`，要同步修改左侧宿主机目录，右侧和 `voice.service_directory` 保持一致。新设备上先确认没有同名容器。

第二条在前台运行，另开终端检查 `curl --fail http://127.0.0.1:8020/healthz`。默认参考录音来自上游 `CosyVoice/asset/zero_shot_prompt.wav`，也可设置 `COSYVOICE_REFERENCE` 和相应 `COSYVOICE_REFERENCE_TEXT`。自定义音色库初始为空。需要克隆音色时，请在「音色」页上传自己或已获授权的录音及准确文本。

普通 Python 依赖默认从 PyPI 下载。可在构建命令中添加 `--build-arg COSYVOICE_INDEX_URL=https://mirrors.aliyun.com/pypi/simple` 指定可达的镜像。PyTorch、TorchCodec 仍需访问 CUDA 13 软件源。若容器下载超时，检查构建网络的 DNS、代理和外网访问。仅在可信的 Linux 构建机上，按需给本次 `docker build` 增加 `--network host`。运行合成服务时仍按上面的回环端口映射启动。

新安装先使用 PyTorch 路径，不要求 TensorRT 引擎。可选加速源码 `deploy/build_cosyvoice_trt.py` 仅供匹配环境离线构建，引擎文件不能跨 GPU/版本直接复用。本次在 GB10 上从 Dockerfile 构建后已通过单句 GPU 合成，见[容器实际依赖版本](cosyvoice-runtime.json)。该清单用于排查版本差异，构建时部分依赖仍会随时间变化。

### CPU 语音备选

可选安装 `uv pip install -e '.[local-tts]'`，另下载具有使用权限的 Piper `.onnx` 与配套 `.onnx.json` 到 `~/tts-voices`，然后配置 `audio.tts_fallback=piper`。默认不启用未安装的备选。macOS 的 `local-asr` extra 仅适用于 Apple Silicon，不要在 Linux 安装 MLX。

## 常驻与访问

将项目放在 `~/ReachyStudio`，或修改 service 模板中的两处路径，再安装用户服务：

```bash
# 首次部署前确认没有在用的同名服务
mkdir -p ~/.config/systemd/user
cp deploy/reachy-claw-console.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now reachy-claw-console.service
```

控制台默认只绑定 `127.0.0.1`。需要远程访问时优先 SSH 转发。控制台可改配置、访问摄像头及控制实体动作，当前没有完整的多用户鉴权，不能直接暴露公网。GPU 服务的控制台启动/停止按钮依赖 `reachy-cosyvoice.service`；手工运行服务仍可合成，尚未安装用户单元时该管理按钮不可用。

## 检测结果怎么处理

| 报告项 | 如何处理 |
|---|---|
| 应用及依赖 | 在项目根目录用 Python 3.12 的虚拟环境重新安装，运行 `uv pip check` |
| 配置数据库 | 检查 `--db` 指向已初始化的私有工作库，避免将控制台指向公开种子库 |
| 机器人控制权独占 | 退出仅配置页面。若仍有现用 ReachyStudio，先协调设备使用时间 |
| GStreamer | 检查 `webrtcsrc` 及其动态库，插件首次扫描超时可再试 |
| 豆包或方舟 | 先通过 `web --config-only` 填写凭据。云端权限和额度需另行验证 |
| ASR | 检查目录层级、文件名、模型格式与 tokens.txt。检测不会加载权重 |
| Ollama | 确认两个模型 ID 与本机已下载标签一致。本脚本要求 /api/show 返回 completion 或 vision 能力 |
| CosyVoice | 手动启动后核对 /healthz 的 ok 和 cuda 字段，或先安装用户单元再通过 Web 启动 |
| 机器人 daemon | 检查路由、端口及机器人电源，检测限私有 IPv4 或 reachy-mini.local，未通过时按连接文档排查 |

`check_env.py` 采用只读方式打开指定数据库，不创建、升级或覆盖它。只有 local 模式会通过本机 HTTP 查询 Ollama 模型元数据和合成健康状态，不跟随重定向。自定义远程服务和混合方案需单独核对。不会自动安装软件、修改网络或启动/停止服务。

## 用户端验收

1. 干净环境安装，初始化数据库，配置页能打开；API Key 初始为空。
2. 填自己的机器人地址与服务，依次测试动作、ASR、TTS、对话、视觉。
3. 确认初始曲库为空。上传一首原创或已获授权的歌曲，验证试听、按音色筛选和删除。
4. 验证唤醒、多人噪声下插话、长回答连续播放和会话退出重开。
5. 全本地模式禁用云端备选；下载完成后断开互联网，保留机器人局域网连接再试。
6. 分别记录冷启动、热启动、默认/克隆音色以及模型并发时的等待和失败。

本次发布检查的实际覆盖见 VALIDATION.md；未执行项不能当作通过。

控制台只管理默认本机 CosyVoice 单元。地址留空或填 `http://127.0.0.1:8020` 均可。填写其他地址时仍能请求合成，管理按钮会禁用。前台手动运行的服务也不能从网页直接停止。

安装 CosyVoice 用户管理单元：`cp deploy/reachy-cosyvoice.service ~/.config/systemd/user/` 后执行 `systemctl --user daemon-reload`。该单元使用上述 `cv-build` 容器和 `/tts` 布局，按需启动，不设置 enable。切换到 systemd 前先停止前台合成进程，避免重复服务。

## ARM64 依赖复现

`deploy/locked-linux-arm64.txt` 是本次独立安装实际解析出的 Python 包版本，适用于 Python 3.12 / Linux ARM64；不是 macOS 锁文件，也不锁定系统库和 GPU 容器。

```bash
uv venv --python 3.12
uv pip install -r deploy/locked-linux-arm64.txt
uv pip install --no-deps -e .
```

若需从 ARM64 机器人获取 Rust 插件，可在确认架构一致后使用：

```bash
mkdir -p "$HOME/gst-plugins-rs"
scp -r pollen@ROBOT_ADDRESS:/opt/gst-plugins-rs/lib/aarch64-linux-gnu/gstreamer-1.0 "$HOME/gst-plugins-rs/"
```

`ROBOT_ADDRESS` 必须替换为自己的机器人地址。执行 `doctor --offline` 检查插件是否加载，而不是只检查文件存在。

## ASR 模型来源与校验

开发机器实际下载的流式模型为 [Paraformer 中英双语版](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-paraformer-bilingual-zh-en/tree/8e40c43232a1c5c66c82111efc5820d3accca11b)。所需文件为 encoder.int8.onnx、decoder.int8.onnx、tokens.txt。
[离线模型](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/tree/355f4d4884d8afd08aef04b9007a8556d7b463b2)的本机 README 和 ONNX 元数据指向 ASLP-lab/WSYue-ASR 的 SenseVoice 变体；兼容 ONNX 包可参考 [sherpa 的 SenseVoice 预训练说明](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)。不要直接把原始 PyTorch 权重放进 ONNX 目录。

`docs/asr-model-manifest.json` 记录开发机器实际使用的两阶段 ASR 文件大小及 SHA-256。它用于核对是否复现了相同权重；使用其他兼容版本时应重新验证识别效果，不能沿用旧测量结论。
