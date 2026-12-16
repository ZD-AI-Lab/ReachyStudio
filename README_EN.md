# ReachyStudio

[简体中文](README.md) · **English**

**Talk to Reachy Mini in Chinese. Configure its voice, vision and gestures in one web console.**

[Watch the demos](#live-demos) · [Architecture](#architecture) · [Quick start](#quick-start) · [Requirements](#requirements) · [Ethernet setup](#connecting-the-robot) · [Benchmarks](#benchmarks) · [Project page](https://icon.zhiding.cn/special/ai/robot/index.html)

Built by [ZD AI Lab](https://www.zhiding.cn/zd-ai-lab/) for **Reachy Mini Wireless**, ReachyStudio lets you introduce an exhibit, answer follow-up questions, describe an object held up to the camera or connect your own agent via MCP. Choose local or cloud services independently for speech recognition, conversation, vision and speech synthesis.

The console, demos and linked project guides are in Chinese. This guide includes the Chinese labels for key controls.

## Live demos

### Does Xiaozhi remember my favorite color? · 00:56

“Black is my favorite color. Please remember that.” A few turns later, I ask Xiaozhi what color mug I should buy. It recommends black and explains why. After a dance, it picks up the conversation about the mug again.

https://github.com/user-attachments/assets/fe537622-b820-4c16-b017-38acee879520

[Download the short demo · MP4 · 31 MB](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-demo-56s.mp4)

Both videos play on GitHub. Use the speaker icon to unmute. We dubbed the off-camera questions and interruptions for privacy and kept the robot's original audio. The short edit trims some waiting time. The [full demo](#full-demo) also covers wake words, music and visual questions.

## Choose a setup

| Goal | Start here |
|---|---|
| Explore the console | [Demo](#quick-start) works without a robot, GPU, models or API keys. |
| Use Doubao speech and Volcengine Ark | [Cloud](#cloud-setup-with-doubao) requires a robot and your own service credentials. |
| Run the models locally on Linux | [Local](#local-setup) uses sherpa-onnx, Ollama and CosyVoice. |
| Connect an existing agent | [MCP](#mcp) exposes speech, vision and motion tools. |

**On a wired robot with NVIDIA DGX Spark**, the SDK accepted reply audio in all 24 trials using Qwen3.8 27B Q4 and synthesized Mandarin input. The first trial took 6.876 seconds. The median for the other 23 was **3.512 seconds**, measured from the start of recognition on a complete clip to submission of the first audio chunk. This excludes microphone capture and physical speaker output. [Test procedure and individual results](docs/HARDWARE_TEST.md)

## Feature tour

### Full demo

**Meet Xiaozhi and ZD AI Lab · 02:16**

Say “小智同学” (Xiǎozhì tóngxué) to wake the robot. Listen to it introduce itself and the lab, then skip to **01:10** for a song, **01:27** for an interruption and **01:44** for a question about the camera view. At the time of filming, ReachyStudio was called ReachyClaw Bridge.

https://github.com/user-attachments/assets/660ad97f-8e24-44dd-b651-9138b89833c9

[Download the full demo · MP4 · 68 MB](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-111-1080p.mp4) · [Chinese subtitles · SRT](https://github.com/ZD-AI-Lab/ReachyStudio/releases/download/v1.0.0/ReachyStudio-111-1080p.srt)

### Try a conversation

Add a short description of an exhibit to Xiaozhi's knowledge settings. Ask “这个展品有什么用？” (What does this exhibit do?), then “可以举个例子吗？” (Can you give me an example?). The robot uses the material you supplied and the current conversation. For a visual question, hold an object in view and ask the robot to take a photo and describe it.

You can edit the persona, prompts and reference material. Xiaozhi supports wake words, follow-up questions, interruptions and turning toward a speaker. In **快速演示** (Quick demo), try a nod, an antenna movement, speech synthesis or a snapshot separately.

![Quick demo controls for gestures, emotions, speech and photos](docs/images/console-demo.png)

*Screenshots come from a separate [configuration-only instance](docs/images/README.md). Moving, taking photos and playing audio on the robot require a live connection.*

### Mix local and cloud services

For example, recognize speech locally with sherpa-onnx, generate the answer with Ark and speak it with local CosyVoice. Switching conversation models preserves the persona, reference material and motion rules.

| Stage | Cloud | Local |
|---|---|---|
| Speech recognition (ASR) | Doubao ASR | Two-pass sherpa-onnx |
| Conversation | Ark or an OpenAI-compatible API | Ollama or a self-hosted compatible endpoint |
| Image understanding | Ark vision model | Vision-capable Ollama model |
| Speech synthesis (TTS) | Doubao TTS | CosyVoice with optional Piper fallback |

<details>
<summary>Doubao speech settings</summary>

![Doubao TTS settings with empty credentials](docs/images/console-config.png)

Supply credentials, model IDs and voice IDs from your account. The local model controls use the configured Ollama model name. Manage external `llama-server` processes separately.

</details>

### Music and voices

**The song library starts empty.** Open **歌曲** (Songs) in the web console. Choose an original or authorized recording, enter a title, select the song category, mood and current voice, then click **上传** (Upload). FFmpeg transcodes the file and normalizes loudness. With the robot connected, click **试听** (Preview) or say “给我唱首歌” (Sing me a song).

**Want the robot to sing in your voice?** Before uploading, you can use an external AI singing voice conversion tool with a recording of your own voice. Convert the vocal track, mix it with the accompaniment and upload the finished recording. The robot plays it back with gestures. The voice selector filters songs and leaves the recorded vocals unchanged.

Local speech synthesis uses the service’s default voice. To customize it, upload your own or an authorized reference clip and an accurate transcript under **音色** (Voices). [Media and upload guide](MEDIA.md)

<details>
<summary>Song library and voice settings</summary>

*The screenshot shows a populated library. The demo tracks are not included.*

![Songs grouped by voice](docs/images/console-music.png)

![Reference audio and transcript upload](docs/images/console-voices.png)

</details>

## Architecture

The web console and [Model Context Protocol (MCP)](#mcp) server share the same controls. A click on “点头” (Nod) and a request from an external agent both go through the motion scheduler and the Reachy Mini SDK.

```mermaid
flowchart TD
    Web[Web console] --> Controls[Shared robot controls]
    Agent[External agent] --> MCP[MCP server] --> Controls
    Controls <--> AI[Speech, conversation and vision services]
    Controls --> Motion[Motion scheduler]
    Motion --> SDK[Reachy Mini SDK]
    Controls <-->|Audio and images| SDK
    SDK <--> Robot[Reachy Mini Wireless]
```

When you ask “看看我手里是什么？” (What am I holding?), ASR transcribes the question. The conversation model requests a snapshot, a vision model examines that frame and TTS reads out the answer. Each stage can use [local or cloud services](#mix-local-and-cloud-services).

A nod takes priority over an idle animation. A safety reset has the highest motion priority. Audio and images travel independently of motion scheduling.

<details>
<summary>Detailed architecture diagram in Chinese</summary>

![Shared interfaces, model services, motion scheduling and connection recovery](docs/images/architecture.png)

</details>

## About ZD AI Lab

ZD AI Lab is the AI testing and applications team at ZD Technology (至顶科技). We deploy models, software and computing hardware in real settings and document how they perform, how to use them and where they fall short. [Explore the lab and its reviews](https://www.zhiding.cn/zd-ai-lab/)

## Supported environments

| Platform | Validation status |
|---|---|
| Linux on DGX Spark / GB10 ARM64 | Clean installation and [short hardware tests](docs/HARDWARE_TEST.md) completed |
| Other Linux systems with NVIDIA GPUs | Check CUDA, PyTorch and GStreamer compatibility on your machine |
| Apple Silicon Macs | Earlier cloud setup tested. No Mac regression run for this release |
| Fully local macOS setups or Intel Macs | Experimental |

Use Python 3.12 and the pinned SDK, `reachy-mini==1.10.0`. We saw a version mismatch warning with daemon 1.8.4. Other combinations need separate testing.

## Connecting the robot

**Use Ethernet for demonstrations, long conversations and latency measurements.** Our on-site Wi-Fi tests showed noticeable delay, jitter and packet loss. Symptoms included choppy audio, missed words and slow responses. Results depend on your network.

Reachy Mini **Wireless** needs a USB-C Ethernet adapter on the robot and an Ethernet cable. A plain USB-C data cable does not provide this network connection. The Lite model connects differently. [Official troubleshooting guide](https://huggingface.co/docs/reachy_mini/troubleshooting)

The easiest setup is to plug the host and robot into the same wired LAN, let the router assign addresses and enter the robot's wired IP in the console. For a direct connection without a router, use a dedicated Ethernet port on the host.

```text
Host Ethernet port <-- Ethernet cable --> USB-C Ethernet adapter <-- Reachy Mini Wireless
```

| Example direct link | Host | Robot |
|---|---|---|
| IPv4 address | 192.168.50.10 | 192.168.50.20 |
| Prefix and subnet mask | /24 · 255.255.255.0 | /24 · 255.255.255.0 |
| Default gateway and DNS | Leave blank | Leave blank |

Choose a subnet that avoids conflicts with your LAN and VPN. **Change only the dedicated robot interface and leave its gateway blank** to preserve the host's internet route. Configure both ends of the link. The addresses above are examples.

Enter `192.168.50.20` in the console for this example. The daemon typically uses port `8000`. Verify REST and SSH access over Ethernet before disabling Wi-Fi. Keep Wi-Fi active while it is your only way to reach the robot. Check that WebRTC media also flows over Ethernet, since fast control requests alone cannot confirm the media route.

[Linux, macOS and robot network setup and recovery](docs/ROBOT_CONNECTION.md)

## Requirements

Download and extract **Code → Download ZIP** or clone the repository. Run the commands below in the directory containing `pyproject.toml`.

| Profile | What to prepare | What the checker verifies |
|---|---|---|
| `demo` | Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), a browser and [system dependencies](#quick-start). FFmpeg handles uploads. | Application dependencies, SDK, song and voice indexes |
| `cloud` | Also a Reachy Mini Wireless, LAN, media plugins, internet access and your own Doubao Speech and Ark credentials | Required ASR, TTS, chat and vision settings. It does not authenticate keys. |
| `local` | Robot, media plugins, Chinese ASR weights, Ollama models and a CosyVoice service. The GPU container targets GB10. | ASR files, local models and vision support, speech service, CUDA and fallback settings |

Even the configuration-only console needs the SDK installed. Live media also requires GStreamer's `webrtcsrc` plugin. Download the inference weights and Docker images separately. RAM, GPU memory and disk requirements vary by model, context size and container. See the [benchmark details](docs/BENCHMARKS.md) for sizing examples.

## Quick start

### 1. Install and check the environment

**On Ubuntu 24.04, run these two commands first, even for the demo.** The console depends on the Reachy Mini SDK. Installing its Python dependencies requires system media libraries and build tools. On other distributions, install the [equivalent packages](docs/DEPLOYMENT.md#主机与媒体依赖).

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg libsndfile1 libportaudio2 \
  build-essential pkg-config python3-dev libcairo2-dev libgirepository1.0-dev libglib2.0-dev \
  gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav \
  gstreamer1.0-nice
```

Then create the Python environment in the project directory containing `pyproject.toml`.

```bash
uv venv --python 3.12
uv pip install -e .
.venv/bin/python scripts/check_env.py
```

To reproduce the tested Linux ARM64 setup, see the [locked dependencies](docs/DEPLOYMENT.md#arm64-依赖复现). If installation fails, check your Python version, build tools and package sources.

### 2. Choose one profile

```bash
# Run only one initialization command. Start with demo to explore the console.
.venv/bin/python scripts/init_config.py --profile demo
# .venv/bin/python scripts/init_config.py --profile cloud
# .venv/bin/python scripts/init_config.py --profile local

.venv/bin/reachystudio web --config-only
```

Open <http://127.0.0.1:8765>. Demo uses simulated services. Configuration-only mode leaves the robot disconnected. **If you just want a preview, stop here.** For live use, enter the robot's wired address and service settings, save and press Ctrl+C in the terminal.

Initialization creates a private `reachy-claw.db` with the persona, knowledge, interaction settings and default voice settings. It refuses to overwrite an existing database. To switch profiles, edit the console settings or initialize another database, for example `.venv/bin/python scripts/init_config.py --profile local --db local.db`. Then use `--db local.db` for checks, configuration and live operation. The legacy `reachy-claw` command remains available alongside `reachystudio`.

### 3. Check services and connect

```bash
# Run the command for your profile. Omit --robot to skip the robot status query.
.venv/bin/python scripts/check_env.py --profile cloud --db reachy-claw.db --robot
# .venv/bin/python scripts/check_env.py --profile local --db reachy-claw.db --robot
```

- `PASS` means the check succeeded. `WARN` indicates an optional feature or performance limitation. `FAIL` explains what is missing. Fix the issue and rerun. Exit code 0 means all required checks passed. A blocking failure returns 1.
- Without `--db`, the checker reads the public template. The cloud template has empty credentials, so missing-key reports are expected. The checker never prints keys, sends cloud requests, loads models or moves the robot. Local checks query service metadata. Only `--robot` queries the configured LAN daemon.
- Check custom combinations service by service. These checks cannot verify billing access, actual model responses, media quality or safe movement.

Clear the space around the robot and make sure no other process controls it. Then run the console.

```bash
.venv/bin/reachystudio web --db reachy-claw.db
```

Test microphone input, speech output, movement and vision on site before enabling wake words. Use `.venv/bin/reachystudio doctor --offline` to check the SDK, media environment and conflicting processes. See the [deployment and acceptance checklist](docs/DEPLOYMENT.md).

### Cloud setup with Doubao

Doubao is the recommended cloud option for this project. Configure each service separately.

| Feature | Settings |
|---|---|
| ASR | Doubao Speech recognition API key and default resource `volc.seedasr.sauc.duration` |
| TTS | Doubao Speech synthesis API key, a public voice and `seed-tts-2.0` |
| Conversation | Volcengine Ark API key and a model ID enabled for your account |
| Vision | Ark API key and a model ID that accepts image input |

Configure Speech and Ark credentials separately. They may require different keys. The current speech integration prefers API keys. Older accounts may use App ID and Access Token authentication. Start with a public voice. For cloned voices, enable the service on your account and use your own voice ID. Replace example model IDs with ones available to you.

[Doubao configuration guide](docs/CLOUD.md). Service credits and availability depend on your provider account.

### Local setup

Prepare the ASR weights, Ollama chat and vision models and CosyVoice service separately. Follow the [local deployment guide](docs/DEPLOYMENT.md#本地模型). Selecting Ollama for chat alone still allows other components to use cloud services. After downloading everything, disable all cloud fallbacks and test with internet access disconnected while keeping the robot on the LAN.

### MCP

Copy `.mcp.json.example` to `.mcp.json` and enter the absolute installation path and robot address. Configure your MCP client to run `reachystudio serve --db /absolute/path/reachy-claw.db`. To use the console and MCP on the same robot, run `reachystudio serve --console` so a single process controls the hardware.

## Benchmarks

We ran 20 short questions per model after warm-up on an NVIDIA DGX Spark GB10 with Ubuntu 24.04 ARM64, Ollama 0.33.0, an 8,192-token context and one user. **Start with Q4 for conversation on this machine.** These numbers apply to the tested model builds and inference backend.

| Metric | Qwen3.8 27B Q4_K_M | Qwen3.8 27B Q8_0 |
|---|---:|---:|
| Time to first nonempty text chunk, p50 / sample p95 | 235 / 291 ms | 277 / 354 ms |
| Median generation speed | 22.70 tokens/s | 8.26 tokens/s |
| Resident model memory reported by Ollama | 16.24 GiB | 26.51 GiB |
| Text prompt to first reply audio received by a simulated player | 4.91–9.31 s | 9.64–10.53 s |

The audio row has only three trials per model. It includes the persona prompt, generation, sentence splitting, expressive CosyVoice synthesis and playback buffering. It excludes live speech, microphone recognition, transport to the robot and physical speaker output. Time to first text measures only one part of the delay a person hears.

**Wired hardware test.** We ran 12 fixed synthesized Mandarin clips twice with Q4. All 24 turns delivered reply audio to the robot SDK. From the start of recognition on a complete clip to submission of the first audio chunk, the first trial took 6.876 seconds. The remaining 23 had a median of **3.512 seconds** and a p95 of **7.471 seconds**. The timer excluded microphone capture, end-of-speech detection and actual speaker output. Both runs missed the expected keyword in the story follow-up. [Per-turn results](docs/HARDWARE_TEST.md)

[Prompts and reproduction steps](docs/BENCHMARKS.md) · [Release validation](docs/VALIDATION.md) · [Differences from the development setup](docs/COMPARISON.md)

Run software tests in a separate checkout without personal credentials.

```bash
uv pip install -e '.[dev]'
.venv/bin/python -m pytest tests/unit tests/adversarial -q
```

## Limitations

Vision analyzes individual snapshots and can make mistakes. Context lasts for the current conversation. Cross-session memory, continuous video analysis and proactive reminders are outside this release. Noise and echo affect wake words and interruptions. CosyVoice buffers long replies and may take time to start speaking. Diagnostics and automatic reconnection cannot resolve every hardware or network issue.

## Data, privacy and licensing

The seed database includes Xiaozhi's persona and an introduction to the lab. The song and custom voice libraries start empty. The motion rules ship with the code. See the [demo filming guide](docs/VIDEO_PLAN.md) for recording ideas.

**Transcript storage is off by default.** In **对话 · 细节参数** (Conversation settings), **保存对话原文** (Save transcripts) controls the local run database. With it off, the database keeps character counts, timings and service information. Turning it on stores questions and answers in plain text. Changes take effect on the next write. Turning it off leaves existing records intact. The console still displays live conversations. Cloud features send audio, text or photos to the selected providers.

Configuration and run databases use file mode `0600`. The working configuration contains your credentials. Keep it private. Distribute only the public seed at `examples/reachy-claw.example.db`. Run `.venv/bin/python scripts/package_release.py` to package reviewed Git index files without the runtime data or virtual environment.

The [MIT license](LICENSE) covers the source code. Check redistribution rights separately for songs, voice recordings and third-party models, including AI-generated covers. See [security and data handling](SECURITY.md), [media notes](MEDIA.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
