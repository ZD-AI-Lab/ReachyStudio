# DGX Spark 全本地性能记录

这份记录回答三个不同的问题。模型多久开始返回文字，合成服务多久给出声音，应用又要等多久才能把第一个音频包交给播放器。下表使用模拟播放器。另见[真机 SDK 首段提交耗时](HARDWARE_TEST.md)。机器人实际开口时间仍需人在现场测量。

## 运行条件

- 2026-12-12，DGX Spark / NVIDIA GB10，Ubuntu 24.04.5 ARM64，Python 3.12.3，驱动 580.196.07。现用 Bridge 保持空闲，期间另有 CPU 软件回归和容器准备工作。未锁定频率、清空系统页缓存或测量功耗。
- 独立 Ollama 0.33.0，禁用云端，单并发，8192 上下文，每次只驻留一个模型。两份模型均为本机已有权重，不保证公共仓库提供同名标签。Q4 日志显示使用 MTP 推测解码，Q8 未启用相同优化，不能把差异完全归因于量化位数。
- CosyVoice 3 使用已有运行环境的独立副本、候选版服务代码、只读模型和参考音频。容器网络关闭，通过本机套接字转发 HTTP。PyTorch 2.14.0+cu130、torchaudio 2.11.0+cu130、transformers 4.51.3、TorchCodec 0.16.0，默认 FP32 路径，无 TensorRT 引擎。健康检查报告 CUDA 可用，但部分 ONNX 前处理使用 CPU。容器从启动到预热完成约 13.5 秒，单次观察。
- CPU 识别用 sherpa-onnx 1.13.8，模型校验见 [ASR 文件清单](asr-model-manifest.json)。全程不使用付费 API、麦克风或机器人喇叭，不执行动作。视觉输入为白底红圆测试图。

## 1. 纯文字请求

[Q4 逐次数据](benchmarks/ollama-q4.json) · [Q8 逐次数据](benchmarks/ollama-q8.json)

| 指标 | qwen3.8:27b | qwen3.8:27b-q8 |
|---|---:|---:|
| 量化 | Q4_K_M | Q8_0 |
| 空提示加载，单次 | 26.53 s | 7.07 s |
| 加载后首次预热请求的首段文字 | 15.66 s | 3.32 s |
| 热请求成功 / 总数 | 20 / 20 | 20 / 20 |
| 首段文字 p50 / 样本 p95 | 235.0 / 291.4 ms | 276.7 / 353.9 ms |
| 完整请求耗时 p50 / 样本 p95 | 1.78 / 2.49 s | 3.91 / 6.30 s |
| 输出长度范围 | 27–46 token | 23–49 token |
| 生成速度中位数 | 22.70 token/s | 8.26 token/s |
| Ollama 报告的 size_vram | 16.24 GiB | 26.51 GiB |

两组按 Q4、Q8 顺序执行，首次加载和预热各只测一次。驱动、内核及文件缓存可能不同，不能据此判断 Q8 冷启动更快。驻留量取自 Ollama 的加载后快照，不能用作整机最低内存要求。

每组用五个固定短问题循环四次，温度 0，关闭思考，最多生成 64 token，无人设、历史或工具。首段从发出请求计到首次非空 content。生成速度逐条取 eval_count / eval_duration，p50 取中位数，样本 p95 取排序后第 19 个值。重复提示可能复用缓存，20 个样本只反映这次运行。

## 2. 合成与识别

[逐句文字、识别结果与时间](benchmarks/audio.json) · [音色与并发数据](benchmarks/voices.json)

先用默认音色合成六句固定中文，再将内存中的 16 kHz 音频提交给两阶段识别。合成首包中位数 1.23 秒。首句识别含模型初始化，用时 1.51 秒，其余五句整段识别中位数为 152.5 毫秒。忽略标点后 4 句逐字一致，另两句分别把“至顶”识别为“置顶”、把“地”识别为“的”。合成样本不能代表真人口音、房间噪声或实时断句效果。

同一句“我看见你手里拿着一个杯子。”按三种模式轮换，每种独立合成三次。RTF 是合成耗时除以音频时长，小于 1 表示平均生成速度快于播放。

| 音色 | 单独合成首包中位数 | RTF 中位数 | 与 Q4 同时生成时的首包，单次 |
|---|---:|---:|---:|
| 默认 | 1.20 s | 0.78 | 3.51 s |
| 完整参考 | 2.07 s | 1.58 | 4.76 s |
| 快速参考 | 1.23 s | 0.86 | 3.49 s |

完整参考的生成速度在这次短句测试中低于实时播放速度。实时演示建议先试默认或快速参考，并听取实际音质。并发列每种仅一次，未发布合成录音。

## 3. 对话、视觉与模拟播放

[对话与播放数据](benchmarks/dialog.json) · [额外长回答](benchmarks/long.json)

每组模型各做六轮文字对话，使用公开人设、知识及会话历史。两组都说出了“小智”、介绍了至顶 AI 实验室、记住本轮提到的蓝色，并在收到点头请求时生成 nod。两组都正确描述了红色圆形。每组仅一张测试图，不据此评价通用视觉准确率。模型有时会暗示下次还能记住信息，当前实现只提供会话内上下文。

| 独立文字问题 | Q4 首段音频 | Q8 首段音频 |
|---|---:|---:|
| 你叫什么名字？ | 4.91 s | 9.82 s |
| 用一句话介绍至顶人工智能实验室。 | 8.48 s | 9.64 s |
| 给我讲一个五十字的小狐狸故事。 | 9.31 s | 10.53 s |

每个问题每组各一次。计时从提交文字开始，含模型回复、分句、情绪合成和最多等待一段启动缓冲的过程，至模拟播放器第一次收到音频。启动缓冲目标为 4 秒音频，短回答可提前交付。六次均未观察到大于 50 毫秒的供音缺口。额外一次 Q4 长故事首段 9.41 秒，合成音频长 14.84 秒，同样没有超过阈值的缺口。小样本不能推断长期稳定性。

未来现场测试要从用户说完计到机器人实际说出回答，排除垫场音，另测真实唤醒、插话、回声、网络抖动与长时间运行。

## 如何复现

先按 [部署文档](DEPLOYMENT.md) 准备服务和权重。在**专用、空闲、没有驻留模型的本机 Ollama 实例**上运行。文字基准会加载并卸载所选模型。第二个脚本使用公开 local 模板及默认音色，不读取用户工作库，结束后模型按 Ollama 策略自动释放。两个脚本均支持用参数指定其他本机端口。

```bash
.venv/bin/python probe/ollama_baseline.py --model qwen3.8:27b --out results/q4.json
.venv/bin/python probe/ollama_baseline.py --model qwen3.8:27b-q8 --out results/q8.json
.venv/bin/python probe/local_roundtrip.py --audio --out results/audio.json
.venv/bin/python probe/local_roundtrip.py --model qwen3.8:27b --model qwen3.8:27b-q8 --out results/dialog.json
```

以下探针需要已初始化的 local 工作库，使用库中配置的合成与 Ollama 服务。核对本机地址、云端备选关闭和音色授权后再运行。克隆探针会在合成服务中登记临时声音，并在 results 下写入本机音频。公开报告仅保留数值和固定测试文本。额外的 local_conversation_acceptance.py 会修改运行中控制台的音色登记，不属于本次静默测试。

```bash
.venv/bin/python probe/clone_voice_benchmark.py --case sentence --rounds 3 --out results/voice
.venv/bin/python probe/clone_voice_benchmark.py --case sentence --rounds 1 --with-ollama --out results/busy
.venv/bin/python probe/head_stutter_benchmark.py --reserve 4 --production-brain \
  --prompt '给我讲一个一百字左右的小狐狸故事，直接正文。' --out results/long.json
```
