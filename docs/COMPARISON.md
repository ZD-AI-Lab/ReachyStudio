# 与在用版本的对照

对照对象是开发机器当前源码文件，而非早期 Git 提交。没有拷贝任何 Git 历史。逐文件 SHA-256 见 source-manifest.json，配置差异字段名见 comparison.json；报告不含凭据值。

| 项目 | 对照结果 |
|---|---|
| src 下 101 个文件 | 68 个逐字节一致，33 个有差异或新增 |
| core/config.py | 将 `agent.openai_api_key` 补入 SECRET_KEYS，默认主机改为通用 mDNS 地址，默认关闭对话原文保存 |
| core/preflight.py | 检查控制进程占用时同时识别 reachystudio 和 reachy-claw 两个命令 |
| web/static/index.html、web/schema.py、mcp/server.py | 更新控制台名称、配置提示和 MCP 展示标题，保留 MCP 服务标识 |
| cli/main.py | 更新命令行帮助，保留原命令入口。仅配置模式使用 fake ASR/TTS，未填写 Key 或未装模型也能打开页面 |
| audio/tts/cosyvoice.py、web/local_services.py | 默认访问 Docker 发布的本机回环端口，显式填写同一地址时仍可管理本机单元 |
| core/controller.py | 重连时按顺序创建媒体恢复协程，避免取消时遗留未等待协程 |
| backend/reachy.py、core/media_path.py | 仅替换注释中的开发环境地址 |
| 对话、识别、合成、唤醒与动作 | 日志省略问答原文、工具参数和唤醒词，保留计时和字数 |
| 控制台及存储 | 允许随时切换原文保存，凭据使用固定掩码，限制数据库和新录音的文件权限 |
| 数据库 agent.persona | 与在用库逐字一致 |
| 歌曲 | 初始曲库为空，保留上传、按音色筛选和播放功能 |
| 音色库 | 初始为空。可使用服务默认音色，或自行上传有权使用的参考录音和文本 |
| CosyVoice 服务源码 | 更新部署模板日志，省略合成指令、音色标识和录音路径 |
| 公开数据库 | 使用相同 schema 从空库重建，不含原库页、对话、日志或备份 |

## 安装与配置差异

Python 发行包名为 `reachystudio`，命令首选 `reachystudio`。保留模块路径 `reachy_claw`、`reachy-claw` 命令、数据库文件名和服务单元名称，以便已有脚本继续使用。

- 所有 Key、Token 和标记为 secret 的值清空，包含备用服务。
- 机器人地址改为通用 mDNS 示例，媒体目录由初始化脚本绑定本次安装目录。
- 非标准模型网关地址不继承；使用方舟、OpenAI、Ollama 公共默认地址或本机地址，由用户改填。
- 原知识中的活动日期和现场安排替换为长期适用的至顶 AI 实验室与项目介绍。原有人设保留。
- 默认演示配置采用 fake 提供者，唤醒及对话原文留存默认关闭；cloud/local 两份配置保留真实运行入口及原有交互参数。
- 本地 profile 使用 sherpa + Ollama + CosyVoice，不调用未配置的云端备用；模型需先准备。主机管理单元和路径改为可移植模板。
- 显式声明上传音频所用的 python-multipart（原环境已间接安装），开发依赖补充 Piper，以支持原有测试中直接导入该组件的测试。另提供本次新环境解析出的 ARM64 锁文件。GPU 镜像使用独立 Dockerfile，补充 pyworld 编译需要的 C++ 工具链；构建范围见 [验证报告](VALIDATION.md)。

[真机测试](HARDWARE_TEST.md)使用独立解压目录及独立工作库。测试期间临时停止原 Bridge，结束后恢复原服务和音量。未改动现用源码、配置或服务定义。
