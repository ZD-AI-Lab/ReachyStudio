# 第三方组件

Bridge 源码许可证不替代第三方软件、模型、声音和歌曲的许可证。

- Reachy Mini SDK：pollen-robotics/reachy_mini，版本见 pyproject.toml；遵循安装包附带的上游许可。
- sherpa-onnx：k2-fsa/sherpa-onnx。随仓库附带唤醒模型的来源、变体与 SHA-256 见 `src/reachy_claw/wake/models/kws-zh-en-3M/README.md`。上游代码 Apache-2.0 许可已附于 `licenses/sherpa-onnx-APACHE-2.0.txt`；模型再分发所需许可文件及通知仍须按下载包核实，不能只凭代码仓库许可推定所有模型资产许可。
- CosyVoice / Fun-CosyVoice3：FunAudioLLM/CosyVoice；源码与模型分别遵循上游授权。大权重不随仓库分发。
- Ollama、Piper、MLX Whisper 及其模型：分别遵循各上游许可，部分为可选依赖。
- Python 依赖的实际版本见依赖清单，许可证以各安装包自带内容为准。
- `tests/fixtures/wake/` 是音频素材，不自动采用源码许可，见 MEDIA.md。

公开发布前应补齐实际随包分发的第三方模型许可与必要 NOTICE。本文件记录来源与尚待核验的事项，不宣称授权核验已全部完成。
