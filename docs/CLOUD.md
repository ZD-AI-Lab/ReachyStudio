# 豆包云端配置

推荐将识别、合成分别接到豆包语音，将对话和视觉接到火山方舟。所有示例的凭据均为空，必须填自己的凭据。服务开通、模型权限和计费由用户账户决定。

1. 首次运行 `scripts/init_config.py --profile cloud`，然后 `reachystudio web --config-only`。
2. 机器人卡片：填写真实 daemon 地址、端口。无法使用 mDNS 时改用局域网 IP。
3. ASR 卡片：选择豆包，填写 `audio.doubao_asr_api_key`。默认 endpoint 为 `wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async`，资源为 `volc.seedasr.sauc.duration`，与自己开通的服务版本匹配。
4. TTS 卡片：选择豆包 HTTP 或 WebSocket，填写 `audio.doubao_api_key`。公开音色需匹配 `seed-tts-2.0`；复刻音色是 `seed-icl-2.0`，还需用户自己持有该音色的使用权限。内置示例为公开音色 `zh_female_xiaohe_uranus_bigtts`。
5. 对话卡片：选择豆包/方舟（`agent.brain=direct`），填写 `agent.api_key`、可用模型 ID。Base URL 为 `https://ark.cn-beijing.volces.com/api/v3`。默认关闭深度思考以控制等待时间。
6. 视觉卡片：选择豆包，填写 `model.api_key`、支持图像输入的模型 ID。对话 Key 留空时会借用这里的 Key，但建议明确配置。
7. 保存，停止配置进程，重新启动 `reachystudio web`。逐个测试识别、合成、对话及视觉。测试会访问付费服务，动作或试听可能使用真实机器人。
8. 再按需开启语音唤醒；先确认麦克风、合成和对话均正常。

新版语音 API Key 和旧版 App ID + Access Token 两套二选一。不要把网页聊天产品的登录凭证当作 API Key。`ModelNotOpen` 表示模型未开通，`NotFound` 则检查模型 ID/接入点和生命周期。服务状态码成功但无音频也应按失败排查。

`audio.network`、`agent.network`、`model.network` 默认直连；需要系统代理时在控制台明确配置。模型/资源名称可能随厂商调整，以下官方说明优先于仓库示例：

- [豆包语音控制台说明](https://docs.volcengine.com/docs/doubao-voice/console-guidance?lang=zh)
- [流式 ASR 接入](https://docs.volcengine.com/docs/doubao-voice/access-must-read-1-1?lang=zh)
- [方舟地址与鉴权](https://console.volcengine.com/ark/region%3Acn-beijing/docs/base-url-and-authentication)
