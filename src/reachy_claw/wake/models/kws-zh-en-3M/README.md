# kws-zh-en-3M

Chinese + English open-vocabulary keyword spotting, used for the wake word.

- Source: https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2
- Project: k2-fsa/sherpa-onnx (Apache License 2.0)
- Variant: `epoch-13-avg-2-chunk-8-left-64` — the lower-latency one. Encoder and joiner int8; the
  release has no int8 decoder, so that one is float.
- Renamed here only to drop the training tag from the file names.

Keywords are written as tokens from `tokens.txt`: pinyin initials and toned finals for Chinese
(`x iǎo zh ì`), ARPAbet phonemes for English (`HH AH0 L OW1`).

Chosen on 2026-09-14 against the older `wenetspeech-3.3M` model. On the user's real voice through the
robot's microphone, run as a continuous stream: 你好小智 5/5, 小智同学 5/5, hello 小智 5/5; the
robot saying the phrases itself 0/6; no false wake in 13 minutes of real audio including six songs.
The older model got 小智同学 2/5.

SHA-256:
    2ca84d6bfe73e1ea3c9c49f600f7cad1c9ddd423c53c906b8bfe802444dd78d5  encoder.int8.onnx
    63a22dd60f40fff082ac3e09afa507f6787da36df76ded2fbe145fa233e22c21  decoder.onnx
    190d4067b4cc20b72a42a1916e69d92052000fb7051a427ebb1bc72a69207dc1  joiner.int8.onnx
    2d3f32311f9b692b964da3c90e830258d3e78e013cb0c992dbfb15cd5a1a71b0  tokens.txt
