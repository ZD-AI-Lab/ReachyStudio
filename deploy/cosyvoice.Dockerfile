# CosyVoice 3, as a service beside the Bridge rather than inside it.
#
# Two decisions worth keeping, both learned the hard way on this machine:
#
# *Stock PyTorch, not NVIDIA's container.* nvcr.io/nvidia/pytorch:25.09 runs
# beautifully on the GB10 — and ships no torchaudio, which CosyVoice needs for
# its fbank features. Every torchaudio that pip will install refuses to load
# against NVIDIA's custom build ("Could not load this library"). Stock
# torch+torchaudio from the cu130 index match each other, and measured here
# they drive the GB10 fine: CUDA available, arch list up to sm_120, real
# matmuls.
#
# *Not the pinned requirements.* CosyVoice pins torch==2.3.1+cu121, which has
# no build for this architecture at all and would not know sm_121 if it did.
# The rest of its requirements install fine and are what this file keeps.
FROM nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv git sox libsox-dev ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH

# The one index that is not the mirror: these wheels only live upstream.
RUN pip install --no-cache-dir torch torchaudio \
        --index-url https://download.pytorch.org/whl/cu130

# pyworld can arrive as a source distribution on ARM64. Keep the
# compiler layer separate from the large CUDA wheels for rebuilds.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*

# transformers is pinned and the pin is not cosmetic. On 5.17 the model loads,
# runs, and produces about three frames of nothing — the failure surfaces deep
# in the vocoder as "Kernel size can't be greater than actual input size", with
# the official example failing the same way. 4.51.3 synthesises correctly.
#
# That message has a second cause, and it cost an hour on 2026-09-20 because
# this comment was here to blame: calling CosyVoice 3 the CosyVoice 2 way —
# a prompt with no `<|endofprompt|>` in it — produces the same three frames and
# the same vocoder error. The assertion that would have said so sits one layer
# below the call. If you see it, check the prompt before the pin.
ARG COSYVOICE_INDEX_URL=https://pypi.org/simple
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url "$COSYVOICE_INDEX_URL" \
        conformer==0.3.2 HyperPyYAML==1.2.3 hydra-core omegaconf \
        librosa soundfile inflect pyworld x-transformers lightning \
        diffusers==0.29.0 modelscope onnx onnxruntime openai-whisper \
        transformers==4.51.3 matplotlib tensorboard pyarrow gdown wget \
        wetext fastapi uvicorn rich pydantic protobuf grpcio
RUN pip install --no-cache-dir torchcodec \
        --index-url https://download.pytorch.org/whl/cu130

# torchaudio 2.11 no longer decodes on its own: it hands off to TorchCodec, and
# without it every reference recording fails to load.

WORKDIR /tts/CosyVoice
ENV PYTHONPATH=/tts/CosyVoice:/tts/CosyVoice/third_party/Matcha-TTS
CMD ["sleep", "infinity"]
