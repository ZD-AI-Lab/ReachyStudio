"""Build a CosyVoice flow engine offline; never compile during service startup.

Run in the existing voice container after installing the pinned TensorRT wheel.
The original model files are read-only inputs. A completed engine is published
atomically, together with the versions needed to diagnose/reproduce it.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=6000)
    args = parser.parse_args()
    if args.max_frames < 500:
        parser.error("max-frames must be at least 500")

    import torch
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    onnx_parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    config.set_preview_feature(trt.PreviewFeature.RUNTIME_ACTIVATION_RESIZE_10_10, True)
    # FP32 weights and I/O. CosyVoice 3 explicitly warns against its FP16
    # TensorRT path. Keep the builder's TF32 optimisation for FP32 operations.
    if not onnx_parser.parse_from_file(str(args.onnx)):
        raise RuntimeError("\n".join(str(onnx_parser.get_error(i))
                                     for i in range(onnx_parser.num_errors)))
    profile = builder.create_optimization_profile()
    for name, channels in (("x", 80), ("mask", 1), ("mu", 80), ("cond", 80)):
        profile.set_shape(name, (2, channels, 4), (2, channels, 500),
                          (2, channels, args.max_frames))
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("invalid flow shape profile")
    began = time.perf_counter()
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT failed to build the flow engine")
    payload = bytes(engine)
    with args.onnx.open("rb") as stream:
        onnx_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "tensorrt": trt.__version__, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "max_frames": args.max_frames, "precision": "fp32", "tf32": True,
        "runtime_activation_resize": True,
        "onnx_sha256": onnx_digest,
        "engine_sha256": hashlib.sha256(payload).hexdigest(),
        "build_seconds": time.perf_counter() - began,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".building")
    temporary.write_bytes(payload)
    os.replace(temporary, args.out)
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
