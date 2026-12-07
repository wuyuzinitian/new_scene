"""Build a local experimental SAM3 TensorRT engine, leaving defaults untouched."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import tensorrt as trt


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--workspace-gb", type=int, default=8)
    p.add_argument("--protect-scores", action="store_true")
    p.add_argument("--int8-calibration-root", type=Path)
    p.add_argument("--calibration-count", type=int, default=24)
    p.add_argument("--calibration-algorithm", choices=["minmax", "entropy"], default="minmax")
    args = p.parse_args()
    log = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(log, "")
    builder = trt.Builder(log)
    builder.max_threads = 4
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(args.onnx.resolve())):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_gb << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    calibrator = None
    if args.int8_calibration_root:
        from sam3_trt_calibration import make_calibrator
        calibrator = make_calibrator(args.int8_calibration_root, args.calibration_count,
                                     args.calibration_algorithm)
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calibrator
    protected = []
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        score_layer = args.protect_scores and any(
            key in layer.name for key in ("dot_product_scoring", "presence_head")
        ) and layer.type in (trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.ELEMENTWISE,
                             trt.LayerType.ACTIVATION, trt.LayerType.REDUCE)
        if layer.type in (trt.LayerType.SOFTMAX, trt.LayerType.NORMALIZATION) or score_layer:
            layer.precision = trt.float32
            for output in range(layer.num_outputs):
                layer.set_output_type(output, trt.float32)
            protected.append(layer.name)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.builder_optimization_level = 3
    started = time.perf_counter()
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT build returned no engine")
    args.engine.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.engine.with_suffix(".tmp")
    temporary.write_bytes(bytes(engine))
    temporary.replace(args.engine)
    runtime = trt.Runtime(log)
    inspected_engine = runtime.deserialize_cuda_engine(engine)
    inspector = inspected_engine.create_engine_inspector()
    args.engine.with_suffix(".layers.json").write_text(
        inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    )
    with args.onnx.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    args.engine.with_suffix(".build.json").write_text(json.dumps({
        "tensorrt": trt.__version__, "onnx_sha256": digest,
        "build_seconds": time.perf_counter() - started,
        "precision_policy": "INT8 PTQ + FP16 fallback" if calibrator else "FP16 enabled, TensorRT may retain FP32 layers",
        "calibration": calibrator.manifest if calibrator else None,
        "calibration_algorithm": args.calibration_algorithm if calibrator else None,
        "fp32_protected_layers": protected,
        "validated": False,
    }, indent=2))


if __name__ == "__main__":
    main()
