#!/usr/bin/env python3
"""Persistent SAM3 JSONL worker used by the IsaacLab deployment pipeline."""

import argparse
import json
import os
import sys
import time
import traceback
import numpy as np
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from run_sam3_segmentation import (
    DEFAULT_CHECKPOINT,
    Sam3SegmentationEngine,
    read_rgb,
    save_segmentation_result,
)


PROTOCOL_PREFIX = "SAM3_JSON:"


def emit(payload):
    print(PROTOCOL_PREFIX + json.dumps(payload, ensure_ascii=True), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--min-mask-area", type=int, default=100)
    return parser.parse_args()


def main():
    args = parse_args()
    loaded_at = time.perf_counter()
    engine = Sam3SegmentationEngine(
        checkpoint=args.checkpoint,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
        mask_threshold=args.mask_threshold,
        min_mask_area=args.min_mask_area,
    )
    emit(
        {
            "type": "ready",
            "pid": os.getpid(),
            "device": engine.device,
            "precision": engine.precision,
            "load_seconds": time.perf_counter() - loaded_at,
        }
    )
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        started = time.perf_counter()
        try:
            request = json.loads(line)
            request_id = str(request["id"])
            if request.get("command") == "shutdown":
                emit({"type": "shutdown", "id": request_id, "ok": True})
                break
            rgb_path = Path(request["rgb"])
            out_dir = Path(request["out_dir"])
            prompts = request.get("prompts", ["package", "box", "parcel"])
            if isinstance(prompts, str):
                prompts = [item.strip() for item in prompts.split(",") if item.strip()]
            rgb = (np.load(request["rgb_npy"], allow_pickle=False)
                   if request.get("rgb_npy") else read_rgb(rgb_path))
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError("RGB exchange must be uint8 HxWx3")
            confidence_threshold = request.get("confidence_threshold")
            result = engine.segment(
                rgb,
                prompts,
                confidence_threshold=confidence_threshold,
            )
            saved = save_segmentation_result(out_dir, rgb, result)
            emit(
                {
                    "type": "result",
                    "id": request_id,
                    "ok": True,
                    "pid": os.getpid(),
                    "precision": engine.precision,
                    "elapsed_seconds": time.perf_counter() - started,
                    "confidence_threshold": (
                        float(confidence_threshold)
                        if confidence_threshold is not None
                        else float(args.confidence_threshold)
                    ),
                    **{key: str(value.resolve()) if isinstance(value, Path) else value for key, value in saved.items()},
                }
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit(
                {
                    "type": "result",
                    "id": request_id,
                    "ok": False,
                    "pid": os.getpid(),
                    "elapsed_seconds": time.perf_counter() - started,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )


if __name__ == "__main__":
    main()
