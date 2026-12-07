"""Opt-in experimental fixed-prompt TensorRT worker; never silently falls back."""
import json
import os
import sys
import time
import traceback
import numpy as np
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

from sam3_worker import emit, parse_args
from run_sam3_segmentation import read_rgb, save_segmentation_result
from sam3_trt_runtime import TensorRTDetector
from sam3_trt_postprocess import decode


def main():
    args = parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    if args.device == "cpu":
        raise ValueError("TensorRT requires CUDA")
    path = Path(os.environ["SAM3_TRT_ENGINE"])
    manifest = json.loads((path.parent / "manifest.json").read_text())
    prompts = manifest["prompts"]
    build_path = path.with_suffix(".build.json")
    build = json.loads(build_path.read_text()) if build_path.exists() else {}
    backend = ("trt_int8_ptq_experimental" if build.get("calibration")
               else "trt_fp16_experimental")
    engine = TensorRTDetector(path)
    transform = v2.Compose([
        v2.ToDtype(torch.uint8, scale=True), v2.Resize((1008, 1008)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5]*3, std=[0.5]*3)])
    emit({"type": "ready", "pid": os.getpid(), "device": "cuda",
          "backend": backend, "engine": str(path), "prompts": prompts})
    for line in sys.stdin:
        start = time.perf_counter()
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            if request.get("command") == "shutdown":
                emit({"type": "shutdown", "id": request_id, "ok": True})
                break
            requested = request.get("prompts", prompts)
            if set(requested) != set(prompts) or len(requested) != len(prompts):
                raise ValueError("Requested prompts do not match the fixed TensorRT engine")
            threshold = float(request.get("confidence_threshold", args.confidence_threshold))
            if not 0 <= threshold <= 1:
                raise ValueError("Invalid confidence threshold")
            rgb = (np.load(request["rgb_npy"], allow_pickle=False)
                   if request.get("rgb_npy") else read_rgb(Path(request["rgb"])))
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError("RGB exchange must be uint8 HxWx3")
            read_done = time.perf_counter()
            with torch.inference_mode():
                pixels = transform(v2.functional.to_image(Image.fromarray(rgb)).cuda())[None]
                result = decode(engine(pixels), rgb.shape[:2], prompts, threshold,
                                args.mask_threshold, args.min_mask_area)
            if not len(result["masks"]):
                raise RuntimeError("TensorRT SAM3 produced no accepted masks")
            # Fallback requests reorder the same four baked prompts.
            order = sorted(range(len(result["masks"])),
                           key=lambda i: requested.index(str(result["prompts"][i])))
            for key in ("masks", "boxes_xyxy", "scores", "prompts"):
                result[key] = result[key][order]
            infer_done = time.perf_counter()
            saved = save_segmentation_result(Path(request["out_dir"]), rgb, result)
            end = time.perf_counter()
            emit({"type": "result", "id": request_id, "ok": True, "pid": os.getpid(),
                  "backend": backend, "confidence_threshold": threshold,
                  "elapsed_seconds": end - start,
                  "stage_seconds": {"read_rgb": read_done-start,
                                    "preprocess_infer_decode": infer_done-read_done,
                                    "save_outputs": end-infer_done},
                  **{k: str(v.resolve()) if isinstance(v, Path) else v for k, v in saved.items()}})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"type": "result", "id": request_id, "ok": False,
                  "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
