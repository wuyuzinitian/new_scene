#!/usr/bin/env python3
"""Run SAM3 text-prompt segmentation and persist all accepted instances."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch
from PIL import Image


DEFAULT_CHECKPOINT = Path("/data1/dataengine/Sam_Model/sam3.pt")


def parse_prompts(value):
    prompts = [item.strip() for item in value.split(",") if item.strip()]
    if not prompts:
        raise argparse.ArgumentTypeError("at least one SAM prompt is required")
    return prompts


def read_rgb(path):
    """Read ordinary images and Blender EXR renders as RGB uint8."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"could not read RGB image: {path}")
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.shape[2] < 3:
        raise ValueError(f"RGB image must have at least 3 channels, got {image.shape}")
    image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB)

    if np.issubdtype(image.dtype, np.floating):
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        image = np.clip(image, 0.0, 1.0)
        image = np.rint(image * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        max_value = float(np.iinfo(image.dtype).max)
        image = np.rint(image.astype(np.float32) * (255.0 / max_value)).astype(np.uint8)
    return image


def make_overlay(rgb, masks, scores):
    overlay = rgb.astype(np.float32).copy()
    if len(masks) == 0:
        return rgb
    palette = np.asarray(
        [
            [230, 57, 70],
            [29, 128, 159],
            [244, 162, 97],
            [42, 157, 143],
            [106, 76, 147],
            [233, 196, 106],
        ],
        dtype=np.float32,
    )
    order = np.argsort(scores)
    for color_index, instance_index in enumerate(order):
        mask = masks[instance_index]
        color = palette[color_index % len(palette)]
        overlay[mask] = overlay[mask] * 0.55 + color * 0.45
    return np.clip(overlay, 0, 255).astype(np.uint8)


class Sam3SegmentationEngine:
    """Loaded SAM3 image model reusable across segmentation requests."""

    def __init__(
        self,
        checkpoint=DEFAULT_CHECKPOINT,
        device="auto",
        confidence_threshold=0.5,
        mask_threshold=0.5,
        min_mask_area=100,
        precision=None,
    ):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not 0.0 <= mask_threshold <= 1.0:
            raise ValueError("mask_threshold must be in [0, 1]")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.precision = precision or os.environ.get("SAM3_PRECISION", "fp32")
        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("SAM3 precision must be fp32, fp16 or bf16")
        if self.precision != "fp32" and not str(device).startswith("cuda"):
            raise ValueError("Low-precision SAM3 requires CUDA")
        self.mask_threshold = float(mask_threshold)
        self.min_mask_area = int(min_mask_area)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.model = build_sam3_image_model(
            device=device,
            checkpoint_path=checkpoint,
            eval_mode=True,
        )
        self.processor = Sam3Processor(
            self.model,
            device=device,
            confidence_threshold=float(confidence_threshold),
        )

    def segment(self, rgb, prompts, confidence_threshold=None):
        context = (
            nullcontext() if self.precision == "fp32" else
            torch.autocast("cuda", dtype=torch.float16 if self.precision == "fp16" else torch.bfloat16)
        )
        with torch.inference_mode(), context:
            return self._segment(rgb, prompts, confidence_threshold)

    def _segment(self, rgb, prompts, confidence_threshold=None):
        prompts = list(prompts)
        if not prompts:
            raise ValueError("at least one SAM prompt is required")
        previous_threshold = float(self.processor.confidence_threshold)
        if confidence_threshold is not None:
            if not 0.0 <= float(confidence_threshold) <= 1.0:
                raise ValueError("confidence_threshold must be in [0, 1]")
            self.processor.set_confidence_threshold(float(confidence_threshold))
        try:
            state = self.processor.set_image(Image.fromarray(rgb))
            all_masks = []
            all_boxes = []
            all_scores = []
            all_prompts = []
            for prompt in prompts:
                output = self.processor.set_text_prompt(state=state, prompt=prompt)
                mask_logits = output["masks_logits"].detach().float().cpu().numpy()[:, 0]
                boxes = output["boxes"].detach().float().cpu().numpy()
                scores = output["scores"].detach().float().cpu().numpy()
                masks = mask_logits > self.mask_threshold
                for mask, box, score in zip(masks, boxes, scores):
                    if int(mask.sum()) < self.min_mask_area:
                        continue
                    all_masks.append(mask)
                    all_boxes.append(box.astype(np.float32))
                    all_scores.append(float(score))
                    all_prompts.append(prompt)
        finally:
            if confidence_threshold is not None:
                self.processor.set_confidence_threshold(previous_threshold)
        if not all_masks:
            raise RuntimeError(
                "SAM3 produced no accepted masks; use different prompts or lower the confidence threshold"
            )
        return {
            "masks": np.stack(all_masks).astype(bool),
            "boxes_xyxy": np.stack(all_boxes).astype(np.float32),
            "scores": np.asarray(all_scores, dtype=np.float32),
            "prompts": np.asarray(all_prompts),
            "confidence_threshold": np.asarray(
                previous_threshold
                if confidence_threshold is None
                else float(confidence_threshold),
                dtype=np.float32,
            ),
        }


def save_segmentation_result(out_dir, rgb, result):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = result["masks"]
    scores = result["scores"]
    if os.environ.get("SAM3_OUTPUT_MODE", "debug") == "lean":
        instances_path = out_dir / "sam_instances.npz"
        np.savez(instances_path, **result)
        return {
            "foreground_mask": None, "instances": instances_path, "overlay": None,
            "instance_count": int(len(masks)),
            "foreground_pixels": int(np.count_nonzero(np.any(masks, axis=0))),
        }
    foreground = np.any(masks, axis=0)
    foreground_path = out_dir / "foreground_mask.png"
    instances_path = out_dir / "sam_instances.npz"
    overlay_path = out_dir / "sam_overlay.png"
    mask_overlay_path = out_dir / "mask_overlay.png"
    if not cv2.imwrite(str(foreground_path), foreground.astype(np.uint8) * 255):
        raise RuntimeError(f"failed to write {foreground_path}")
    np.savez_compressed(instances_path, **result)
    overlay = cv2.cvtColor(make_overlay(rgb, masks, scores), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(overlay_path), overlay):
        raise RuntimeError(f"failed to write {overlay_path}")
    if not cv2.imwrite(str(mask_overlay_path), overlay):
        raise RuntimeError(f"failed to write {mask_overlay_path}")
    return {
        "foreground_mask": foreground_path,
        "instances": instances_path,
        "overlay": overlay_path,
        "instance_count": int(len(masks)),
        "foreground_pixels": int(foreground.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--prompts", type=parse_prompts, default=parse_prompts("package,box"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--min-mask-area", type=int, default=100)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    if not args.rgb.is_file():
        raise FileNotFoundError(args.rgb)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold must be in [0, 1]")
    if not 0.0 <= args.mask_threshold <= 1.0:
        raise ValueError("--mask-threshold must be in [0, 1]")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    rgb = read_rgb(args.rgb)
    engine = Sam3SegmentationEngine(
        checkpoint=args.checkpoint,
        device=device,
        confidence_threshold=args.confidence_threshold,
        mask_threshold=args.mask_threshold,
        min_mask_area=args.min_mask_area,
    )
    saved = save_segmentation_result(args.out_dir, rgb, engine.segment(rgb, args.prompts))
    print(f"foreground_mask={saved['foreground_mask']}")
    print(f"instances={saved['instances']}")
    print(f"overlay={saved['overlay']}")
    print(
        f"instance_count={saved['instance_count']} "
        f"foreground_pixels={saved['foreground_pixels']}"
    )


if __name__ == "__main__":
    main()
