#!/usr/bin/env python3
"""Offline RGB-D deployment pipeline for Diffusion-Suction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import open3d as o3d
import torch


FILE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = FILE_DIR.parents[1]
REPO_DIR = TRAIN_DIR.parent
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(FILE_DIR))
sys.path.insert(0, str(REPO_DIR))

from export_suction_visualization import make_suction_mesh, write_preview_png
from models.deterministic_runtime import configure_deterministic_inference
from sampling_modes import SAMPLING_MODES, sampling_candidate_count
from suction_nms import nms_suction


DEFAULT_SAM_PYTHON = Path("/data1/conda_envs/sam3/bin/python")
DEFAULT_SAM_CHECKPOINT = Path("/data1/dataengine/Sam_Model/sam3.pt")
DEFAULT_CHECKPOINT = TRAIN_DIR / "logs" / "aaaa" / "corrected_v1" / "checkpoint.tar"
TARGET_POINT_COUNT = 16384
DEFAULT_FPS_CANDIDATE_COUNT = 20480
_NORMAL_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="normal-estimation"
)


def _estimate_normals_timed(points, radius_mm):
    started = time.perf_counter()
    normals, metrics = estimate_normals_with_quality(points, radius_mm=radius_mm)
    return normals, metrics, time.perf_counter() - started


def read_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def camera_intrinsics(params):
    aliases = {
        "fx": ("fx", "fu"),
        "fy": ("fy", "fv"),
        "cx": ("cx", "cu"),
        "cy": ("cy", "cv"),
    }
    values = {}
    for name, keys in aliases.items():
        for key in keys:
            if key in params:
                values[name] = float(params[key])
                break
        if name not in values:
            raise KeyError(f"camera parameters must contain one of {keys}")
    if values["fx"] <= 0 or values["fy"] <= 0:
        raise ValueError("camera focal lengths must be positive")
    return values


def read_rgb_uint8(path):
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
        return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    if image.dtype != np.uint8:
        max_value = float(np.iinfo(image.dtype).max)
        image = np.rint(image.astype(np.float32) * (255.0 / max_value)).astype(np.uint8)
    return image


def read_depth(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        depth = np.load(path, allow_pickle=False)
        if depth.ndim != 2:
            raise ValueError(f"NumPy depth image must be 2D, got {depth.shape}")
        if not np.issubdtype(depth.dtype, np.number):
            raise ValueError(f"NumPy depth image must be numeric, got {depth.dtype}")
        return depth
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"could not read depth image: {path}")
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    return depth


def depth_to_points_mm(depth, foreground, params):
    """Back-project either official normalized-range depth or metric depth."""
    intrinsics = camera_intrinsics(params)
    valid = foreground & np.isfinite(depth) & (depth > 0)
    vs, us = np.where(valid)
    if len(us) == 0:
        raise ValueError("no valid foreground depth pixels")
    raw_depth = depth[valid].astype(np.float64)

    encoding = params.get("depth_encoding")
    official_keys = ("clip_start", "clip_end", "max_val_in_depth")
    if encoding is None:
        encoding = "normalized_range" if all(key in params for key in official_keys) else "metric"

    if encoding == "normalized_range":
        clip_start = float(params["clip_start"])
        clip_end = float(params["clip_end"])
        max_value = float(params["max_val_in_depth"])
        range_m = clip_start + raw_depth / max_value * (clip_end - clip_start)
        ray_scale = np.sqrt(
            1.0
            + np.square((us - intrinsics["cx"]) / intrinsics["fx"])
            + np.square((vs - intrinsics["cy"]) / intrinsics["fy"])
        )
        z_m = range_m / ray_scale
    elif encoding == "metric":
        if "depth_scale" not in params:
            raise KeyError(
                "metric depth requires camera parameter 'depth_scale' in meters per raw depth unit"
            )
        z_m = raw_depth * float(params["depth_scale"])
    else:
        raise ValueError(f"unsupported depth_encoding: {encoding}")

    z_mm = z_m * 1000.0
    x_mm = (us - intrinsics["cx"]) * z_mm / intrinsics["fx"]
    y_mm = (vs - intrinsics["cy"]) * z_mm / intrinsics["fy"]
    points = np.stack([x_mm, y_mm, z_mm], axis=1).astype(np.float32)
    pixels = np.stack([us, vs], axis=1).astype(np.int32)
    return points, pixels, encoding


def sample_indices_fps(points, target_count, device):
    point_count = points.shape[0]
    if point_count == 0:
        raise ValueError("cannot sample an empty point cloud")
    if point_count <= target_count:
        repeats = int(np.ceil(target_count / float(point_count)))
        return np.tile(np.arange(point_count, dtype=np.int64), repeats)[:target_count]

    try:
        from torch_cluster import fps
    except ImportError as exc:
        raise RuntimeError("torch_cluster is required for FPS sampling") from exc

    tensor = torch.from_numpy(points).float().to(device)
    ratio = min(1.0, target_count / float(point_count))
    sampled = fps(tensor, ratio=ratio, random_start=False)
    if sampled.numel() < target_count:
        selected = torch.zeros(point_count, dtype=torch.bool, device=tensor.device)
        selected[sampled] = True
        remainder = torch.nonzero(~selected, as_tuple=False).flatten()
        sampled = torch.cat([sampled, remainder[: target_count - sampled.numel()]])
    return sampled[:target_count].cpu().numpy().astype(np.int64)


def select_fps_candidate_indices(point_count, target_count, candidate_count, seed):
    """Choose a bounded dense subset before the expensive FPS pass."""
    if point_count <= 0:
        raise ValueError("cannot sample an empty point cloud")
    candidate_count = max(int(target_count), int(candidate_count))
    if point_count <= candidate_count:
        return np.arange(point_count, dtype=np.int64)
    return np.random.default_rng(int(seed)).choice(
        point_count, candidate_count, replace=False
    )


def estimate_normals_with_quality(points_mm, radius_mm=15.0):
    """Estimate camera-facing normals and local plane quality on a dense cloud."""
    points = np.asarray(points_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must be a non-empty (N, 3) array, got {points.shape}")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contain non-finite values")

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_covariances(
        search_param=o3d.geometry.KDTreeSearchParamRadius(float(radius_mm)),
    )
    covariances = np.asarray(cloud.covariances, dtype=np.float64)
    if covariances.shape != (len(points), 3, 3):
        raise RuntimeError("normal estimation produced invalid covariances")

    eigenvalues, eigenvectors = np.linalg.eigh(covariances)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    normals = eigenvectors[:, :, 0]
    # OpenCV camera coordinates look along +Z, so visible outward normals point
    # approximately toward -Z. The sign is still corrected again after the
    # camera-to-robot transform.
    flip = normals[:, 2] > 0.0
    normals[flip] *= -1.0
    normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(normal_norm, 1e-12)

    eigenvalue_sum = np.sum(eigenvalues, axis=1)
    valid = np.isfinite(eigenvalue_sum) & (eigenvalue_sum > 1e-12)
    curvature = np.ones(len(points), dtype=np.float64)
    curvature[valid] = eigenvalues[valid, 0] / eigenvalue_sum[valid]
    residual_mm = np.full(len(points), np.inf, dtype=np.float64)
    residual_mm[valid] = np.sqrt(eigenvalues[valid, 0])
    planarity = np.zeros(len(points), dtype=np.float64)
    largest = eigenvalues[:, 2]
    planar_valid = valid & (largest > 1e-12)
    planarity[planar_valid] = (
        eigenvalues[planar_valid, 1] - eigenvalues[planar_valid, 0]
    ) / largest[planar_valid]
    planarity = np.clip(planarity, 0.0, 1.0)

    # This is an execution confidence, not a replacement for the network score.
    # Keep the penalty soft so small parcels retain candidates while sharp edges
    # and mixed-surface neighborhoods lose priority.
    quality = np.exp(-curvature / 0.01) * np.sqrt(planarity)
    quality = np.where(valid, np.clip(quality, 0.0, 1.0), 0.0)
    normals = normals.astype(np.float32)
    if normals.shape != points.shape or not np.all(np.isfinite(normals)):
        raise RuntimeError("normal estimation produced invalid output")
    return normals, {
        "quality": quality.astype(np.float32),
        "curvature": curvature.astype(np.float32),
        "residual_mm": residual_mm.astype(np.float32),
        "planarity": planarity.astype(np.float32),
    }


def sample_points_and_normals(
    raw_points,
    target_count,
    device,
    seed,
    candidate_count=DEFAULT_FPS_CANDIDATE_COUNT,
    radius_mm=15.0,
):
    """Run FPS and normal estimation on the same bounded candidate cloud."""
    candidate_indices = select_fps_candidate_indices(
        len(raw_points), target_count, candidate_count, seed
    )
    candidate_points = np.asarray(raw_points)[candidate_indices]
    sampling_started = time.perf_counter()
    normals_future = _NORMAL_EXECUTOR.submit(
        _estimate_normals_timed,
        candidate_points,
        radius_mm,
    )
    fps_started = time.perf_counter()
    sampled_candidates = sample_indices_fps(candidate_points, target_count, device)
    fps_seconds = time.perf_counter() - fps_started
    candidate_normals, candidate_metrics, normals_seconds = normals_future.result()
    return (
        candidate_indices[sampled_candidates],
        candidate_normals[sampled_candidates],
        {
            name: values[sampled_candidates]
            for name, values in candidate_metrics.items()
        },
        {
            "fps": fps_seconds,
            "normals": normals_seconds,
            "parallel_sampling": time.perf_counter() - sampling_started,
            "candidate_points": int(len(candidate_indices)),
            "fps_applied": bool(len(candidate_indices) > target_count),
        },
    )


def estimate_normals(points_mm):
    normals, _ = estimate_normals_with_quality(points_mm)
    return normals


def run_sam3(args):
    if not args.sam_python.is_file():
        raise FileNotFoundError(args.sam_python)
    if not args.sam_checkpoint.is_file():
        raise FileNotFoundError(args.sam_checkpoint)
    script = FILE_DIR / "run_sam3_segmentation.py"
    command = [
        str(args.sam_python),
        str(script),
        "--rgb",
        str(args.rgb),
        "--out-dir",
        str(args.out_dir),
        "--prompts",
        args.sam_prompts,
        "--checkpoint",
        str(args.sam_checkpoint),
        "--confidence-threshold",
        str(args.sam_confidence_threshold),
        "--mask-threshold",
        str(args.sam_mask_threshold),
    ]
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or "no subprocess output"
        raise RuntimeError(f"SAM3 segmentation failed (exit {result.returncode}):\n{details}")
    if result.stdout:
        print(result.stdout.rstrip())
    if result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    return args.out_dir / "foreground_mask.png"


def load_foreground_mask(path, expected_shape):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"could not read foreground mask: {path}")
    if mask.shape != expected_shape:
        raise ValueError(f"mask shape {mask.shape} does not match depth shape {expected_shape}")
    mask = mask > 0
    if not np.any(mask):
        raise ValueError("foreground mask is empty")
    return mask


def write_binary_mask_overlay(path, rgb, foreground):
    overlay = rgb.astype(np.float32).copy()
    color = np.asarray([42.0, 157.0, 143.0], dtype=np.float32)
    overlay[foreground] = overlay[foreground] * 0.55 + color * 0.45
    overlay = cv2.cvtColor(np.clip(overlay, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), overlay):
        raise RuntimeError(f"failed to write mask overlay: {path}")


def project_camera_points(points_mm, intrinsics):
    points_mm = np.asarray(points_mm, dtype=np.float64)
    z = points_mm[:, 2]
    valid = np.isfinite(points_mm).all(axis=1) & (z > 1e-6)
    u = np.full(points_mm.shape[0], np.nan, dtype=np.float64)
    v = np.full(points_mm.shape[0], np.nan, dtype=np.float64)
    u[valid] = intrinsics["fx"] * points_mm[valid, 0] / z[valid] + intrinsics["cx"]
    v[valid] = intrinsics["fy"] * points_mm[valid, 1] / z[valid] + intrinsics["cy"]
    return np.stack([u, v], axis=1), valid


def write_suction_rgb_overlay(path, rgb, predictions, intrinsics, topk):
    order = np.argsort(-predictions[:, 0])
    if topk > 0:
        order = order[:topk]
    visual = predictions[order]
    contact_uv, contact_valid = project_camera_points(visual[:, 1:4], intrinsics)
    normal_end_mm = visual[:, 1:4] + visual[:, 4:7] * 35.0
    normal_uv, normal_valid = project_camera_points(normal_end_mm, intrinsics)

    height, width = rgb.shape[:2]
    inside = (
        contact_valid
        & np.isfinite(contact_uv).all(axis=1)
        & (contact_uv[:, 0] >= 0)
        & (contact_uv[:, 0] < width)
        & (contact_uv[:, 1] >= 0)
        & (contact_uv[:, 1] < height)
    )
    if not np.any(inside):
        raise RuntimeError("no suction predictions project inside the RGB image")

    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Draw low scores first so high-confidence contacts remain visible.
    for index in np.flatnonzero(inside)[::-1]:
        score = float(np.clip(visual[index, 0], 0.0, 1.0))
        color = cv2.applyColorMap(
            np.asarray([[int(round(score * 255.0))]], dtype=np.uint8),
            cv2.COLORMAP_TURBO,
        )[0, 0]
        color = tuple(int(channel) for channel in color)
        center = tuple(np.rint(contact_uv[index]).astype(np.int32))
        if normal_valid[index] and np.isfinite(normal_uv[index]).all():
            endpoint = tuple(np.rint(normal_uv[index]).astype(np.int32))
            cv2.line(overlay, center, endpoint, (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(overlay, center, endpoint, color, 2, cv2.LINE_AA)
        cv2.circle(overlay, center, 7, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(overlay, center, 5, color, -1, cv2.LINE_AA)

    if not cv2.imwrite(str(path), overlay):
        raise RuntimeError(f"failed to write RGB suction overlay: {path}")
    return int(inside.sum())


class SuctionInferenceEngine:
    """Reusable legacy Diffusion-Suction or SuctionFlow-R inference engine."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="auto"):
        self.deterministic_runtime = configure_deterministic_inference()
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if isinstance(device, torch.device):
            self.device = device
        else:
            device_name = str(device)
            if device_name == "auto":
                device_name = "cuda" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device_name)
        self.checkpoint = checkpoint.resolve()
        checkpoint_header = torch.load(
            str(self.checkpoint), map_location="cpu", weights_only=False
        )
        self.model_family = checkpoint_header.get("model_family", "diffusion_suction")
        self.use_execution_critic = False
        self.default_gravity_camera = None
        self.last_model_timings = {}
        precision = os.environ.get("DIFFUSION_SUCTION_MODEL_PRECISION", "fp32")
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("model precision must be fp32, fp16 or bf16")
        if precision != "fp32" and (self.device.type != "cuda" or self.model_family == "suctionflow_r_v1"):
            raise ValueError("experimental model precision requires legacy CUDA inference")
        self.precision = precision
        self.query_grid = os.environ.get("DS_POINTNET_QUERY_GRID", "reference")
        if self.query_grid not in {"reference", "tiled"}:
            raise ValueError("DS_POINTNET_QUERY_GRID must be reference or tiled")
        if self.model_family == "suctionflow_r_v1":
            from models.suction_flow_checkpoint import load_suctionflow_checkpoint

            self.network, _, payload = load_suctionflow_checkpoint(
                str(self.checkpoint), map_location=self.device, apply_ema=True
            )
            self.network = self.network.to(self.device)
            self.epoch = int(payload["epoch"])
            self.score_space = payload["score_space"]
            checkpoint_gravity = payload.get("extra", {}).get(
                "parcel_gravity_camera"
            )
            if checkpoint_gravity is not None:
                self.default_gravity_camera = np.asarray(
                    checkpoint_gravity, dtype=np.float32
                )
            self.use_execution_critic = (
                payload.get("extra", {}).get("stage") == "execution_critic"
            )
        else:
            from models.model import dsnet, load_checkpoint

            self.network = dsnet(True, False).to(self.device)
            self.network, _, self.epoch = load_checkpoint(
                str(self.checkpoint), self.network, self.device
            )
            self.score_space = getattr(self.network, "score_space", "legacy_raw")
        self.network.eval()
        if self.score_space not in {
            "normalized_v1",
            "legacy_raw",
            "physical_probability_v1",
        }:
            raise ValueError(f"unsupported checkpoint score_space: {self.score_space}")

    def infer(
        self,
        points_mm,
        normals,
        seed,
        return_source_indices=False,
        gravity_camera=None,
        robot_state=None,
        rgb=None,
    ):
        if points_mm.shape != (TARGET_POINT_COUNT, 3):
            raise ValueError(
                f"points must have shape ({TARGET_POINT_COUNT}, 3), got {points_mm.shape}"
            )
        if normals.shape != points_mm.shape:
            raise ValueError(f"normal shape {normals.shape} does not match points {points_mm.shape}")

        torch.manual_seed(seed)
        np.random.seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        self.last_model_timings = {}

        point_tensor = torch.from_numpy(points_mm[None]).float().to(self.device)
        normal_tensor = torch.from_numpy(normals[None]).float().to(self.device)
        if self.model_family == "suctionflow_r_v1":
            rgb_tensor = None
            if self.network.config.use_rgb:
                colors = np.asarray(rgb, dtype=np.float32)
                if colors.shape != points_mm.shape:
                    raise ValueError(
                        "RGB-enabled SuctionFlow-R requires per-point rgb [16384,3]"
                    )
                if colors.max(initial=0.0) > 1.0:
                    colors = colors / 255.0
                if colors.min(initial=0.0) < 0.0 or colors.max(initial=0.0) > 1.0:
                    raise ValueError("per-point RGB must be in [0,1] or [0,255]")
                rgb_tensor = torch.from_numpy(colors[None]).to(self.device)
            if gravity_camera is None:
                if self.default_gravity_camera is None:
                    raise ValueError(
                        "SuctionFlow-R checkpoint has no default camera gravity; "
                        "provide gravity_camera or camera-to-robot calibration"
                    )
                gravity_camera = self.default_gravity_camera
            gravity = np.asarray(gravity_camera, dtype=np.float32)
            if gravity.shape != (3,) or not np.isfinite(gravity).all():
                raise ValueError("gravity_camera must contain three finite values")
            gravity /= max(float(np.linalg.norm(gravity)), 1e-8)
            gravity_tensor = torch.from_numpy(gravity[None]).to(self.device)
            robot_tensor = None
            if self.use_execution_critic and robot_state is not None:
                robot = np.asarray(robot_state, dtype=np.float32)
                expected = self.network.config.robot_state_dim
                if robot.shape != (expected,):
                    raise ValueError(
                        f"robot_state must contain {expected} values, got {robot.shape}"
                    )
                robot_tensor = torch.from_numpy(robot[None]).to(self.device)
            generator = torch.Generator(device=self.device).manual_seed(int(seed))
            with torch.no_grad():
                output = self.network(
                    point_tensor / 1000.0,
                    normal_tensor,
                    gravity_tensor,
                    rgb=rgb_tensor,
                    robot_state=robot_tensor,
                    mode="hybrid",
                    n_flow_candidates=self.network.config.flow_candidates,
                    flow_nfe=self.network.config.flow_nfe,
                    component_mask=torch.ones((1, 4), device=self.device),
                    generator=generator,
                    profile=True,
                )
            self.last_model_timings = dict(output.get("timing_seconds", {}))
            valid = output["fused_mask"][0]
            fused = output["fused_candidates"][0, valid]
            if fused.numel() == 0:
                raise RuntimeError("SuctionFlow-R produced no valid surface candidate")
            candidate_points_m = fused[:, 1:4]
            nearest_parts = []
            model_points_m = point_tensor / 1000.0
            for start in range(0, len(candidate_points_m), 128):
                nearest_parts.append(
                    torch.cdist(
                        candidate_points_m[None, start : start + 128], model_points_m
                    )[0].argmin(dim=-1)
                )
            nearest = torch.cat(nearest_parts)
            components = output["dense_components"][0, nearest]
            candidates = torch.cat(
                (fused[:, :1], candidate_points_m * 1000.0, fused[:, 4:7]), dim=-1
            )
            candidates = candidates.detach().cpu().numpy().astype(np.float32)
            components = components.detach().cpu().numpy().astype(np.float32)
            source_indices = nearest.detach().cpu().numpy().astype(np.int64)
            result = (
                candidates,
                components,
                int(self.epoch),
                self.score_space,
            )
            if return_source_indices:
                return (*result, source_indices)
            return result

        zeros = torch.zeros(
            (1, TARGET_POINT_COUNT), dtype=torch.float32, device=self.device
        )
        labels = {
            "suction_or": normal_tensor,
            "suction_seal_scores": zeros,
            "suction_wrench_scores": zeros,
            "suction_feasibility_scores": zeros,
            "individual_object_size_lable": zeros,
        }
        with torch.no_grad(), torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16 if self.precision == "bf16" else torch.float16,
            enabled=self.precision != "fp32",
        ):
            prediction, _ = self.network({
                "point_clouds": point_tensor, "labels": labels,
                "profile_inference": os.environ.get("DIFFUSION_SUCTION_PROFILE_MODEL") == "1",
            })
        self.last_model_timings = dict(getattr(self.network, "last_inference_timings", {}))
        if self.score_space == "normalized_v1":
            prediction = torch.clamp(self.network.denormalize_scores(prediction), 0.0, 1.0)
        components = prediction[0].detach().cpu().numpy().astype(np.float32)
        scores = np.prod(components, axis=1).astype(np.float32)
        candidates = np.concatenate(
            [scores[:, None], points_mm, normals], axis=1
        ).astype(np.float32)
        finite = np.all(np.isfinite(candidates), axis=1)
        result = (
            candidates[finite],
            components[finite],
            int(self.epoch),
            self.score_space,
        )
        if return_source_indices:
            return (*result, np.flatnonzero(finite).astype(np.int64))
        return result


def infer_suctions(
    points_mm,
    normals,
    checkpoint,
    device,
    seed,
    return_source_indices=False,
    gravity_camera=None,
    robot_state=None,
    rgb=None,
):
    """Compatibility wrapper for one-shot callers."""
    return SuctionInferenceEngine(checkpoint, device).infer(
        points_mm,
        normals,
        seed,
        return_source_indices=return_source_indices,
        gravity_camera=gravity_camera,
        robot_state=robot_state,
        rgb=rgb,
    )


def quaternion_xyzw_to_matrix(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError("quaternion_xyzw must contain four values")
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion_xyzw must contain only finite values")
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        raise ValueError("quaternion_xyzw must be non-zero")
    x, y, z, w = quaternion / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_predictions_to_robot(predictions, transform_path):
    transform = (
        transform_path
        if isinstance(transform_path, dict)
        else read_json(Path(transform_path))
    )
    if "translation_m" not in transform or "quaternion_xyzw" not in transform:
        raise KeyError("extrinsic JSON requires translation_m and quaternion_xyzw")
    translation_m = np.asarray(transform["translation_m"], dtype=np.float64)
    if translation_m.shape != (3,):
        raise ValueError("translation_m must contain three values")
    if not np.all(np.isfinite(translation_m)):
        raise ValueError("translation_m must contain only finite values")
    rotation = quaternion_xyzw_to_matrix(transform["quaternion_xyzw"])

    output = predictions.copy()
    output[:, 1:4] = (predictions[:, 1:4] @ rotation.T) + translation_m * 1000.0
    output[:, 4:7] = predictions[:, 4:7] @ rotation.T
    output[:, 4:7] /= np.maximum(np.linalg.norm(output[:, 4:7], axis=1, keepdims=True), 1e-8)
    return output.astype(np.float32)


def save_prediction_npz(path, predictions, frame):
    np.savez_compressed(
        path,
        predictions=predictions.astype(np.float32),
        columns=np.asarray(["score", "x", "y", "z", "nx", "ny", "nz"]),
        frame=np.asarray(frame),
        position_unit=np.asarray("mm"),
    )


def write_scene_cloud(path, points_mm, colors, normals=None):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points_mm))
    cloud.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64)
        if normals.shape != np.asarray(points_mm).shape or not np.isfinite(normals).all():
            raise ValueError("scene-cloud normals must be finite and match points")
        magnitude = np.linalg.norm(normals, axis=1, keepdims=True)
        if np.any(magnitude <= 1.0e-8):
            raise ValueError("scene-cloud normals must be nonzero")
        cloud.normals = o3d.utility.Vector3dVector(normals / magnitude)
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise RuntimeError(f"failed to write point cloud: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=Path)
    parser.add_argument("--camera-params", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--camera-to-robot-json", type=Path)
    parser.add_argument("--out-dir", type=Path, default=REPO_DIR / "test_previews" / "rgbd_deployment")
    parser.add_argument("--sam-prompts", default="package,box")
    parser.add_argument("--sam-python", type=Path, default=DEFAULT_SAM_PYTHON)
    parser.add_argument("--sam-checkpoint", type=Path, default=DEFAULT_SAM_CHECKPOINT)
    parser.add_argument("--sam-confidence-threshold", type=float, default=0.5)
    parser.add_argument("--sam-mask-threshold", type=float, default=0.5)
    parser.add_argument(
        "--foreground-mask",
        type=Path,
        help="Reuse an existing binary mask instead of running SAM3",
    )
    parser.add_argument("--nms-distance-mm", type=float, default=20.0)
    parser.add_argument("--nms-angle-deg", type=float, default=180.0)
    parser.add_argument("--visualization-topk", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20260707)
    parser.add_argument(
        "--fps-candidate-count",
        type=int,
        default=DEFAULT_FPS_CANDIDATE_COUNT,
        help="Maximum dense points retained before FPS (default: 20480).",
    )
    parser.add_argument(
        "--sampling-mode",
        choices=SAMPLING_MODES,
        default="balanced_fps",
        help=(
            "balanced_fps preserves the current 20480-to-16384 FPS path; "
            "direct_random selects 16384 points directly and skips FPS."
        ),
    )
    parser.add_argument(
        "--point-shuffle-seed",
        type=int,
        help="Shuffle sampled points before inference like the official dataset transform; defaults to --seed.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    started = time.perf_counter()
    for path in (args.rgb, args.depth, args.camera_params, args.checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.camera_to_robot_json is not None and not args.camera_to_robot_json.is_file():
        raise FileNotFoundError(args.camera_to_robot_json)
    if args.nms_distance_mm <= 0:
        raise ValueError("--nms-distance-mm must be positive")
    if args.fps_candidate_count < TARGET_POINT_COUNT:
        raise ValueError(
            f"--fps-candidate-count must be at least {TARGET_POINT_COUNT}"
        )
    if not 0 <= args.nms_angle_deg <= 180:
        raise ValueError("--nms-angle-deg must be in [0, 180]")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    rgb = read_rgb_uint8(args.rgb)
    depth = read_depth(args.depth)
    if rgb.shape[:2] != depth.shape:
        raise ValueError(
            f"RGB shape {rgb.shape[:2]} does not match depth shape {depth.shape}; "
            "depth must be aligned to RGB"
        )

    sam_started = time.perf_counter()
    mask_path = args.foreground_mask or run_sam3(args)
    foreground = load_foreground_mask(mask_path, depth.shape)
    mask_overlay_path = args.out_dir / "mask_overlay.png"
    if args.foreground_mask is not None:
        write_binary_mask_overlay(mask_overlay_path, rgb, foreground)
    sam_seconds = time.perf_counter() - sam_started

    params = read_json(args.camera_params)
    raw_points, pixels, depth_encoding = depth_to_points_mm(depth, foreground, params)
    sample_started = time.perf_counter()
    indices, normals, normal_metrics, sampling_timings = sample_points_and_normals(
        raw_points,
        TARGET_POINT_COUNT,
        device,
        args.seed,
        candidate_count=sampling_candidate_count(
            args.sampling_mode,
            TARGET_POINT_COUNT,
            args.fps_candidate_count,
        ),
    )
    points_mm = raw_points[indices]
    sampled_pixels = pixels[indices]
    colors = rgb[sampled_pixels[:, 1], sampled_pixels[:, 0]]
    point_shuffle_seed = args.seed if args.point_shuffle_seed is None else args.point_shuffle_seed
    permutation = np.random.default_rng(point_shuffle_seed).permutation(TARGET_POINT_COUNT)
    points_mm = points_mm[permutation]
    normals = normals[permutation]
    colors = colors[permutation]
    normal_metrics = {
        name: values[permutation] for name, values in normal_metrics.items()
    }
    preprocess_seconds = time.perf_counter() - sample_started

    inference_started = time.perf_counter()
    gravity_camera = None
    if args.camera_to_robot_json is not None:
        camera_to_robot = read_json(args.camera_to_robot_json)
        gravity_camera = quaternion_xyzw_to_matrix(
            camera_to_robot["quaternion_xyzw"]
        ).T @ np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    candidates, components, checkpoint_epoch, score_space, source_indices = infer_suctions(
        points_mm,
        normals,
        args.checkpoint,
        device,
        args.seed,
        return_source_indices=True,
        gravity_camera=gravity_camera,
        rgb=colors,
    )
    inference_seconds = time.perf_counter() - inference_started
    nms_predictions, nms_indices = nms_suction(
        candidates,
        distance_threshold=args.nms_distance_mm,
        angle_threshold=np.deg2rad(args.nms_angle_deg),
        return_indices=True,
    )
    nms_predictions = np.asarray(nms_predictions, dtype=np.float32)
    if nms_predictions.ndim != 2 or nms_predictions.shape[1] != 7 or len(nms_predictions) == 0:
        raise RuntimeError(f"NMS produced invalid predictions: {nms_predictions.shape}")

    camera_path = args.out_dir / "suction_predictions_camera.npz"
    save_prediction_npz(camera_path, nms_predictions, "camera")
    prediction_source_indices = source_indices[nms_indices]
    prediction_normal_metrics = {
        name: values[prediction_source_indices]
        for name, values in normal_metrics.items()
    }
    normal_quality_path = args.out_dir / "suction_normal_quality.npz"
    np.savez_compressed(normal_quality_path, **prediction_normal_metrics)

    robot_path = None
    warnings = []
    component_min = components.min(axis=0)
    component_max = components.max(axis=0)
    if np.any(component_min < -1e-3) or np.any(component_max > 1.0 + 1e-3):
        warnings.append(
            "checkpoint produced score components outside [0, 1]; this legacy checkpoint is not "
            "reliable for the current scene"
        )
    if args.camera_to_robot_json is not None:
        robot_predictions = transform_predictions_to_robot(
            nms_predictions,
            args.camera_to_robot_json,
        )
        robot_path = args.out_dir / "suction_predictions_robot.npz"
        save_prediction_npz(robot_path, robot_predictions, "robot")
    else:
        warnings.append(
            "camera-to-robot extrinsic was not provided; robot-frame predictions were not generated"
        )

    scene_path = args.out_dir / "scene_points.ply"
    suction_path = args.out_dir / "suction_cylinders_topk.ply"
    preview_path = args.out_dir / "suction_3d_preview.png"
    rgb_overlay_path = args.out_dir / "suction_rgb_overlay.png"
    write_scene_cloud(scene_path, points_mm, colors, normals)
    order = np.argsort(-nms_predictions[:, 0])
    if args.visualization_topk > 0:
        order = order[: args.visualization_topk]
    visual = nms_predictions[order]
    mesh = make_suction_mesh(visual[:, 1:4], visual[:, 4:7], visual[:, 0])
    if not o3d.io.write_triangle_mesh(str(suction_path), mesh):
        raise RuntimeError(f"failed to write suction mesh: {suction_path}")
    write_preview_png(
        points_mm,
        visual[:, 1:4],
        visual[:, 4:7],
        visual[:, 0],
        str(preview_path),
        title="Diffusion-Suction predictions on RGB-D point cloud",
    )
    projected_suction_count = write_suction_rgb_overlay(
        rgb_overlay_path,
        rgb,
        nms_predictions,
        camera_intrinsics(params),
        args.visualization_topk,
    )

    metadata = {
        "inputs": {
            "rgb": str(args.rgb.resolve()),
            "depth": str(args.depth.resolve()),
            "camera_params": str(args.camera_params.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "camera_to_robot_json": (
                str(args.camera_to_robot_json.resolve()) if args.camera_to_robot_json else None
            ),
        },
        "frames": {
            "camera_predictions": {"frame": "camera", "position_unit": "mm"},
            "robot_predictions": (
                {"frame": "robot", "position_unit": "mm"} if robot_path else None
            ),
        },
        "segmentation": {
            "prompts": [item.strip() for item in args.sam_prompts.split(",") if item.strip()],
            "foreground_mask": str(mask_path.resolve()),
            "foreground_pixels": int(foreground.sum()),
            "source": "provided_mask" if args.foreground_mask else "sam3",
        },
        "point_cloud": {
            "raw_foreground_points": int(raw_points.shape[0]),
            "sampling_mode": args.sampling_mode,
            "fps_candidate_points": sampling_timings["candidate_points"],
            "fps_applied": sampling_timings["fps_applied"],
            "sampled_points": int(points_mm.shape[0]),
            "depth_encoding": depth_encoding,
            "model_position_unit": "mm",
            "normal_radius_mm": 15.0,
            "normal_estimation_source_points": sampling_timings["candidate_points"],
            "normal_quality_mean": float(
                np.mean(prediction_normal_metrics["quality"])
            ),
            "point_shuffle_seed": point_shuffle_seed,
        },
        "inference": {
            "checkpoint_epoch": checkpoint_epoch,
            "checkpoint_score_space": score_space,
            "seed": args.seed,
            "score_formula": (
                "0.75 * official_geometric_quality + 0.25 * robust_quality"
                if score_space == "physical_probability_v1"
                else "seal * wrench * feasibility * individual_object_size"
            ),
            "score_component_min": component_min.astype(float).tolist(),
            "score_component_max": component_max.astype(float).tolist(),
            "candidate_count_before_nms": int(candidates.shape[0]),
            "candidate_count_after_nms": int(nms_predictions.shape[0]),
            "nms_distance_mm": args.nms_distance_mm,
            "nms_angle_deg": args.nms_angle_deg,
        },
        "outputs": {
            "camera_predictions": str(camera_path.resolve()),
            "robot_predictions": str(robot_path.resolve()) if robot_path else None,
            "normal_quality": str(normal_quality_path.resolve()),
            "scene_points": str(scene_path.resolve()),
            "suction_mesh": str(suction_path.resolve()),
            "preview": str(preview_path.resolve()),
            "mask_overlay": str(mask_overlay_path.resolve()),
            "rgb_suction_overlay": str(rgb_overlay_path.resolve()),
            "rgb_suction_overlay_count": projected_suction_count,
        },
        "timing_seconds": {
            "segmentation": sam_seconds,
            "point_cloud_and_normals": preprocess_seconds,
            "fps": sampling_timings["fps"],
            "normals": sampling_timings["normals"],
            "parallel_fps_and_normals": sampling_timings["parallel_sampling"],
            "fps_candidate_points": sampling_timings["candidate_points"],
            "model_inference": inference_seconds,
            "total": time.perf_counter() - started,
        },
        "warnings": warnings,
    }
    metadata_path = args.out_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=True)

    print(f"camera_predictions={camera_path}")
    if robot_path:
        print(f"robot_predictions={robot_path}")
    print(f"scene_points={scene_path}")
    print(f"suction_mesh={suction_path}")
    print(f"preview={preview_path}")
    print(f"rgb_suction_overlay={rgb_overlay_path}")
    print(f"metadata={metadata_path}")
    print(
        f"points={len(points_mm)} candidates={len(candidates)} "
        f"after_nms={len(nms_predictions)}"
    )


if __name__ == "__main__":
    main()
