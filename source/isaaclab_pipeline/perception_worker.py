#!/usr/bin/env python3
"""Persistent RGB-D perception worker for the IsaacLab depalletizing demo."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import subprocess
import sys
import threading
import tempfile
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


REPO_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_DIR / "train" / "tools" / "aaaa"
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_DIR))

from export_suction_visualization import make_suction_mesh, write_preview_png
from infer_from_rgbd import (
    DEFAULT_CHECKPOINT,
    DEFAULT_FPS_CANDIDATE_COUNT,
    DEFAULT_SAM_CHECKPOINT,
    DEFAULT_SAM_PYTHON,
    TARGET_POINT_COUNT,
    SuctionInferenceEngine,
    camera_intrinsics,
    depth_to_points_mm,
    load_foreground_mask,
    read_depth,
    read_json,
    read_rgb_uint8,
    quaternion_xyzw_to_matrix,
    sample_points_and_normals,
    sampling_candidate_count,
    save_prediction_npz,
    transform_predictions_to_robot,
    write_binary_mask_overlay,
    write_scene_cloud,
    write_suction_rgb_overlay,
)
from suction_nms import nms_suction
from isaaclab_pipeline.geometry import (
    camera_points_to_robot_m,
    workspace_point_mask,
)
from isaaclab_pipeline.perception_geometry import (
    build_instance_obbs,
    build_sparse_instance_obbs,
    estimate_support_plane,
    points_inside_oriented_boxes,
)
from isaaclab_pipeline.benchmark_corruptions import (
    corrupt_points_mm,
    perturb_extrinsic,
)
from isaaclab_pipeline.perception_fast_geometry import (
    workspace_xy_mask,
    CachedProjector, CheckedSupportPlane, workspace_roi,
)


PROTOCOL_PREFIX = "DS_JSON:"
SAM_PROTOCOL_PREFIX = "SAM3_JSON:"
def emit(payload):
    print(PROTOCOL_PREFIX + json.dumps(payload, ensure_ascii=True), flush=True)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


class Sam3WorkerClient:
    def __init__(
        self,
        python,
        checkpoint,
        device,
        confidence_threshold=0.2,
        startup_timeout=180.0,
    ):
        self.output_mode = os.environ.get("DIFFUSION_SUCTION_PERCEPTION_OUTPUT_MODE", "lean")
        if self.output_mode not in {"lean", "debug"}:
            raise ValueError("perception output mode must be lean or debug")
        worker_env = os.environ.copy()
        worker_env["SAM3_OUTPUT_MODE"] = self.output_mode
        command = [
            str(python),
            os.environ.get("SAM3_WORKER_SCRIPT", str(TOOLS_DIR / "sam3_worker.py")),
            "--checkpoint",
            str(checkpoint),
            "--device",
            device,
            "--confidence-threshold",
            str(float(confidence_threshold)),
        ]
        self.process = subprocess.Popen(
            command,
            env=worker_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        self.output_queue = queue.Queue()
        self.output_thread = threading.Thread(target=self._pump_output, daemon=True)
        self.output_thread.start()
        ready = self._read_message(startup_timeout)
        if ready.get("type") != "ready":
            raise RuntimeError(f"SAM3 worker did not become ready: {ready}")
        self.pid = int(ready["pid"])
        self.ready = ready

    def _pump_output(self):
        if self.process.stdout is None:
            return
        for line in self.process.stdout:
            self.output_queue.put(line.rstrip("\n"))
        self.output_queue.put(None)

    def _read_message(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.output_queue.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError(f"SAM3 worker exited with {self.process.poll()}")
            if line.startswith(SAM_PROTOCOL_PREFIX):
                return json.loads(line[len(SAM_PROTOCOL_PREFIX) :])
            print(f"[sam3] {line}", file=sys.stderr, flush=True)
        raise TimeoutError(f"timed out waiting {timeout:.1f}s for SAM3 worker")

    def segment(
        self,
        request_id,
        rgb,
        out_dir,
        prompts,
        timeout=60.0,
        confidence_threshold=None,
        rgb_array=None,
    ):
        if self.process.stdin is None:
            raise RuntimeError("SAM3 worker stdin is unavailable")
        payload = {
            "id": request_id,
            "rgb": str(Path(rgb).resolve()),
            "out_dir": str(Path(out_dir).resolve()),
            "prompts": prompts,
        }
        if confidence_threshold is not None:
            payload["confidence_threshold"] = float(confidence_threshold)
        exchange = None
        try:
            if self.output_mode == "lean":
                exchange = tempfile.TemporaryDirectory(prefix="piper-sam-", dir="/dev/shm")
                payload["out_dir"] = exchange.name
            if rgb_array is not None:
                if exchange is None:
                    exchange = tempfile.TemporaryDirectory(prefix="piper-sam-", dir="/dev/shm")
                rgb_exchange = Path(exchange.name) / "rgb.npy"
                np.save(rgb_exchange, rgb_array, allow_pickle=False)
                payload["rgb_npy"] = str(rgb_exchange)
            self.process.stdin.write(json.dumps(payload) + "\n")
            self.process.stdin.flush()
            response = self._read_message(timeout)
            if response.get("id") != request_id:
                raise RuntimeError(f"SAM3 response id mismatch: {response}")
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "SAM3 segmentation failed"))
            if self.output_mode == "lean":
                with np.load(response["instances"], allow_pickle=False) as data:
                    response["_instances"] = {k: data[k] for k in data.files}
                response["_foreground"] = response["_instances"]["masks"].any(axis=0)
                for key in ("instances", "foreground_mask", "overlay"):
                    response[key] = None
                response["transport"] = "uncompressed_npz_tmpfs"
            return response
        finally:
            if exchange is not None:
                exchange.cleanup()

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            if self.process.stdin is not None:
                self.process.stdin.write(
                    json.dumps({"id": "shutdown", "command": "shutdown"}) + "\n"
                )
                self.process.stdin.flush()
            self.process.wait(timeout=5)
        except Exception:
            self.process.terminate()


class PerceptionService:
    def __init__(self, args):
        self.args = args
        self.projector = CachedProjector()
        self.support_cache = CheckedSupportPlane()
        # Deployment-only default; training and standalone extensions retain
        # their original launch policy. Keep a runtime reference switch.
        os.environ.setdefault("DS_POINTNET_QUERY_GRID", "tiled")
        self.model = SuctionInferenceEngine(args.checkpoint, args.device)
        self.sam = Sam3WorkerClient(
            args.sam_python,
            args.sam_checkpoint,
            args.sam_device,
            confidence_threshold=args.sam_confidence_threshold,
            startup_timeout=args.startup_timeout,
        )
        self.visualization_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="suction-preview"
        )
        self.sam_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="sam3-request"
        )
        self.model_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="suction-model")
        self.model_future = None
        self.sam_future = None
        self.visualization_futures = []

    def _reap_visualizations(self):
        pending = []
        for future in self.visualization_futures:
            if future.done():
                future.result()
            else:
                pending.append(future)
        self.visualization_futures = pending

    def _segment_timed(self, *args, **kwargs):
        started = time.perf_counter()
        response = self.sam.segment(*args, **kwargs)
        return response, time.perf_counter() - started

    def _infer_points(
        self,
        request,
        raw_points,
        pixels,
        rgb,
        extrinsic,
        static_exclusion_boxes,
        static_exclusion_margin_m,
    ):
        preprocess_started = time.perf_counter()
        seed = int(request.get("seed", self.args.seed))
        sampling_mode = str(request.get("sampling_mode", "balanced_fps"))
        fps_candidate_count = sampling_candidate_count(
            sampling_mode,
            TARGET_POINT_COUNT,
            int(request.get("fps_candidate_count", DEFAULT_FPS_CANDIDATE_COUNT)),
        )
        indices, normals, normal_metrics, sampling_timings = sample_points_and_normals(
            raw_points,
            TARGET_POINT_COUNT,
            self.model.device,
            seed,
            candidate_count=fps_candidate_count,
        )
        points_mm = raw_points[indices]
        sampled_pixels = pixels[indices]
        colors = rgb[sampled_pixels[:, 1], sampled_pixels[:, 0]]
        shuffle_seed = int(request.get("point_shuffle_seed", seed))
        permutation = np.random.default_rng(shuffle_seed).permutation(TARGET_POINT_COUNT)
        points_mm = points_mm[permutation]
        normals = normals[permutation]
        colors = colors[permutation]
        normal_metrics = {
            name: values[permutation] for name, values in normal_metrics.items()
        }
        preprocess_seconds = time.perf_counter() - preprocess_started

        inference_started = time.perf_counter()
        gravity_camera = None
        if extrinsic is not None:
            camera_to_robot_rotation = quaternion_xyzw_to_matrix(
                extrinsic["quaternion_xyzw"]
            )
            gravity_camera = camera_to_robot_rotation.T @ np.asarray(
                [0.0, 0.0, -1.0], dtype=np.float64
            )
        candidates, components, epoch, score_space, source_indices = self.model.infer(
            points_mm,
            normals,
            seed,
            return_source_indices=True,
            gravity_camera=gravity_camera,
            robot_state=request.get("robot_state"),
            rgb=colors,
        )
        inference_seconds = time.perf_counter() - inference_started
        model_stage_timings = dict(self.model.last_model_timings)
        nms_distance = float(request.get("nms_distance_mm", 20.0))
        nms_angle_deg = float(request.get("nms_angle_deg", 180.0))
        predictions, nms_indices = nms_suction(
            candidates,
            distance_threshold=nms_distance,
            angle_threshold=np.deg2rad(nms_angle_deg),
            return_indices=True,
        )
        predictions = np.asarray(predictions, dtype=np.float32)
        if predictions.ndim != 2 or predictions.shape[1] != 7 or len(predictions) == 0:
            raise RuntimeError(f"NMS produced invalid predictions: {predictions.shape}")
        prediction_source_indices = source_indices[nms_indices]
        static_candidate_excluded = 0
        if static_exclusion_boxes and extrinsic is not None:
            robot_prediction_points = camera_points_to_robot_m(
                predictions[:, 1:4], extrinsic
            )
            static_candidate_keep = ~points_inside_oriented_boxes(
                robot_prediction_points,
                static_exclusion_boxes,
                margin_m=static_exclusion_margin_m,
            )
            static_candidate_excluded = int(np.count_nonzero(~static_candidate_keep))
            predictions = predictions[static_candidate_keep]
            prediction_source_indices = prediction_source_indices[static_candidate_keep]
        if len(predictions) == 0:
            raise RuntimeError("all suction candidates lie on static fixture geometry")
        prediction_normal_metrics = {
            name: values[prediction_source_indices]
            for name, values in normal_metrics.items()
        }
        postprocess_seconds = time.perf_counter() - inference_started - inference_seconds
        return {
            "branch_started_at": preprocess_started,
            "branch_finished_at": time.perf_counter(),
            "seed": seed,
            "sampling_mode": sampling_mode,
            "sampling_timings": sampling_timings,
            "points_mm": points_mm,
            "normals": normals,
            "colors": colors,
            "normal_metrics": normal_metrics,
            "shuffle_seed": shuffle_seed,
            "preprocess_seconds": preprocess_seconds,
            "candidates": candidates,
            "components": components,
            "epoch": epoch,
            "score_space": score_space,
            "predictions": predictions,
            "prediction_normal_metrics": prediction_normal_metrics,
            "inference_seconds": inference_seconds,
            "model_stage_timings": model_stage_timings,
            "nms_distance": nms_distance,
            "nms_angle_deg": nms_angle_deg,
            "static_candidate_excluded": static_candidate_excluded,
            "postprocess_seconds": postprocess_seconds,
        }

    def process(self, request):
        # A failed SAM/geometry request must not leave model work touching
        # reusable buffers or RNG state when the next request begins.
        self.model_future = None
        self.sam_future = None
        try:
            return self._process(request)
        finally:
            for future in (self.model_future, self.sam_future):
                if future is not None:
                    future.exception()

    def _process(self, request):
        self._reap_visualizations()
        started = time.perf_counter()
        schedule = request.get("perception_schedule", os.environ.get("PIPER_PERCEPTION_SCHEDULE", "overlap"))
        if schedule not in {"overlap", "reference"}:
            raise ValueError("perception_schedule must be overlap or reference")
        lean_outputs = self.sam.output_mode == "lean"
        geometry_mode = request.get("geometry_mode", os.environ.get("PIPER_GEOMETRY_MODE", "fast"))
        if geometry_mode not in {"reference", "fast", "cached"}:
            raise ValueError("geometry_mode must be reference, fast or cached")
        if any(float((request.get("depth_corruption") or {}).get(k, 0)) != 0
               for k in ("noise_std_mm", "hole_rate", "edge_erosion_px", "local_dropout_regions")):
            geometry_mode = "reference"
        geometry_profile = {"mode": geometry_mode}
        if "benchmark_geometry_seed" in request:
            o3d.utility.random.seed(int(request["benchmark_geometry_seed"]))
        request_id = str(request["id"])
        out_dir = Path(request["out_dir"]).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = Path(request["rgb"]).resolve()
        depth_path = Path(request.get("depth_npy", request.get("depth"))).resolve()
        for path in (rgb_path, depth_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        params_value = request["camera_params"]
        params = read_json(Path(params_value)) if isinstance(params_value, str) else params_value
        extrinsic = request.get("camera_to_robot")
        if isinstance(extrinsic, str):
            extrinsic = read_json(Path(extrinsic))
        calibration_shift = request.get("calibration_shift") or {}
        if extrinsic is not None and calibration_shift:
            extrinsic = perturb_extrinsic(
                extrinsic,
                translation_mm=float(calibration_shift.get("translation_mm", 0.0)),
                rotation_deg=float(calibration_shift.get("rotation_deg", 0.0)),
                seed=int(calibration_shift.get("seed", request.get("seed", self.args.seed))),
            )
        rgb = read_rgb_uint8(rgb_path)
        depth = (np.load(depth_path, mmap_mode="r", allow_pickle=False)
                 if geometry_mode != "reference" and depth_path.suffix.lower() == ".npy"
                 else read_depth(depth_path))
        if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.number):
            raise ValueError("Depth must be a numeric 2D image")
        if rgb.shape[:2] != depth.shape:
            raise ValueError(f"RGB shape {rgb.shape[:2]} != depth shape {depth.shape}")
        geometry_profile["input_read"] = time.perf_counter() - started

        workspace_bounds = request.get("workspace_bounds_robot_m")
        foreground_value = request.get("foreground_mask")
        model_foreground_source = str(
            request.get("model_foreground_source", "sam3")
        )
        if model_foreground_source not in {"sam3", "geometry"}:
            raise ValueError(
                "model_foreground_source must be either 'sam3' or 'geometry'"
            )
        if model_foreground_source == "geometry" and workspace_bounds is None:
            raise ValueError(
                "geometry model foreground requires workspace_bounds_robot_m"
            )
        prompts = request.get("sam_prompts", ["package", "box", "parcel"])
        if isinstance(prompts, str):
            prompts = [item.strip() for item in prompts.split(",") if item.strip()]
        attempt_specs = [
            ("primary", prompts, float(request.get("sam_confidence_threshold", 0.2))),
            (
                "fallback",
                ["object", "parcel", "package", "box"],
                float(request.get("sam_fallback_confidence_threshold", 0.1)),
            ),
        ]
        sam_future = None
        if not foreground_value:
            _, primary_prompts, primary_threshold = attempt_specs[0]
            sam_future = self.sam_executor.submit(
                self._segment_timed,
                request_id,
                rgb_path,
                out_dir,
                primary_prompts,
                timeout=float(request.get("sam_timeout", self.args.request_timeout)),
                confidence_threshold=primary_threshold,
                rgb_array=rgb if geometry_mode != "reference" else None,
            )
            self.sam_future = sam_future

        static_exclusion_boxes = request.get("static_exclusion_boxes_robot_m", [])
        static_exclusion_margin_m = float(
            request.get("static_exclusion_margin_m", 0.0)
        )
        exclude_static_depth_points = bool(
            request.get("exclude_static_depth_points", False)
        )
        projection_started = time.perf_counter()
        roi = (0, 0, depth.shape[1], depth.shape[0])
        if geometry_mode != "reference":
            roi = workspace_roi(depth.shape, camera_intrinsics(params), extrinsic, workspace_bounds)
            all_points_mm, all_pixels, depth_encoding = self.projector.project(
                depth, params, camera_intrinsics(params), roi)
        else:
            depth_valid = np.isfinite(depth) & (depth > 0)
            all_points_mm, all_pixels, depth_encoding = depth_to_points_mm(depth, depth_valid, params)
        geometry_profile["projection"] = time.perf_counter() - projection_started
        geometry_profile["roi_xyxy"] = roi
        geometry_profile["projected_points"] = len(all_points_mm)
        depth_corruption = request.get("depth_corruption") or {}
        depth_corruption_record = None
        if depth_corruption:
            all_points_mm, all_pixels, depth_corruption_record = corrupt_points_mm(
                all_points_mm,
                all_pixels,
                noise_std_mm=float(depth_corruption.get("noise_std_mm", 0.0)),
                hole_rate=float(depth_corruption.get("hole_rate", 0.0)),
                edge_erosion_px=int(depth_corruption.get("edge_erosion_px", 0)),
                local_dropout_regions=int(
                    depth_corruption.get("local_dropout_regions", 0)
                ),
                local_dropout_radius_px=int(
                    depth_corruption.get("local_dropout_radius_px", 0)
                ),
                seed=int(depth_corruption.get("seed", request.get("seed", self.args.seed))),
            )
        support_plane = None
        workspace_occupancy_points = None
        static_excluded_workspace_points = 0
        point_image_robot = None
        sparse_obb_points = None
        if workspace_bounds is not None:
            if extrinsic is None:
                raise ValueError("workspace filtering requires camera_to_robot")
            transform_started = time.perf_counter()
            all_points_robot = camera_points_to_robot_m(all_points_mm, extrinsic)
            geometry_profile["robot_transform"] = time.perf_counter() - transform_started
            minimum = np.asarray(workspace_bounds["min"], dtype=np.float64)
            maximum = np.asarray(workspace_bounds["max"], dtype=np.float64)
            workspace_xy_keep = workspace_xy_mask(all_points_robot, minimum, maximum)
            dynamic_boxes = request.get("dynamic_exclusion_boxes_robot_m", [])
            if dynamic_boxes:
                dynamic_inside = points_inside_oriented_boxes(all_points_robot, dynamic_boxes, margin_m=0.)
                workspace_xy_keep &= ~dynamic_inside
                geometry_profile["dynamic_excluded_points"] = int(np.count_nonzero(dynamic_inside))
            support_keep = workspace_xy_keep & (all_points_robot[:, 2] >= 0.10)
            plane_started = time.perf_counter()
            if geometry_mode == "cached":
                support_plane, cache_record = self.support_cache.estimate(
                    all_points_robot[support_keep], [extrinsic, params, workspace_bounds])
                geometry_profile["support_cache"] = cache_record
            else:
                support_plane = estimate_support_plane(all_points_robot[support_keep])
            geometry_profile["support_plane"] = time.perf_counter() - plane_started
            plane = np.asarray(support_plane["plane_abcd"], dtype=np.float64)
            plane_normal = plane[:3] / np.linalg.norm(plane[:3])
            support_clearance_m = float(request.get("support_clearance_m", 0.015))
            signed_support_distance = all_points_robot @ plane_normal + plane[3]
            static_started = time.perf_counter()
            if geometry_mode != "reference":
                static_domain = workspace_xy_keep & (all_points_robot[:, 2] >= min(0.10, minimum[2]))
                static_inside = np.zeros(len(all_points_robot), dtype=bool)
                static_inside[static_domain] = points_inside_oriented_boxes(
                    all_points_robot[static_domain], static_exclusion_boxes, margin_m=static_exclusion_margin_m)
            else:
                static_inside = points_inside_oriented_boxes(
                    all_points_robot, static_exclusion_boxes, margin_m=static_exclusion_margin_m)
            geometry_profile["static_fixtures"] = time.perf_counter() - static_started
            static_exclusion_keep = (
                ~static_inside
                if exclude_static_depth_points
                else np.ones(len(all_points_robot), dtype=bool)
            )
            static_excluded_workspace_points = int(
                np.count_nonzero(support_keep & static_inside)
            )
            workspace_occupancy_points = int(
                np.count_nonzero(
                    support_keep
                    & (signed_support_distance > support_clearance_m)
                    & (all_points_robot[:, 2] <= maximum[2])
                    & static_exclusion_keep
                )
            )
            # Instance OBBs must be fitted to the same object-above-support
            # depth used for the Diffusion-Suction input. Keeping the slope
            # pixels here lets a singleton SAM mask become a chute-sized OBB.
            workspace_depth_keep = support_keep & (
                all_points_robot[:, 2] >= minimum[2]
            ) & (signed_support_distance > support_clearance_m) & static_exclusion_keep
            validation_geometry_keep = (
                workspace_xy_keep & (all_points_robot[:, 2] >= minimum[2])
                & (signed_support_distance > support_clearance_m) & static_exclusion_keep
            )
            workspace_pixels = all_pixels[workspace_depth_keep]
            if lean_outputs:
                sparse_obb_points = all_points_robot[workspace_depth_keep]
            else:
                point_image_robot = np.full((*depth.shape, 3), np.nan, dtype=np.float32)
                point_image_robot[
                    workspace_pixels[:, 1], workspace_pixels[:, 0]
                ] = all_points_robot[workspace_depth_keep]
            if workspace_occupancy_points < int(
                request.get("min_workspace_occupancy_points", 200)
            ):
                raise RuntimeError(
                    "workspace contains no object points above the estimated support plane"
                )
        input_geometry_seconds = time.perf_counter() - started
        geometry_profile["filtering_and_setup"] = input_geometry_seconds - sum(
            geometry_profile.get(k, 0.0) for k in (
                "input_read", "projection", "robot_transform", "support_plane", "static_fixtures"))

        minimum_effective_points = int(request.get("min_effective_foreground_points", 200))
        model_result = None
        model_raw_points = None
        model_pixels = None
        model_effective_foreground = None
        if model_foreground_source == "geometry":
            model_raw_points = all_points_mm[workspace_depth_keep]
            model_pixels = all_pixels[workspace_depth_keep]
            model_effective_foreground = np.zeros_like(depth, dtype=bool)
            model_effective_foreground[
                model_pixels[:, 1], model_pixels[:, 0]
            ] = True
            if len(model_raw_points) < minimum_effective_points:
                raise RuntimeError("geometry foreground has too few workspace depth points")
            # SAM3 was submitted before workspace reconstruction. Running the
            # model now keeps segmentation off the suction critical path.
            model_args = (request, model_raw_points, model_pixels, rgb, extrinsic,
                          static_exclusion_boxes, static_exclusion_margin_m)
            if schedule == "overlap":
                self.model_future = self.model_executor.submit(self._infer_points, *model_args)
            else:
                model_result = self._infer_points(*model_args)

        sam_response = None
        segmentation_attempts = []
        segmentation_seconds = 0.0
        segmentation_wait_seconds = 0.0
        sam_wait_intervals = []

        def evaluate_mask(candidate_mask_path):
            candidate_foreground = (
                candidate_mask_path if isinstance(candidate_mask_path, np.ndarray)
                else load_foreground_mask(candidate_mask_path, depth.shape)
            )
            # Reuse the same uncorrupted, calibrated point buffer instead of
            # repeating depth projection and workspace transforms after SAM.
            corruption_active = any(
                float((depth_corruption_record or {}).get(k, 0)) != 0
                for k in ("noise_std_mm", "hole_rate", "edge_erosion_px", "local_dropout_regions")
            )
            if lean_outputs and not corruption_active:
                selected = candidate_foreground[all_pixels[:, 1], all_pixels[:, 0]]
                count = int(np.count_nonzero(selected))
                if workspace_bounds is not None:
                    selected &= validation_geometry_keep
                points = all_points_mm[selected]
                pixels = all_pixels[selected]
                effective = candidate_foreground.copy()
                if workspace_bounds is not None:
                    effective = np.zeros_like(candidate_foreground, dtype=bool)
                    effective[pixels[:, 1], pixels[:, 0]] = True
                return candidate_foreground, points, pixels, effective, count
            candidate_points, candidate_pixels, _ = depth_to_points_mm(
                depth, candidate_foreground, params
            )
            candidate_depth_points = int(len(candidate_points))
            candidate_effective = candidate_foreground.copy()
            if workspace_bounds is not None:
                keep = workspace_point_mask(
                    candidate_points,
                    extrinsic,
                    workspace_bounds["min"],
                    workspace_bounds["max"],
                )
                candidate_points_robot = camera_points_to_robot_m(
                    candidate_points, extrinsic
                )
                keep &= (
                    candidate_points_robot @ plane_normal + plane[3]
                    > support_clearance_m
                )
                if exclude_static_depth_points:
                    keep &= ~points_inside_oriented_boxes(
                        candidate_points_robot,
                        static_exclusion_boxes,
                        margin_m=static_exclusion_margin_m,
                    )
                if request.get("dynamic_exclusion_boxes_robot_m"):
                    keep &= ~points_inside_oriented_boxes(
                        candidate_points_robot, request["dynamic_exclusion_boxes_robot_m"], margin_m=0.)
                candidate_points = candidate_points[keep]
                candidate_pixels = candidate_pixels[keep]
                candidate_effective = np.zeros_like(
                    candidate_foreground, dtype=bool
                )
                candidate_effective[
                    candidate_pixels[:, 1], candidate_pixels[:, 0]
                ] = True
            return (
                candidate_foreground,
                candidate_points,
                candidate_pixels,
                candidate_effective,
                candidate_depth_points,
            )

        mask_validation_seconds = 0.0
        sam_instances = None
        if foreground_value:
            provided_mask_started = time.perf_counter()
            mask_path = Path(foreground_value).resolve()
            (
                foreground,
                raw_points,
                pixels,
                effective_foreground,
                sam_depth_points,
            ) = evaluate_mask(mask_path)
            segmentation_attempts.append(
                {
                    "source": "provided_mask",
                    "effective_points": int(len(raw_points)),
                    "accepted": len(raw_points) >= minimum_effective_points,
                }
            )
            segmentation_seconds = time.perf_counter() - provided_mask_started
            segmentation_wait_seconds = segmentation_seconds
        else:
            accepted = False
            last_error = None
            for attempt_index, (name, attempt_prompts, threshold) in enumerate(attempt_specs):
                try:
                    wait_started = time.perf_counter()
                    if attempt_index == 0:
                        response, attempt_seconds = sam_future.result()
                    else:
                        response, attempt_seconds = self._segment_timed(
                            f"{request_id}_fallback",
                            rgb_path,
                            out_dir,
                            attempt_prompts,
                            timeout=float(
                                request.get("sam_timeout", self.args.request_timeout)
                            ),
                            confidence_threshold=threshold,
                        )
                    wait_finished = time.perf_counter()
                    sam_wait_intervals.append((wait_started, wait_finished))
                    segmentation_wait_seconds += wait_finished - wait_started
                    segmentation_seconds += attempt_seconds
                    sam_instances = response.pop("_instances", None)
                    memory_foreground = response.pop("_foreground", None)
                    candidate_mask_path = (
                        out_dir / "foreground_mask.png" if memory_foreground is not None
                        else Path(response["foreground_mask"])
                    )
                    validation_started = time.perf_counter()
                    evaluated = evaluate_mask(
                        memory_foreground if memory_foreground is not None else candidate_mask_path
                    )
                    mask_validation_seconds += time.perf_counter() - validation_started
                    effective_count = int(len(evaluated[1]))
                    accepted = effective_count >= minimum_effective_points
                    segmentation_attempts.append(
                        {
                            "name": name,
                            "prompts": attempt_prompts,
                            "confidence_threshold": threshold,
                            "effective_points": effective_count,
                            "accepted": accepted,
                        }
                    )
                    if accepted:
                        sam_response = response
                        mask_path = candidate_mask_path
                        (
                            foreground,
                            raw_points,
                            pixels,
                            effective_foreground,
                            sam_depth_points,
                        ) = evaluated
                        break
                except Exception as exc:
                    last_error = exc
                    segmentation_attempts.append(
                        {
                            "name": name,
                            "prompts": attempt_prompts,
                            "confidence_threshold": threshold,
                            "accepted": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            if not accepted:
                raise RuntimeError(
                    "SAM3 fallback exhausted while workspace depth still contains objects"
                ) from last_error

        mask_overlay_path = out_dir / "mask_overlay.png"
        if foreground_value:
            write_binary_mask_overlay(mask_overlay_path, rgb, foreground)
        if len(raw_points) < minimum_effective_points:
            raise RuntimeError("foreground mask has too few workspace depth points")

        deployment_geometry_started = time.perf_counter()
        if lean_outputs and not foreground_value:
            if not cv2.imwrite(str(mask_path), foreground.astype(np.uint8) * 255):
                raise RuntimeError("failed to write foreground mask")
        perceived_boxes = []
        perceived_obbs_path = None
        support_plane_path = None
        if support_plane is not None:
            support_plane_path = out_dir / "support_plane.json"
            write_json(support_plane_path, support_plane)
        if sam_response is not None and (point_image_robot is not None or sparse_obb_points is not None):
            if sam_instances is None:
                with np.load(sam_response["instances"], allow_pickle=False) as data:
                    sam_instances = {k: data[k] for k in ("masks", "scores")}
            if sparse_obb_points is not None:
                perceived_boxes = build_sparse_instance_obbs(
                    sparse_obb_points, workspace_pixels, sam_instances["masks"],
                    sam_instances["scores"], support_plane["support_z_m"],
                )
            else:
                perceived_boxes = build_instance_obbs(
                    point_image_robot, sam_instances["masks"], sam_instances["scores"],
                    support_plane["support_z_m"], compact_masks=False,
                )
            perceived_obbs_path = out_dir / "perceived_obbs.json"
            write_json(
                perceived_obbs_path,
                {
                    "source": "sam3_rgbd",
                    "uses_simulator_ground_truth": False,
                    "boxes": perceived_boxes,
                    "empty_reason": (
                        "no_single_parcel_instance_after_geometry_filter"
                        if not perceived_boxes
                        else None
                    ),
                },
            )
        workspace_mask_path = out_dir / "workspace_mask.png"
        workspace_overlay_path = out_dir / "workspace_mask_overlay.png"
        if not cv2.imwrite(
            str(workspace_mask_path), effective_foreground.astype(np.uint8) * 255
        ):
            raise RuntimeError(f"failed to write {workspace_mask_path}")
        if not lean_outputs:
            write_binary_mask_overlay(workspace_overlay_path, rgb, effective_foreground)
        deployment_geometry_seconds = time.perf_counter() - deployment_geometry_started
        model_join_wait_seconds = 0.0
        if self.model_future is not None:
            join_started = time.perf_counter()
            model_result = self.model_future.result()
            model_join_wait_seconds = time.perf_counter() - join_started
        if model_result is None:
            model_raw_points = raw_points
            model_pixels = pixels
            model_effective_foreground = effective_foreground
            model_result = self._infer_points(
                request,
                model_raw_points,
                model_pixels,
                rgb,
                extrinsic,
                static_exclusion_boxes,
                static_exclusion_margin_m,
            )

        model_interval = (model_result["branch_started_at"], model_result["branch_finished_at"])
        sam_wait_overlap = sum(max(0.0, min(end, model_interval[1]) - max(begin, model_interval[0]))
                               for begin, end in sam_wait_intervals)
        geometry_model_overlap = max(0.0, min(deployment_geometry_started + deployment_geometry_seconds,
                                              model_interval[1])
                                     - max(deployment_geometry_started, model_interval[0]))

        model_mask_path = out_dir / "model_foreground_mask.png"
        if not lean_outputs and not cv2.imwrite(
            str(model_mask_path), model_effective_foreground.astype(np.uint8) * 255
        ):
            raise RuntimeError(f"failed to write {model_mask_path}")

        seed = model_result["seed"]
        sampling_mode = model_result["sampling_mode"]
        sampling_timings = model_result["sampling_timings"]
        fps_seconds = sampling_timings["fps"]
        normals_seconds = sampling_timings["normals"]
        parallel_sampling_seconds = sampling_timings["parallel_sampling"]
        points_mm = model_result["points_mm"]
        normals = model_result["normals"]
        colors = model_result["colors"]
        normal_metrics = model_result["normal_metrics"]
        shuffle_seed = model_result["shuffle_seed"]
        preprocess_seconds = model_result["preprocess_seconds"]
        candidates = model_result["candidates"]
        components = model_result["components"]
        epoch = model_result["epoch"]
        score_space = model_result["score_space"]
        predictions = model_result["predictions"]
        prediction_normal_metrics = model_result["prediction_normal_metrics"]
        inference_seconds = model_result["inference_seconds"]
        model_stage_timings = model_result["model_stage_timings"]
        nms_distance = model_result["nms_distance"]
        nms_angle_deg = model_result["nms_angle_deg"]
        static_candidate_excluded = model_result["static_candidate_excluded"]
        postprocess_seconds = model_result["postprocess_seconds"]

        outputs_started = time.perf_counter()
        camera_path = out_dir / "suction_predictions_camera.npz"
        save_prediction_npz(camera_path, predictions, "camera")
        robot_path = None
        if extrinsic is not None:
            robot_predictions = transform_predictions_to_robot(predictions, extrinsic)
            robot_path = out_dir / "suction_predictions_robot.npz"
            save_prediction_npz(robot_path, robot_predictions, "robot")
        normal_quality_path = out_dir / "suction_normal_quality.npz"
        np.savez_compressed(normal_quality_path, **prediction_normal_metrics)

        scene_path = out_dir / "scene_points.ply"
        suction_path = out_dir / "suction_cylinders_topk.ply"
        preview_path = out_dir / "suction_3d_preview.png"
        rgb_overlay_path = out_dir / "suction_rgb_overlay.png"
        defer_preview = False
        projected_count = 0
        if not lean_outputs:
            write_scene_cloud(scene_path, points_mm, colors, normals)
            topk = int(request.get("visualization_topk", 80))
            order = np.argsort(-predictions[:, 0])
            visual = predictions[order[:topk]] if topk > 0 else predictions[order]
            mesh = make_suction_mesh(visual[:, 1:4], visual[:, 4:7], visual[:, 0])
            if not o3d.io.write_triangle_mesh(str(suction_path), mesh):
                raise RuntimeError(f"failed to write {suction_path}")
            defer_preview = bool(request.get("defer_3d_preview", False))
            preview_args = (
                points_mm.copy(), visual[:, 1:4].copy(), visual[:, 4:7].copy(),
                visual[:, 0].copy(), str(preview_path),
            )
            if defer_preview:
                self.visualization_futures.append(self.visualization_executor.submit(
                    write_preview_png,
                    *preview_args,
                    title="Diffusion-Suction predictions on IsaacLab RGB-D",
                ))
            else:
                write_preview_png(
                    *preview_args, title="Diffusion-Suction predictions on IsaacLab RGB-D"
                )
            projected_count = write_suction_rgb_overlay(
                rgb_overlay_path, rgb, predictions, camera_intrinsics(params), topk
            )
        outputs_seconds = time.perf_counter() - outputs_started
        component_min = components.min(axis=0)
        component_max = components.max(axis=0)
        metadata = {
            "request_id": request_id,
            "worker": {
                "pid": os.getpid(),
                "sam_pid": self.sam.pid,
                "persistent_models": True,
            },
            "inputs": {
                "rgb": str(rgb_path),
                "depth": str(depth_path),
                "checkpoint": str(self.model.checkpoint),
            },
            "segmentation": {
                "source": "provided_mask" if foreground_value else "sam3",
                "model_foreground_source": model_foreground_source,
                "parallel_with_model": bool(
                    model_foreground_source == "geometry" and not foreground_value
                ),
                "postprocessing_schedule": schedule,
                "foreground_mask": str(mask_path.resolve()),
                "foreground_pixels": int(foreground.sum()),
                "sam_depth_points": sam_depth_points,
                "effective_foreground_mask": str(workspace_mask_path.resolve()),
                "effective_foreground_pixels": int(effective_foreground.sum()),
                "workspace_excluded_depth_points": int(
                    sam_depth_points - len(raw_points)
                ),
                "workspace_bounds_robot_m": workspace_bounds,
                "static_exclusion_boxes_robot_m": static_exclusion_boxes,
                "static_exclusion_margin_m": static_exclusion_margin_m,
                "static_excluded_workspace_depth_points": static_excluded_workspace_points,
                "static_depth_points_removed_from_model_input": bool(
                    exclude_static_depth_points
                ),
                "static_fixture_candidates_excluded_after_nms": static_candidate_excluded,
                "workspace_occupancy_points_above_support": workspace_occupancy_points,
                "attempts": segmentation_attempts,
                "fallback_used": bool(
                    segmentation_attempts
                    and segmentation_attempts[-1].get("name") == "fallback"
                ),
                "sam_response": sam_response,
            },
            "deployment_geometry": {
                "profile": geometry_profile,
                "uses_simulator_ground_truth": False,
                "compact_instance_masks": lean_outputs,
                "support_plane": support_plane,
                "support_plane_path": (
                    str(support_plane_path) if support_plane_path else None
                ),
                "perceived_obbs": str(perceived_obbs_path) if perceived_obbs_path else None,
                "perceived_obb_count": len(perceived_boxes),
            },
            "point_cloud": {
                "raw_foreground_points": int(len(model_raw_points)),
                "sampling_mode": sampling_mode,
                "fps_candidate_points": sampling_timings["candidate_points"],
                "fps_applied": sampling_timings["fps_applied"],
                "sampled_points": int(len(points_mm)),
                "depth_encoding": depth_encoding,
                "model_position_unit": "mm",
                "normal_radius_mm": 15.0,
                "normal_estimation_source_points": sampling_timings[
                    "candidate_points"
                ],
                "normal_quality_mean": float(
                    np.mean(prediction_normal_metrics["quality"])
                ),
                "normal_quality_min": float(
                    np.min(prediction_normal_metrics["quality"])
                ),
                "point_shuffle_seed": shuffle_seed,
                "depth_corruption": depth_corruption_record,
                "calibration_shift": calibration_shift or None,
            },
            "inference": {
                "checkpoint_epoch": epoch,
                "checkpoint_score_space": score_space,
                "score_formula": (
                    "0.75 * official_geometric_quality + 0.25 * robust_quality"
                    if score_space == "physical_probability_v1"
                    else "seal * wrench * feasibility * individual_object_size"
                ),
                "score_component_min": component_min.astype(float).tolist(),
                "score_component_max": component_max.astype(float).tolist(),
                "candidate_count_before_nms": int(len(candidates)),
                "candidate_count_after_nms": int(len(predictions)),
                "nms_distance_mm": nms_distance,
                "nms_angle_deg": nms_angle_deg,
                "model_stage_timing_seconds": model_stage_timings,
                "model_precision": getattr(self.model, "precision", "fp32"),
                "pointnet_query_grid": getattr(self.model, "query_grid", "reference"),
            },
            "outputs": {
                "mode": "lean" if lean_outputs else "debug",
                "camera_predictions": str(camera_path),
                "robot_predictions": str(robot_path) if robot_path else None,
                "normal_quality": str(normal_quality_path),
                "scene_points": None if lean_outputs else str(scene_path),
                "suction_mesh": None if lean_outputs else str(suction_path),
                "preview": None if lean_outputs else str(preview_path),
                "preview_deferred": defer_preview,
                "mask_overlay": None if lean_outputs else str(mask_overlay_path),
                "workspace_mask": str(workspace_mask_path),
                "workspace_mask_overlay": None if lean_outputs else str(workspace_overlay_path),
                "model_foreground_mask": None if lean_outputs else str(model_mask_path),
                "rgb_suction_overlay": None if lean_outputs else str(rgb_overlay_path),
                "rgb_suction_overlay_count": projected_count,
                "support_plane": str(support_plane_path) if support_plane_path else None,
                "perceived_obbs": str(perceived_obbs_path) if perceived_obbs_path else None,
            },
            "timing_seconds": {
                "mask_validation": mask_validation_seconds,
                "input_and_workspace_geometry": input_geometry_seconds,
                "segmentation": segmentation_seconds,
                "segmentation_critical_path_wait": max(0.0, segmentation_wait_seconds - sam_wait_overlap),
                "segmentation_host_wait": segmentation_wait_seconds,
                "segmentation_overlap": max(
                    0.0, segmentation_seconds - segmentation_wait_seconds + sam_wait_overlap
                ),
                "deployment_geometry_outputs": deployment_geometry_seconds,
                "deployment_geometry_model_overlap": geometry_model_overlap,
                "model_join_wait": model_join_wait_seconds,
                "point_cloud_and_normals": preprocess_seconds,
                "fps": fps_seconds,
                "normals": normals_seconds,
                "parallel_fps_and_normals": parallel_sampling_seconds,
                "fps_candidate_points": sampling_timings["candidate_points"],
                "model_inference": inference_seconds,
                "model_encoder": model_stage_timings.get("encoder"),
                "model_dense_critic": model_stage_timings.get("dense_critic"),
                "flow_solver": model_stage_timings.get("surface_flow"),
                "model_fusion": model_stage_timings.get("fusion"),
                "nms_and_candidate_filtering": postprocess_seconds,
                "prediction_and_visualization_outputs": outputs_seconds,
                "total": time.perf_counter() - started,
            },
        }
        metadata_path = out_dir / "metadata.json"
        write_json(metadata_path, metadata)
        return {
            "type": "result",
            "id": request_id,
            "ok": True,
            "pid": os.getpid(),
            "sam_pid": self.sam.pid,
            "camera_predictions": str(camera_path),
            "robot_predictions": str(robot_path) if robot_path else None,
            "normal_quality": str(normal_quality_path),
            "metadata": str(metadata_path),
            "perceived_obbs": str(perceived_obbs_path) if perceived_obbs_path else None,
            "support_plane": str(support_plane_path) if support_plane_path else None,
            "candidate_count": int(len(predictions)),
            "elapsed_seconds": time.perf_counter() - started,
            "timing_seconds": metadata["timing_seconds"],
        }

    def close(self):
        self.model_executor.shutdown(wait=True)
        self.visualization_executor.shutdown(wait=True)
        for future in self.visualization_futures:
            future.result()
        self.visualization_futures = []
        self.sam_executor.shutdown(wait=True)
        self.sam.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--sam-python",
        type=Path,
        default=Path(os.environ.get("SAM3_PYTHON", DEFAULT_SAM_PYTHON)),
    )
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        default=Path(os.environ.get("SAM3_CHECKPOINT", DEFAULT_SAM_CHECKPOINT)),
    )
    parser.add_argument("--sam-device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--sam-confidence-threshold", type=float, default=0.2)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=20260720)
    return parser.parse_args()


def main():
    args = parse_args()
    service = None
    try:
        loaded_at = time.perf_counter()
        service = PerceptionService(args)
        emit(
            {
                "type": "ready",
                "pid": os.getpid(),
                "sam_pid": service.sam.pid,
                "device": str(service.model.device),
                "checkpoint": str(service.model.checkpoint),
                "checkpoint_epoch": int(service.model.epoch),
                "load_seconds": time.perf_counter() - loaded_at,
            }
        )
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            request_id = None
            try:
                request = json.loads(line)
                request_id = str(request["id"])
                if request.get("command") == "shutdown":
                    emit({"type": "shutdown", "id": request_id, "ok": True})
                    break
                emit(service.process(request))
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                emit(
                    {
                        "type": "result",
                        "id": request_id,
                        "ok": False,
                        "pid": os.getpid(),
                        "sam_pid": service.sam.pid,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    main()
