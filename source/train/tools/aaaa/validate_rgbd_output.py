#!/usr/bin/env python3
"""Validate artifacts produced by infer_from_rgbd.py."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


EXPECTED_COLUMNS = ["score", "x", "y", "z", "nx", "ny", "nz"]


def require_file(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"missing or empty artifact: {path}")
    return path


def load_predictions(path):
    path = require_file(path)
    with np.load(path) as archive:
        predictions = archive["predictions"].astype(np.float32)
        columns = archive["columns"].tolist()
        frame = str(archive["frame"])
        position_unit = str(archive["position_unit"])
    if predictions.ndim != 2 or predictions.shape[1] != 7 or len(predictions) == 0:
        raise ValueError(f"invalid prediction shape in {path}: {predictions.shape}")
    if columns != EXPECTED_COLUMNS:
        raise ValueError(f"invalid prediction columns in {path}: {columns}")
    if not np.all(np.isfinite(predictions)):
        raise ValueError(f"non-finite predictions in {path}")
    if position_unit != "mm":
        raise ValueError(f"unexpected position unit in {path}: {position_unit}")
    normal_norm = np.linalg.norm(predictions[:, 4:7], axis=1)
    if not np.allclose(normal_norm, 1.0, rtol=1e-4, atol=1e-4):
        raise ValueError(
            f"non-unit suction normals in {path}: "
            f"range=({normal_norm.min()}, {normal_norm.max()})"
        )
    return predictions, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    metadata_path = require_file(args.out_dir / "metadata.json")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    outputs = metadata["outputs"]

    mask = cv2.imread(str(require_file(metadata["segmentation"]["foreground_mask"])), 0)
    if mask is None or not np.any(mask > 0):
        raise ValueError("foreground mask is empty or unreadable")
    for key in ("mask_overlay", "rgb_suction_overlay", "preview"):
        image = cv2.imread(str(require_file(outputs[key])), cv2.IMREAD_UNCHANGED)
        if image is None or image.size == 0:
            raise ValueError(f"unreadable image artifact: {outputs[key]}")

    scene_path = require_file(outputs["scene_points"])
    scene = o3d.io.read_point_cloud(str(scene_path))
    scene_points = np.asarray(scene.points)
    expected_point_count = int(metadata["point_cloud"]["sampled_points"])
    if scene_points.shape != (expected_point_count, 3) or expected_point_count != 16384:
        raise ValueError(f"invalid sampled point cloud shape: {scene_points.shape}")
    if not np.all(np.isfinite(scene_points)):
        raise ValueError("scene point cloud contains non-finite values")

    camera, camera_frame = load_predictions(outputs["camera_predictions"])
    if camera_frame != "camera":
        raise ValueError(f"unexpected camera prediction frame: {camera_frame}")
    if metadata["inference"]["checkpoint_score_space"] == "normalized_v1":
        if camera[:, 0].min() < -1e-6 or camera[:, 0].max() > 1.0 + 1e-6:
            raise ValueError("normalized checkpoint produced scores outside [0, 1]")

    suction_points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(camera[:, 1:4]))
    distance = np.asarray(suction_points.compute_point_cloud_distance(scene))
    if distance.size == 0 or float(distance.max()) > 1e-3:
        raise ValueError(f"suction contacts are not sampled scene points: max distance={distance.max()}")

    robot_path = outputs.get("robot_predictions")
    if robot_path:
        robot, robot_frame = load_predictions(robot_path)
        if robot_frame != "robot" or robot.shape != camera.shape:
            raise ValueError("robot predictions do not match camera prediction shape/frame")

    require_file(outputs["suction_mesh"])
    print(
        "validation=passed "
        f"segmentation={metadata['segmentation']['source']} "
        f"points={len(scene_points)} candidates={len(camera)} "
        f"score_range=[{camera[:, 0].min():.6f}, {camera[:, 0].max():.6f}] "
        f"max_contact_distance_mm={distance.max():.6g}"
    )


if __name__ == "__main__":
    main()
