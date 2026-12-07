import json
import os
import re
import sys

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import h5py
import numpy as np
import open3d as o3d


REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
DEFAULT_DATA_ROOT = os.environ.get(
    "DIFFUSION_SUCTION_RAW_DATA_ROOT",
    os.path.join(REPO_DIR, "data", "google_drive_download", "data_gen_copy"),
)
DEFAULT_PARAMS = os.path.join(DEFAULT_DATA_ROOT, "apply_dataset", "parameter.json")


def parse_args(argv):
    if len(argv) < 2:
        raise SystemExit(
            "Usage: python visualize_npz.py <npz_path> [h5_path|none] [topk] [score_threshold] [data_root]"
        )
    npz_path = argv[1]
    h5_path = argv[2] if len(argv) > 2 and argv[2] != "none" else None
    topk = int(argv[3]) if len(argv) > 3 else 200
    score_threshold = float(argv[4]) if len(argv) > 4 else None
    data_root = argv[5] if len(argv) > 5 else DEFAULT_DATA_ROOT
    return npz_path, h5_path, topk, score_threshold, data_root


def normalize_scores(scores):
    score_min = float(scores.min())
    score_max = float(scores.max())
    if score_max - score_min < 1e-8:
        return np.ones_like(scores, dtype=np.float32) * 0.5
    return (scores - score_min) / (score_max - score_min)


def parse_cycle_scene(npz_path):
    name = os.path.basename(npz_path)
    match = re.match(r"cycle_(\d{4})_scene_(\d{3})\.npz", name)
    if not match:
        raise ValueError(f"Unexpected npz name format: {name}")
    return match.group(1), match.group(2)


def load_camera_params(params_path):
    with open(params_path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def depth_to_points(depth_image, camera_info):
    mask = depth_image != 0
    vs, us = np.where(mask)
    zs = depth_image[mask].astype(np.float32)
    fx = camera_info["fu"]
    fy = camera_info["fv"]
    cx = camera_info["cu"]
    cy = camera_info["cv"]
    clip_start = camera_info["clip_start"]
    clip_end = camera_info["clip_end"]
    z_line = clip_start + (zs / camera_info["max_val_in_depth"]) * (clip_end - clip_start)
    z_camera = z_line / np.sqrt(1.0 + np.power((us - cx) / fx, 2) + np.power((vs - cy) / fy, 2))
    z_camera *= 1000.0
    x_camera = (us - cx) * z_camera / fx
    y_camera = (vs - cy) * z_camera / fy
    points = np.stack([x_camera, y_camera, z_camera], axis=1).astype(np.float32)
    return points, mask


def load_true_color_scene(npz_path, data_root):
    cycle_id, scene_id = parse_cycle_scene(npz_path)
    rgb_path = os.path.join(data_root, "rgb_images", f"cycle_{cycle_id}", scene_id, "Image0001.exr")
    depth_path = os.path.join(data_root, "depth_images", f"cycle_{cycle_id}", scene_id, "Image0001.png")
    params_path = os.path.join(data_root, "apply_dataset", "parameter.json")
    if not (os.path.exists(rgb_path) and os.path.exists(depth_path) and os.path.exists(params_path)):
        return None

    rgb_image = cv2.imread(rgb_path, cv2.IMREAD_UNCHANGED)
    depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if rgb_image is None or depth_image is None:
        return None

    if rgb_image.ndim == 3 and rgb_image.shape[2] >= 3:
        rgb_image = cv2.cvtColor(rgb_image[:, :, :3], cv2.COLOR_BGR2RGB)
    rgb_image = np.clip(rgb_image, 0.0, 1.0).astype(np.float32)

    camera_info = load_camera_params(params_path)
    points, mask = depth_to_points(depth_image, camera_info)
    colors = rgb_image[mask].reshape(-1, 3)

    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(points)
    scene_pcd.colors = o3d.utility.Vector3dVector(colors)
    return scene_pcd, rgb_path, depth_path


npz_path, h5_path, topk, score_threshold, data_root = parse_args(sys.argv)

data = np.load(npz_path)
arr = data[data.files[0]].astype(np.float32)

scores = arr[:, 0]
normals = arr[:, 1:4]
points = arr[:, 4:7]

if score_threshold is not None:
    keep_mask = scores >= score_threshold
    scores = scores[keep_mask]
    normals = normals[keep_mask]
    points = points[keep_mask]

idx = np.argsort(-scores)[:topk]
scores = scores[idx]
normals = normals[idx]
points = points[idx]

score_colors = normalize_scores(scores)

line_points = []
lines = []
colors = []
line_scale_mm = 20.0

for i, (point, normal, color_value) in enumerate(zip(points, normals, score_colors)):
    point_end = point + normal * line_scale_mm
    line_points.append(point)
    line_points.append(point_end)
    lines.append([2 * i, 2 * i + 1])
    colors.append([float(color_value), 0.0, float(1.0 - color_value)])

line_set = o3d.geometry.LineSet()
line_set.points = o3d.utility.Vector3dVector(np.asarray(line_points, dtype=np.float32))
line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=np.int32))
line_set.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float32))

pred_pcd = o3d.geometry.PointCloud()
pred_pcd.points = o3d.utility.Vector3dVector(points)
pred_pcd.colors = o3d.utility.Vector3dVector(
    np.stack([score_colors, np.zeros_like(score_colors), 1.0 - score_colors], axis=1)
)

geoms = [pred_pcd, line_set]
scene_result = load_true_color_scene(npz_path, data_root)
if scene_result is not None:
    scene_pcd, rgb_path, depth_path = scene_result
    geoms.insert(0, scene_pcd)
    print(f"Loaded true-color scene from {rgb_path}")
    print(f"Loaded depth map from {depth_path}")
elif h5_path is not None:
    with h5py.File(h5_path, "r") as file_obj:
        scene_points = file_obj["points"][:] * 1000.0
    scene_pcd = o3d.geometry.PointCloud()
    scene_pcd.points = o3d.utility.Vector3dVector(scene_points.astype(np.float32))
    scene_pcd.paint_uniform_color([0.7, 0.7, 0.7])
    geoms.insert(0, scene_pcd)
    print(f"Loaded fallback gray point cloud from {h5_path}")

print(f"Loaded {arr.shape[0]} predictions from {npz_path}")
print(f"Visualizing {points.shape[0]} predictions after filtering")
print(f"Score range: {float(scores.min()):.6f} ~ {float(scores.max()):.6f}")

o3d.visualization.draw_geometries(geoms)
