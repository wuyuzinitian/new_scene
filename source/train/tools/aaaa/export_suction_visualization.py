import argparse
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import cv2
import json
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


def score_to_color(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    lo = float(values.min())
    hi = float(values.max())
    norm = (values - lo) / (hi - lo + 1e-8)
    cmap = plt.get_cmap("turbo")
    return cmap(norm)[:, :3].astype(np.float32)


def rotation_from_z(direction):
    direction = np.asarray(direction, dtype=np.float64)
    direction /= max(np.linalg.norm(direction), 1e-8)
    source = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    cross = np.cross(source, direction)
    dot = float(np.clip(np.dot(source, direction), -1.0, 1.0))
    norm = np.linalg.norm(cross)
    if norm < 1e-8:
        return np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ]
    )
    return np.eye(3) + vx + vx @ vx * ((1.0 - dot) / (norm * norm))


def make_suction_mesh(points, normals, scores, radius_mm=4.0, height_mm=30.0):
    colors = score_to_color(scores)
    combined = o3d.geometry.TriangleMesh()
    for point, normal, color in zip(points, normals, colors):
        mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius_mm, height=height_mm, resolution=24)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color.tolist())
        mesh.rotate(rotation_from_z(normal), center=(0, 0, 0))
        mesh.translate(point + normal * (height_mm * 0.5))
        combined += mesh
    return combined


def write_preview_png(
    scene_points,
    suction_points,
    suction_normals,
    scores,
    output_png,
    title="Diffusion-Suction predictions on generated H5 point cloud",
):
    colors = score_to_color(scores)
    fig = plt.figure(figsize=(8, 7), dpi=180)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(scene_points[:, 0], scene_points[:, 1], scene_points[:, 2], c="0.72", s=0.15, alpha=0.18)
    ax.scatter(suction_points[:, 0], suction_points[:, 1], suction_points[:, 2], c=colors, s=18, depthshade=False)
    for point, normal, color in zip(suction_points, suction_normals, colors):
        end = point + normal * 35.0
        ax.plot([point[0], end[0]], [point[1], end[1]], [point[2], end[2]], color=color, linewidth=0.8)
    mins = scene_points.min(axis=0)
    maxs = scene_points.max(axis=0)
    center = (mins + maxs) * 0.5
    span = float(np.max(maxs - mins))
    for setter, c in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], center):
        setter(c - span * 0.55, c + span * 0.55)
    ax.view_init(elev=58, azim=-72)
    ax.set_xlabel("x mm")
    ax.set_ylabel("y mm")
    ax.set_zlabel("z mm")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)


def parse_cycle_scene(npz_path):
    name = os.path.basename(npz_path)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_")
    if len(parts) >= 4 and parts[0] == "cycle" and parts[2] == "scene":
        return parts[1], parts[3]
    return None, None


def project_points(points, camera_info):
    fx = camera_info["fu"]
    fy = camera_info["fv"]
    cx = camera_info["cu"]
    cy = camera_info["cv"]
    u = np.rint(points[:, 0] * fx / (points[:, 2] + 1e-6) + cx).astype(np.int32)
    v = np.rint(points[:, 1] * fy / (points[:, 2] + 1e-6) + cy).astype(np.int32)
    return u, v


def object_distance_map(segment_path, gt_path):
    segment = cv2.imread(segment_path, cv2.IMREAD_UNCHANGED)
    if segment is None:
        raise FileNotFoundError(segment_path)
    if segment.ndim == 3:
        valid = segment[:, :, 2] > 0.5
        object_channel = segment[:, :, 1]
    else:
        valid = segment > 0
        object_channel = segment
    with open(gt_path, "r", encoding="utf-8") as handle:
        obj_num = max(sum(1 for _ in handle) - 1, 1)
    object_ids = np.round(object_channel * max(obj_num - 1, 0)).astype(np.int32)
    distance = np.zeros(object_ids.shape, dtype=np.float32)
    for object_id in np.unique(object_ids[valid]):
        mask = ((object_ids == object_id) & valid).astype(np.uint8)
        if np.count_nonzero(mask):
            distance = np.maximum(distance, cv2.distanceTransform(mask, cv2.DIST_L2, 5))
    return distance


def edge_filter(points, normals, pred, args):
    keep = np.ones(points.shape[0], dtype=bool)
    if args.max_normal_tilt_deg is not None:
        normals_unit = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        cos_tilt = np.cos(np.deg2rad(args.max_normal_tilt_deg))
        keep &= (-normals_unit[:, 2]) >= cos_tilt

    if args.min_object_edge_px <= 0:
        return pred[keep]

    if not (args.segment and args.gt and args.camera_params):
        raise ValueError("--min-object-edge-px requires --segment, --gt, and --camera-params")
    with open(args.camera_params, "r", encoding="utf-8") as handle:
        camera_info = json.load(handle)
    distance = object_distance_map(args.segment, args.gt)
    u, v = project_points(points, camera_info)
    inside = (u >= 0) & (u < distance.shape[1]) & (v >= 0) & (v < distance.shape[0])
    edge_distance = np.zeros(points.shape[0], dtype=np.float32)
    edge_distance[inside] = distance[v[inside], u[inside]]
    keep &= inside & (edge_distance >= args.min_object_edge_px)
    return pred[keep]


def cluster_balanced_filter(scene_points, pred, eps_mm, min_points, per_cluster_topk):
    if eps_mm <= 0 or per_cluster_topk <= 0:
        return pred
    labels = DBSCAN(eps=eps_mm, min_samples=min_points, n_jobs=-1).fit_predict(scene_points)
    valid_scene = labels >= 0
    if not np.any(valid_scene):
        return pred

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(scene_points[valid_scene])
    _, nearest = nn.kneighbors(pred[:, 4:7], return_distance=True)
    scene_indices = np.flatnonzero(valid_scene)[nearest[:, 0]]
    pred_labels = labels[scene_indices]

    selected = []
    for label in sorted(np.unique(pred_labels)):
        idx = np.flatnonzero(pred_labels == label)
        if idx.size == 0:
            continue
        idx = idx[np.argsort(-pred[idx, 0])[:per_cluster_topk]]
        selected.append(idx)
    if not selected:
        return pred
    selected = np.concatenate(selected)
    selected = selected[np.argsort(-pred[selected, 0])]
    return pred[selected]


def split_prediction_columns(pred, input_format):
    if input_format == "auto":
        first_vec_norm = np.nanmedian(np.linalg.norm(pred[:, 1:4], axis=1))
        second_vec_norm = np.nanmedian(np.linalg.norm(pred[:, 4:7], axis=1))
        input_format = "suctionnet" if first_vec_norm > 10.0 and second_vec_norm <= 2.0 else "diffusion"
    if input_format == "suctionnet":
        return pred[:, 0], pred[:, 1:4], pred[:, 4:7]
    if input_format == "diffusion":
        return pred[:, 0], pred[:, 4:7], pred[:, 1:4]
    raise ValueError(f"Unsupported input format: {input_format}")


def combine_prediction_columns(scores, points, normals, output_format):
    if output_format == "suctionnet":
        return np.concatenate([scores[:, None], points, normals], axis=1)
    if output_format == "diffusion":
        return np.concatenate([scores[:, None], normals, points], axis=1)
    raise ValueError(f"Unsupported output format: {output_format}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--h5", required=True)
    parser.add_argument("--out-dir", default="test_previews/fresh_3d")
    parser.add_argument("--topk", type=int, default=80)
    parser.add_argument("--input-format", choices=["auto", "diffusion", "suctionnet"], default="auto")
    parser.add_argument("--segment")
    parser.add_argument("--gt")
    parser.add_argument("--camera-params")
    parser.add_argument("--min-object-edge-px", type=float, default=0.0)
    parser.add_argument("--max-normal-tilt-deg", type=float)
    parser.add_argument("--cluster-eps-mm", type=float, default=0.0)
    parser.add_argument("--cluster-min-points", type=int, default=20)
    parser.add_argument("--per-cluster-topk", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with h5py.File(args.h5, "r") as handle:
        scene_points = handle["points"][:].astype(np.float32) * 1000.0

    data = np.load(args.npz)
    pred = data[data.files[0]].astype(np.float32)
    scores_all, points_all, normals_all = split_prediction_columns(pred, args.input_format)
    pred = combine_prediction_columns(scores_all, points_all, normals_all, "diffusion")
    pred = edge_filter(pred[:, 4:7], pred[:, 1:4], pred, args)
    pred = cluster_balanced_filter(
        scene_points,
        pred,
        args.cluster_eps_mm,
        args.cluster_min_points,
        args.per_cluster_topk,
    )
    if pred.shape[0] == 0:
        raise RuntimeError("No suction candidates remain after filtering")
    order = np.argsort(-pred[:, 0])
    if args.topk > 0 and args.per_cluster_topk <= 0:
        order = order[: args.topk]
    scores = pred[order, 0]
    normals = pred[order, 1:4]
    points = pred[order, 4:7]

    scene_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(scene_points))
    scene_pcd.paint_uniform_color([0.72, 0.72, 0.72])
    suction_mesh = make_suction_mesh(points, normals, scores)

    scene_path = os.path.join(args.out_dir, "scene_points.ply")
    suction_path = os.path.join(args.out_dir, "suction_cylinders_topk.ply")
    png_path = os.path.join(args.out_dir, "suction_3d_preview.png")
    o3d.io.write_point_cloud(scene_path, scene_pcd)
    o3d.io.write_triangle_mesh(suction_path, suction_mesh)
    write_preview_png(scene_points, points, normals, scores, png_path)
    print(scene_path)
    print(suction_path)
    print(png_path)


if __name__ == "__main__":
    main()
