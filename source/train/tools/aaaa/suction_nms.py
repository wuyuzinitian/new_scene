import numpy as np
from scipy.spatial import cKDTree


def _dense_greedy_nms(points, normals, scores, radius_sq, angle_threshold):
    """Reference implementation used for degenerate non-spatial inputs."""
    cos_threshold = np.cos(min(float(angle_threshold), np.pi))
    order = np.argsort(-scores)
    suppressed = np.zeros(len(points), dtype=bool)
    keep = []

    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(idx)
        delta = points - points[idx]
        nearby = np.einsum("ij,ij->i", delta, delta) <= radius_sq
        if angle_threshold >= np.pi:
            same_direction = np.ones_like(nearby, dtype=bool)
        else:
            same_direction = np.abs(normals @ normals[idx]) >= cos_threshold
        suppressed |= nearby & same_direction
    return np.asarray(keep, dtype=np.int64)


def _spatial_greedy_nms(points, normals, scores, radius, angle_threshold):
    """Greedy NMS with exact radius queries instead of full-cloud scans."""
    tree = cKDTree(points)
    coordinate_scale = max(float(np.max(np.abs(points))), abs(float(radius)), 1.0)
    query_radius = radius + 8.0 * np.finfo(np.float32).eps * coordinate_scale
    radius_sq = radius * radius
    cos_threshold = np.cos(min(float(angle_threshold), np.pi))
    order = np.argsort(-scores)
    suppressed = np.zeros(len(points), dtype=bool)
    keep = []

    for idx in order:
        if suppressed[idx]:
            continue
        keep.append(idx)
        neighbors = np.asarray(
            tree.query_ball_point(points[idx], query_radius), dtype=np.int64
        )
        delta = points[neighbors] - points[idx]
        neighbors = neighbors[
            np.einsum("ij,ij->i", delta, delta) <= radius_sq
        ]
        if angle_threshold < np.pi:
            same_direction = (
                np.abs(normals[neighbors] @ normals[idx]) >= cos_threshold
            )
            neighbors = neighbors[same_direction]
        suppressed[neighbors] = True
    return np.asarray(keep, dtype=np.int64)


def nms_suction(
    suction_group,
    distance_threshold=0.02,
    angle_threshold=np.pi,
    return_indices=False,
):
    """Suppress nearby suction candidates.

    suction_group is expected to be [score, nx, ny, nz, x, y, z]. The original
    scripts pass 0.02 as a meter-scale radius, while this repo stores points in
    millimeters during evaluation. Convert that common case automatically.
    """
    suction_group = np.asarray(suction_group, dtype=np.float32)
    if suction_group.size == 0:
        empty_indices = np.empty(0, dtype=np.int64)
        return (suction_group, empty_indices) if return_indices else suction_group
    if suction_group.ndim != 2 or suction_group.shape[1] < 7:
        raise ValueError(f"Expected suction_group shape (N, 7+), got {suction_group.shape}")

    first_vec_norm = np.nanmedian(np.linalg.norm(suction_group[:, 1:4], axis=1))
    second_vec_norm = np.nanmedian(np.linalg.norm(suction_group[:, 4:7], axis=1))
    if first_vec_norm > 10.0 and second_vec_norm <= 2.0:
        points = suction_group[:, 1:4]
        normals = suction_group[:, 4:7]
    else:
        normals = suction_group[:, 1:4]
        points = suction_group[:, 4:7]
    scores = suction_group[:, 0]

    radius = float(distance_threshold)
    if np.nanmedian(np.linalg.norm(points, axis=1)) > 10.0 and radius < 1.0:
        radius *= 1000.0
    radius_sq = radius * radius

    if angle_threshold < np.pi:
        normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(normal_norm, 1e-8)
    spatial_input = (
        radius > 0.0
        and np.isfinite(radius)
        and np.all(np.isfinite(points))
    )
    if spatial_input:
        keep = _spatial_greedy_nms(
            points, normals, scores, radius, angle_threshold
        )
    else:
        keep = _dense_greedy_nms(
            points, normals, scores, radius_sq, angle_threshold
        )
    selected = suction_group[keep]
    return (selected, keep) if return_indices else selected
