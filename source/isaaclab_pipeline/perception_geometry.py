"""Geometry reconstructed from deployment RGB-D data without simulator labels."""

from __future__ import annotations

import math

import numpy as np
import open3d as o3d


def points_inside_oriented_boxes(points_robot_m, boxes, margin_m=0.0):
    """Return points inside known static workspace geometry.

    The boxes describe calibrated fixtures, not simulator labels.  Deployment
    can therefore remove a chute stop or other permanent structure before a
    foreground segmentation is sampled for a parcel-only suction model.
    """
    points = np.asarray(points_robot_m, dtype=np.float64)
    inside = np.zeros(len(points), dtype=bool)
    margin_m = float(margin_m)
    if margin_m < 0.0:
        raise ValueError("margin_m must be non-negative")
    for box in boxes:
        center = np.asarray(box["center"], dtype=np.float64)
        dimensions = np.asarray(box["dimensions"], dtype=np.float64)
        quaternion = np.asarray(box["quaternion_wxyz"], dtype=np.float64)
        if center.shape != (3,) or dimensions.shape != (3,) or quaternion.shape != (4,):
            raise ValueError("static exclusion box has an invalid pose or dimensions")
        if not np.isfinite(dimensions).all() or np.any(dimensions <= 0.0):
            raise ValueError("static exclusion box dimensions must be positive")
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        rotation = np.asarray(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        local = (points - center) @ rotation
        inside |= np.all(np.abs(local) <= dimensions * 0.5 + margin_m, axis=1)
    return inside


def estimate_support_plane(points_robot_m, distance_threshold_m=0.004):
    points = np.asarray(points_robot_m, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 100:
        raise ValueError("not enough workspace depth points to estimate support plane")
    if len(points) > 50000:
        indices = np.random.default_rng(0).choice(len(points), 50000, replace=False)
        points = points[indices]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    # Open3D has its own RNG; seeding NumPy/Torch does not seed RANSAC.
    # Identical depth must not change the foreground sampling domain between runs.
    o3d.utility.random.seed(0)
    plane, inliers = cloud.segment_plane(
        distance_threshold=distance_threshold_m,
        ransac_n=3,
        num_iterations=500,
        probability=1.0,
    )
    plane = np.asarray(plane, dtype=np.float64)
    normal = plane[:3]
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        plane = -plane
        normal = -normal
    # Deployment workspaces may include a feed chute. Accept support planes
    # up to 30 degrees from horizontal (cos(30 deg) ~= 0.866) instead of
    # degrading them to a horizontal percentile plane.
    if abs(float(normal[2])) < 0.75 or len(inliers) < 100:
        support_z = float(np.percentile(points[:, 2], 5.0))
        plane = np.asarray([0.0, 0.0, 1.0, -support_z])
        inlier_count = int(np.count_nonzero(np.abs(points[:, 2] - support_z) < 0.006))
        method = "horizontal_percentile_fallback"
    else:
        center_xy = np.median(points[:, :2], axis=0)
        support_z = float(
            -(plane[0] * center_xy[0] + plane[1] * center_xy[1] + plane[3])
            / plane[2]
        )
        inlier_count = len(inliers)
        method = "open3d_ransac"
    return {
        "plane_abcd": plane.astype(float).tolist(),
        "support_z_m": support_z,
        "inlier_count": int(inlier_count),
        "sample_count": int(len(points)),
        "method": method,
        "ransac_seed": 0,
    }


def build_sparse_instance_obbs(points_robot_m, pixels, masks, scores, support_z_m):
    """Fit using unique row-major depth pixels, without a full XYZ image."""
    points = np.asarray(points_robot_m, dtype=np.float32)
    pixels = np.asarray(pixels)
    masks = np.asarray(masks, dtype=bool)
    if masks.ndim != 3 or points.shape != (len(pixels), 3) or pixels.shape != (len(points), 2):
        raise ValueError("invalid sparse instance geometry shapes")
    if not np.issubdtype(pixels.dtype, np.integer):
        raise ValueError("pixel indices must be integers")
    height, width = masks.shape[1:]
    if np.any(pixels < 0) or np.any(pixels[:, 0] >= width) or np.any(pixels[:, 1] >= height):
        raise ValueError("pixel indices outside mask")
    flat = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
    if np.any(np.diff(flat) <= 0):
        raise ValueError("sparse pixels must be unique and row-major")
    compact = masks[:, pixels[:, 1], pixels[:, 0]][:, None, :]
    return build_instance_obbs(points[None], compact, scores, support_z_m, compact_masks=True)


def build_instance_obbs(
    point_image_robot_m,
    masks,
    scores,
    support_z_m,
    min_points=150,
    duplicate_overlap=0.75,
    composite_overlap=0.50,
    compact_masks=False,
):
    point_image = np.asarray(point_image_robot_m)
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    if masks.ndim != 3 or masks.shape[1:] != point_image.shape[:2]:
        raise ValueError("instance masks and point image shapes do not match")
    valid_depth = np.isfinite(point_image).all(axis=2)
    # Invalid depth pixels never participate in overlap counts or fitting.
    # Compress that common domain once rather than scanning full images for
    # every candidate/accepted-instance pair.
    if compact_masks:
        valid_points = point_image[valid_depth].astype(np.float64, copy=False)
        valid_masks = masks[:, valid_depth]
    accepted_masks = []
    accepted_areas = []
    boxes = []
    for source_index in np.argsort(-scores):
        mask = valid_masks[source_index] if compact_masks else masks[source_index] & valid_depth
        area = int(mask.sum())
        if area < min_points:
            continue
        duplicate = False
        contained_instances = 0
        for accepted, accepted_area in zip(accepted_masks, accepted_areas):
            intersection = int(np.logical_and(mask, accepted).sum())
            if intersection / max(1, min(area, accepted_area)) >= duplicate_overlap:
                duplicate = True
                break
            # SAM can emit a low-confidence "all parcels" mask after the
            # individual instances. It is not a usable collision object:
            # reject it when it contains substantial regions of multiple
            # already accepted instances instead of fitting one giant OBB.
            if intersection / max(1, accepted_area) >= composite_overlap:
                contained_instances += 1
        if duplicate:
            continue
        if contained_instances >= 2:
            continue
        points = valid_points[mask] if compact_masks else point_image[mask].astype(np.float64, copy=False)
        xy = points[:, :2]
        xy_center = np.median(xy, axis=0)
        covariance = np.cov((xy - xy_center).T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        major = eigenvectors[:, int(np.argmax(eigenvalues))]
        yaw = math.atan2(float(major[1]), float(major[0]))
        c, s = math.cos(yaw), math.sin(yaw)
        world_from_local = np.asarray([[c, -s], [s, c]])
        local_xy = (xy - xy_center) @ world_from_local
        lower_xy = np.percentile(local_xy, 1.0, axis=0)
        upper_xy = np.percentile(local_xy, 99.0, axis=0)
        center_local_xy = (lower_xy + upper_xy) * 0.5
        center_xy = xy_center + center_local_xy @ world_from_local.T
        dimensions_xy = np.maximum(upper_xy - lower_xy + 0.010, 0.025)
        visible_bottom = float(np.percentile(points[:, 2], 1.0))
        visible_top = float(np.percentile(points[:, 2], 99.0))
        if visible_top - visible_bottom < 0.035:
            inferred_height = float(
                np.clip(0.35 * dimensions_xy.min(), 0.04, 0.12)
            )
            bottom = max(float(support_z_m), visible_top - inferred_height)
        else:
            bottom = max(float(support_z_m), visible_bottom - 0.003)
        top = max(bottom + 0.025, visible_top + 0.003)
        boxes.append(
            {
                "name": f"perceived_{len(boxes):02d}",
                "center": [
                    float(center_xy[0]),
                    float(center_xy[1]),
                    float((bottom + top) * 0.5),
                ],
                "quaternion_wxyz": [
                    float(math.cos(yaw * 0.5)),
                    0.0,
                    0.0,
                    float(math.sin(yaw * 0.5)),
                ],
                "dimensions": [
                    float(dimensions_xy[0]),
                    float(dimensions_xy[1]),
                    float(top - bottom),
                ],
                "source_instance": int(source_index),
                "score": float(scores[source_index]),
                "point_count": area,
                "source": "sam3_rgbd",
            }
        )
        accepted_masks.append(mask)
        accepted_areas.append(area)
    # Reject residual background/composite masks before OBB association.  The
    # task parcels are deliberately selected below 350 mm along every axis;
    # a larger fitted OBB cannot be a single physical parcel even if SAM gives
    # it a moderately confident score.  This only affects collision and target
    # association, never the SAM foreground supplied to Diffusion-Suction.
    boxes = [box for box in boxes if max(box["dimensions"]) <= 0.35]
    if len(boxes) >= 2:
        footprints = np.asarray(
            [box["dimensions"][0] * box["dimensions"][1] for box in boxes],
            dtype=np.float64,
        )
        reference = float(np.percentile(footprints, 75.0))
        boxes = [
            box
            for box, footprint in zip(boxes, footprints)
            if not (
                box["score"] <= 0.60
                and (footprint > 0.08 or footprint > 3.0 * reference)
            )
        ]
        for index, box in enumerate(boxes):
            box["name"] = f"perceived_{index:02d}"
    return boxes
