"""Frame conversion and suction-candidate geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np


def normalize(vector, eps=1e-12):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < eps:
        raise ValueError("cannot normalize a zero vector")
    return vector / norm


def quat_wxyz_to_matrix(quaternion):
    w, x, y, z = normalize(np.asarray(quaternion, dtype=np.float64))
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat_wxyz(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation matrix must be 3x3, got {matrix.shape}")
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.asarray(
            [
                0.25 * scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quat = np.asarray(
                [
                    (matrix[2, 1] - matrix[1, 2]) / scale,
                    0.25 * scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                ]
            )
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quat = np.asarray(
                [
                    (matrix[0, 2] - matrix[2, 0]) / scale,
                    (matrix[0, 1] + matrix[1, 0]) / scale,
                    0.25 * scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                ]
            )
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quat = np.asarray(
                [
                    (matrix[1, 0] - matrix[0, 1]) / scale,
                    (matrix[0, 2] + matrix[2, 0]) / scale,
                    (matrix[1, 2] + matrix[2, 1]) / scale,
                    0.25 * scale,
                ]
            )
    quat = normalize(quat)
    return -quat if quat[0] < 0 else quat


def pose_matrix(position, quaternion_wxyz):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_wxyz_to_matrix(quaternion_wxyz)
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return transform


def invert_transform(transform):
    transform = np.asarray(transform, dtype=np.float64)
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def camera_to_robot_extrinsic(
    camera_position_w,
    camera_quaternion_w_ros,
    robot_position_w,
    robot_quaternion_w,
):
    """Return the existing deployment JSON convention for camera->robot base."""
    world_from_camera = pose_matrix(camera_position_w, camera_quaternion_w_ros)
    world_from_robot = pose_matrix(robot_position_w, robot_quaternion_w)
    robot_from_camera = invert_transform(world_from_robot) @ world_from_camera
    quaternion = matrix_to_quat_wxyz(robot_from_camera[:3, :3])
    return {
        "translation_m": robot_from_camera[:3, 3].astype(float).tolist(),
        "quaternion_xyzw": [
            float(quaternion[1]),
            float(quaternion[2]),
            float(quaternion[3]),
            float(quaternion[0]),
        ],
    }


def transform_points(transform, points):
    points = np.asarray(points, dtype=np.float64)
    return points @ transform[:3, :3].T + transform[:3, 3]


def camera_points_to_robot_m(points_camera_mm, extrinsic):
    """Transform camera-frame millimeter points using deployment JSON conventions."""
    points = np.asarray(points_camera_mm, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be (N, 3), got {points.shape}")
    translation = np.asarray(extrinsic["translation_m"], dtype=np.float64)
    quaternion_xyzw = np.asarray(extrinsic["quaternion_xyzw"], dtype=np.float64)
    if translation.shape != (3,) or quaternion_xyzw.shape != (4,):
        raise ValueError("invalid camera-to-robot extrinsic")
    x, y, z, w = quaternion_xyzw
    rotation = quat_wxyz_to_matrix((w, x, y, z))
    return points * 0.001 @ rotation.T + translation


def workspace_point_mask(points_camera_mm, extrinsic, minimum_m, maximum_m):
    """Select camera points that lie inside a robot-frame deployment workspace."""
    points_robot_m = camera_points_to_robot_m(points_camera_mm, extrinsic)
    minimum = np.asarray(minimum_m, dtype=np.float64)
    maximum = np.asarray(maximum_m, dtype=np.float64)
    if minimum.shape != (3,) or maximum.shape != (3,) or np.any(minimum >= maximum):
        raise ValueError("workspace minimum/maximum must be ordered 3-vectors")
    return np.isfinite(points_robot_m).all(axis=1) & np.all(
        (points_robot_m >= minimum) & (points_robot_m <= maximum), axis=1
    )


def suction_tcp_orientations(normal, roll_count=4):
    """Create wxyz tool poses with local +X pointing into the surface."""
    outward = normalize(normal)
    tool_x = -outward
    reference = np.asarray([1.0, 0.0, 0.0])
    if abs(float(np.dot(reference, tool_x))) > 0.9:
        reference = np.asarray([0.0, 1.0, 0.0])
    tool_y = normalize(reference - np.dot(reference, tool_x) * tool_x)
    tool_z = normalize(np.cross(tool_x, tool_y))
    orientations = []
    for index in range(roll_count):
        angle = 2.0 * math.pi * index / roll_count
        y_axis = math.cos(angle) * tool_y + math.sin(angle) * tool_z
        z_axis = -math.sin(angle) * tool_y + math.cos(angle) * tool_z
        orientations.append(
            tuple(matrix_to_quat_wxyz(np.column_stack([tool_x, y_axis, z_axis])))
        )
    return orientations


def suction_tcp_orientations_batch(normals, roll_count=4):
    """Equivalent axial poses for many points in one rotation conversion."""
    from scipy.spatial.transform import Rotation

    values = np.asarray(normals, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Normals must be a finite (N, 3) array')
    count = int(roll_count)
    if count <= 0:
        raise ValueError('Roll count must be positive')
    if len(values) == 0:
        return np.empty((0, count, 4), dtype=np.float64)
    lengths = np.linalg.norm(values, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError('cannot normalize a zero vector')
    x = -values / lengths[:, None]
    reference = np.zeros_like(x)
    reference[:, 0] = 1.
    reference[np.abs(x[:, 0]) > .9] = [0., 1., 0.]
    y = reference - np.sum(reference * x, axis=1)[:, None] * x
    y /= np.linalg.norm(y, axis=1)[:, None]
    z = np.cross(x, y)
    z /= np.linalg.norm(z, axis=1)[:, None]
    angle = 2 * math.pi * np.arange(count) / count
    c, s = np.cos(angle)[None, :, None], np.sin(angle)[None, :, None]
    y_axes = c * y[:, None, :] + s * z[:, None, :]
    z_axes = -s * y[:, None, :] + c * z[:, None, :]
    matrices = np.stack([np.broadcast_to(x[:, None, :], y_axes.shape), y_axes, z_axes], axis=-1)
    quaternions = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
    quaternions[quaternions[:, 0] < 0] *= -1
    return quaternions.reshape(len(values), count, 4)


@dataclass(frozen=True)
class SuctionCandidate:
    source_index: int
    score: float
    contact_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    pregrasp_m: tuple[float, float, float]
    tcp_contact_m: tuple[float, float, float]
    orientations_wxyz: tuple[tuple[float, float, float, float], ...]
    selection_score: float = 0.0
    normal_quality: float = 1.0
    normal_curvature: float = 0.0
    normal_residual_mm: float = 0.0


def filter_suction_candidates(
    predictions_robot_mm,
    camera_position_robot_m,
    pickup_min_m,
    pickup_max_m,
    blacklisted_points=(),
    max_candidates=20,
    min_up_dot=0.5,
    pregrasp_offset_m=0.12,
    contact_clearance_m=0.003,
    blacklist_radius_m=0.03,
    normal_quality=None,
    normal_curvature=None,
    normal_residual_mm=None,
    orientation_roll_count=4,
):
    predictions = np.asarray(predictions_robot_mm, dtype=np.float64)
    if predictions.ndim != 2 or predictions.shape[1] != 7:
        raise ValueError(f"predictions must be (N, 7), got {predictions.shape}")
    pickup_min = np.asarray(pickup_min_m, dtype=np.float64)
    pickup_max = np.asarray(pickup_max_m, dtype=np.float64)
    camera_position = np.asarray(camera_position_robot_m, dtype=np.float64)
    blacklist = [np.asarray(point, dtype=np.float64) for point in blacklisted_points]
    point_count = len(predictions)

    def metric_array(values, default):
        if values is None:
            return np.full(point_count, default, dtype=np.float64)
        result = np.asarray(values, dtype=np.float64)
        if result.shape != (point_count,):
            raise ValueError(
                f"normal metric must have shape ({point_count},), got {result.shape}"
            )
        return result

    qualities = np.clip(metric_array(normal_quality, 1.0), 0.0, 1.0)
    curvatures = metric_array(normal_curvature, 0.0)
    residuals = metric_array(normal_residual_mm, 0.0)
    selection_scores = predictions[:, 0] * (0.75 + 0.25 * qualities)
    order = np.lexsort((-predictions[:, 0], -selection_scores))
    candidates = []
    for index in order:
        row = predictions[index]
        if not np.all(np.isfinite(row)) or row[0] < 0:
            continue
        contact = row[1:4] * 0.001
        if np.any(contact < pickup_min) or np.any(contact > pickup_max):
            continue
        if any(np.linalg.norm(contact - point) < blacklist_radius_m for point in blacklist):
            continue
        normal = normalize(row[4:7])
        toward_camera = camera_position - contact
        if np.dot(normal, toward_camera) < 0:
            normal = -normal
        if float(normal[2]) < min_up_dot:
            continue
        pregrasp = contact + normal * pregrasp_offset_m
        tcp_contact = contact + normal * contact_clearance_m
        candidates.append(
            SuctionCandidate(
                source_index=int(index),
                score=float(row[0]),
                contact_m=tuple(contact),
                normal=tuple(normal),
                pregrasp_m=tuple(pregrasp),
                tcp_contact_m=tuple(tcp_contact),
                orientations_wxyz=(),
                selection_score=float(selection_scores[index]),
                normal_quality=float(qualities[index]),
                normal_curvature=float(curvatures[index]),
                normal_residual_mm=float(residuals[index]),
            )
        )
        if len(candidates) >= max_candidates:
            break
    if not candidates:
        return []
    orientations = suction_tcp_orientations_batch(
        [candidate.normal for candidate in candidates], roll_count=int(orientation_roll_count))
    return [replace(candidate, orientations_wxyz=tuple(map(tuple, poses)))
            for candidate, poses in zip(candidates, orientations)]


def point_to_obb_surface_distance(point, center, quaternion_wxyz, dimensions):
    local = quat_wxyz_to_matrix(quaternion_wxyz).T @ (
        np.asarray(point, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    )
    half = np.asarray(dimensions, dtype=np.float64) * 0.5
    outside = np.maximum(np.abs(local) - half, 0.0)
    outside_distance = float(np.linalg.norm(outside))
    if outside_distance > 0:
        return outside_distance
    return float(np.min(half - np.abs(local)))


def obb_vertical_top_z(box):
    """Return the highest world-z point of an oriented box in robot frame."""
    rotation = quat_wxyz_to_matrix(box["quaternion_wxyz"])
    half = np.asarray(box["dimensions"], dtype=np.float64) * 0.5
    return float(
        np.asarray(box["center"], dtype=np.float64)[2]
        + np.dot(np.abs(rotation[2]), half)
    )


def scene2_transport_rule_preflight(
    contact_tcp_m,
    normal,
    short_lift_tcp_m,
    transport_tcp_m,
    target_box,
    visible_boxes,
    drop_option,
    interior_min,
    interior_max,
    belt_top_z_m,
    *,
    minimum_normal_z=0.85,
    minimum_short_lift_z_m=0.10,
    highest_tolerance_m=0.02,
    payload_clearance_m=0.015,
    direct_release=False,
    require_highest=True,
):
    """Validate Scene 2's fixed vertical-clearance transport contract."""
    contact = np.asarray(contact_tcp_m, dtype=np.float64)
    outward = np.asarray(normal, dtype=np.float64)
    short_lift = np.asarray(short_lift_tcp_m, dtype=np.float64)
    transport = np.asarray(transport_tcp_m, dtype=np.float64)
    interior_min = np.asarray(interior_min, dtype=np.float64)
    interior_max = np.asarray(interior_max, dtype=np.float64)
    release = np.asarray(drop_option["release_position"], dtype=np.float64)
    predrop = np.asarray(drop_option["predrop_position"], dtype=np.float64)
    vectors = (contact, outward, short_lift, transport, release, predrop)
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in vectors):
        return {"success": False, "status": "RULE_INVALID_GEOMETRY"}

    target_rotation = quat_wxyz_to_matrix(target_box["quaternion_wxyz"])
    target_half_extent = np.abs(target_rotation) @ (
        np.asarray(target_box["dimensions"], dtype=np.float64) * 0.5
    )
    target_top_z = obb_vertical_top_z(target_box)
    highest_top_z = max(
        (obb_vertical_top_z(box) for box in visible_boxes),
        default=target_top_z,
    )
    short_lift_vertical_gain = float(short_lift[2] - contact[2])
    target_center_at_transport_z = float(
        np.asarray(target_box["center"], dtype=np.float64)[2]
        + transport[2]
        - contact[2]
    )
    payload_bottom_z = target_center_at_transport_z - float(target_half_extent[2])
    drop_xy_inside = bool(
        np.all(release[:2] >= interior_min[:2])
        and np.all(release[:2] <= interior_max[:2])
        and np.all(predrop[:2] >= interior_min[:2])
        and np.all(predrop[:2] <= interior_max[:2])
    )

    highest_preference_satisfied = target_top_z >= highest_top_z - float(highest_tolerance_m)
    checks = {
        "top_facing": float(outward[2]) >= float(minimum_normal_z),
        "highest_visible_package": not require_highest or highest_preference_satisfied,
        "short_lift_vertical_gain": short_lift_vertical_gain
        >= float(minimum_short_lift_z_m),
        "transport_not_below_short_lift": float(transport[2])
        >= float(short_lift[2]) - 1e-6,
        "payload_clears_belt": payload_bottom_z
        >= float(belt_top_z_m) + float(payload_clearance_m),
        "drop_xy_inside_workspace": drop_xy_inside,
        "predrop_above_release": float(predrop[2]) >= float(release[2]) + (0.0 if direct_release else 0.05),
    }
    success = all(checks.values())
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "success": success,
        "status": "RULE_CLEARANCE_VALID" if success else "RULE_REJECTED",
        "failed_checks": failed,
        "checks": checks,
        "highest_required": bool(require_highest),
        "highest_preference_satisfied": bool(highest_preference_satisfied),
        "normal_z": float(outward[2]),
        "target_top_z_m": target_top_z,
        "highest_visible_top_z_m": highest_top_z,
        "short_lift_vertical_gain_m": short_lift_vertical_gain,
        "transport_tcp_m": transport.tolist(),
        "payload_bottom_at_transport_m": payload_bottom_z,
        "minimum_payload_bottom_m": float(belt_top_z_m)
        + float(payload_clearance_m),
        "predrop_position_m": predrop.tolist(),
        "release_position_m": release.tolist(),
    }


def associate_candidate_to_obb(candidate, boxes, max_surface_distance_m=0.02):
    best_name = None
    best_distance = math.inf
    best_rank = math.inf
    for box in boxes:
        distance = point_to_obb_surface_distance(
            candidate.contact_m,
            box["center"],
            box["quaternion_wxyz"],
            box["dimensions"],
        )
        rank = distance
        if candidate.normal[2] >= 0.5:
            rank += 0.25 * abs(
                float(candidate.contact_m[2]) - float(box["center"][2])
            )
        if rank < best_rank:
            best_name = box["name"]
            best_distance = distance
            best_rank = rank
    if best_distance > max_surface_distance_m:
        return None, best_distance
    return best_name, best_distance


def cached_release_height_options(option, cache):
    """Use a known upright goal above the payload clearance, without a downstroke."""
    requested = np.asarray(option['release_position'], dtype=float)
    result = []
    seen = set()
    for item in sorted(cache, key=lambda row: (float(row['height_m']),
                                              not row.get('camera_clear', False))):
        position = np.asarray(item['position_m'], dtype=float)
        if (not item.get('success') or not np.isfinite(position).all()
                or position.shape != (3,) or position[2] < requested[2]-1e-9
                or not np.allclose(position[:2], requested[:2], atol=1e-6, rtol=0.)
                or item.get('joint_positions') is None):
            continue
        roll = int(item['drop_roll_index'])
        if roll in seen:
            continue
        seen.add(roll)
        result.append({**option, 'requested_release_position': requested.tolist(),
            'release_position': position.tolist(), 'predrop_position': position.tolist(),
            'drop_roll_index': roll, 'drop_quaternion_wxyz': tuple(item['quaternion_wxyz']),
            'predrop_joint_positions': list(item['joint_positions']),
            'predrop_joint_candidates': list(item.get('joint_candidates') or [item['joint_positions']]),
            'predrop_joint_source': 'startup_upright_release_cache',
            'predrop_camera_clear': bool(item.get('camera_clear', False)),
            'cached_predrop_height_m': float(position[2]),
            'exact_release_analytic_ik': True,
            'exact_release_analytic_solution_count': len(item.get('joint_candidates') or [item['joint_positions']]),
            'release_goal_policy': 'reachable_upright_height_above_payload_clearance',
            'minimum_safe_release_z_m': float(requested[2])})
    return result


def choose_drop_target(
    boxes,
    target_name,
    current_tcp_position,
    interior_min,
    interior_max,
    grid_size=5,
    object_clearance_m=0.015,
    vertical_clearance_m=0.03,
    minimum_release_tcp_z=0.55,
    predrop_clearance_m=0.17,
    support_floor_z=None,
):
    """Choose a collision-aware release target over the least occupied bin area."""
    target = next((box for box in boxes if box["name"] == target_name), None)
    if target is None:
        raise ValueError(f"target box not found: {target_name}")
    if support_floor_z is not None and not np.isfinite(float(support_floor_z)):
        raise ValueError('Support floor height must be finite')
    interior_min = np.asarray(interior_min, dtype=np.float64)
    interior_max = np.asarray(interior_max, dtype=np.float64)
    target_rotation = quat_wxyz_to_matrix(target["quaternion_wxyz"])
    target_half_extent = np.abs(target_rotation) @ (
        np.asarray(target["dimensions"], dtype=np.float64) * 0.5
    )
    target_center = np.asarray(target["center"], dtype=np.float64)
    tcp_position = np.asarray(current_tcp_position, dtype=np.float64)
    target_below_tcp = max(
        0.01,
        float(tcp_position[2] - (target_center[2] - target_half_extent[2])),
    )

    occupied = []
    for box in boxes:
        if box["name"] == target_name:
            continue
        center = np.asarray(box["center"], dtype=np.float64)
        if not np.all(center[:2] >= interior_min[:2]) or not np.all(
            center[:2] <= interior_max[:2]
        ):
            continue
        rotation = quat_wxyz_to_matrix(box["quaternion_wxyz"])
        half_extent = np.abs(rotation) @ (
            np.asarray(box["dimensions"], dtype=np.float64) * 0.5
        )
        occupied.append((center, half_extent))

    lower = interior_min[:2] + target_half_extent[:2] + object_clearance_m
    upper = interior_max[:2] - target_half_extent[:2] - object_clearance_m
    if np.any(lower > upper):
        raise ValueError("target parcel footprint does not fit inside drop bin")
    x_values = np.linspace(lower[0], upper[0], grid_size)
    y_values = np.linspace(lower[1], upper[1], grid_size)
    bin_center = (interior_min[:2] + interior_max[:2]) * 0.5
    evaluated = []
    for x in x_values:
        for y in y_values:
            center_xy = np.asarray([x, y])
            support_top = float(interior_min[2] if support_floor_z is None else support_floor_z)
            overlap_count = 0
            for center, half_extent in occupied:
                separation = np.abs(center_xy - center[:2])
                overlap_limit = (
                    target_half_extent[:2]
                    + half_extent[:2]
                    + object_clearance_m
                )
                if np.all(separation <= overlap_limit):
                    overlap_count += 1
                    support_top = max(
                        support_top, float(center[2] + half_extent[2])
                    )
            evaluated.append(
                {
                    "xy": center_xy,
                    "support_top_m": support_top,
                    "overlap_count": overlap_count,
                    "nearest_occupied_distance_m": (
                        min(
                            float(np.linalg.norm(center_xy - center[:2]))
                            for center, _ in occupied
                        )
                        if occupied
                        else 0.0
                    ),
                    "center_distance_m": float(np.linalg.norm(center_xy - bin_center)),
                }
            )
    ranked = sorted(
        evaluated,
        key=lambda item: (
            item["support_top_m"],
            item["overlap_count"],
            -item["nearest_occupied_distance_m"],
            item["center_distance_m"],
        ),
    )

    def target_for(item):
        release_z = max(
            minimum_release_tcp_z,
            item["support_top_m"] + target_below_tcp + vertical_clearance_m,
        )
        return {
            "release_position": [
                float(item["xy"][0]),
                float(item["xy"][1]),
                float(release_z),
            ],
            "predrop_position": [
                float(item["xy"][0]),
                float(item["xy"][1]),
                float(release_z + predrop_clearance_m),
            ],
            "support_top_m": item["support_top_m"],
            "target_below_tcp_m": target_below_tcp,
            "overlap_count": item["overlap_count"],
            "nearest_occupied_distance_m": item[
                "nearest_occupied_distance_m"
            ],
        }

    result = target_for(ranked[0])
    result["occupied_count"] = len(occupied)
    # Keep the complete grid. Reachability is robot-state dependent and must be
    # evaluated by the motion planner; truncating here can discard every near-
    # side pose once the lowest stack locations move to the far side of the bin.
    result["alternatives"] = [target_for(item) for item in ranked]
    return result


def box_fits_xy_bounds(box, interior_min, interior_max, clearance_m=0.015):
    """Return whether an oriented box footprint fits inside XY bounds."""
    rotation = quat_wxyz_to_matrix(box["quaternion_wxyz"])
    half_extent = np.abs(rotation) @ (
        np.asarray(box["dimensions"], dtype=np.float64) * 0.5
    )
    interior_min = np.asarray(interior_min, dtype=np.float64)
    interior_max = np.asarray(interior_max, dtype=np.float64)
    available_half_extent = (
        interior_max[:2] - interior_min[:2]
    ) * 0.5 - float(clearance_m)
    return bool(np.all(half_extent[:2] <= available_half_extent))


def axial_payload_envelope(payload, travel_m):
    """Bound a rigid box swept along suction-tool +X through its axial stroke."""
    travel = float(travel_m)
    pose = np.asarray(payload['local_pose'], dtype=np.float64)
    dimensions = np.asarray(payload['dimensions'], dtype=np.float64)
    if (not np.isfinite(travel) or travel < 0. or pose.shape != (4, 4)
            or dimensions.shape != (3,) or not np.isfinite(pose).all()
            or not np.isfinite(dimensions).all() or np.any(dimensions <= 0.)):
        raise ValueError('Invalid payload box or axial travel')
    envelope = pose.copy()
    envelope[:3, 3] += np.array([travel * .5, 0., 0.])
    return {**payload, 'local_pose': envelope,
            'dimensions': dimensions + travel * np.abs(pose[0, :3]),
            'nominal_local_pose': pose.copy(), 'nominal_dimensions': dimensions.copy(),
            'axial_travel_m': travel}
