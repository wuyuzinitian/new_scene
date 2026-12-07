"""Deterministic perception perturbations for ParcelSort-Hard."""

from __future__ import annotations

import math

import numpy as np


def corrupt_points_mm(
    points_mm,
    pixels,
    noise_std_mm=0.0,
    hole_rate=0.0,
    edge_erosion_px=0,
    local_dropout_regions=0,
    local_dropout_radius_px=0,
    seed=0,
):
    points = np.asarray(points_mm)
    pixels = np.asarray(pixels)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) != len(pixels):
        raise ValueError("points and pixels must have matching first dimensions")
    if (
        noise_std_mm < 0
        or not 0.0 <= hole_rate < 1.0
        or edge_erosion_px < 0
        or local_dropout_regions < 0
        or local_dropout_radius_px < 0
    ):
        raise ValueError("invalid depth corruption configuration")
    record = {
        "input_points": int(len(points)), "output_points": int(len(points)),
        "noise_std_mm": float(noise_std_mm), "hole_rate": float(hole_rate),
        "edge_erosion_px": int(edge_erosion_px),
        "local_dropout_regions": int(local_dropout_regions),
        "local_dropout_radius_px": int(local_dropout_radius_px), "seed": int(seed),
    }
    if noise_std_mm == hole_rate == edge_erosion_px == local_dropout_regions == 0:
        return points.astype(np.float32, copy=True), pixels.copy(), record
    points = np.asarray(points, dtype=np.float64)
    generator = np.random.default_rng(int(seed))
    keep = np.ones(len(points), dtype=bool)

    if edge_erosion_px and len(points):
        width = int(pixels[:, 0].max()) + 1
        height = int(pixels[:, 1].max()) + 1
        depth = np.full((height, width), np.nan, dtype=np.float64)
        depth[pixels[:, 1], pixels[:, 0]] = points[:, 2]
        valid = np.isfinite(depth)
        edge = np.zeros_like(valid)
        # Mark both sides of geometric depth discontinuities and the valid side
        # of missing-depth boundaries, then erode a fixed pixel-radius band.
        for dv, du in ((0, 1), (1, 0)):
            first = depth[: height - dv or None, : width - du or None]
            second = depth[dv:, du:]
            first_valid = np.isfinite(first)
            second_valid = np.isfinite(second)
            discontinuity = (first_valid != second_valid) | (
                first_valid & second_valid & (np.abs(first - second) > 10.0)
            )
            edge[: height - dv or None, : width - du or None] |= discontinuity
            edge[dv:, du:] |= discontinuity
        radius = int(edge_erosion_px)
        dilated = np.zeros_like(edge)
        padded = np.pad(edge, radius)
        for dv in range(-radius, radius + 1):
            for du in range(-radius, radius + 1):
                if du * du + dv * dv > radius * radius:
                    continue
                row = radius + dv
                column = radius + du
                dilated |= padded[row : row + height, column : column + width]
        keep &= ~dilated[pixels[:, 1], pixels[:, 0]]

    if local_dropout_regions and local_dropout_radius_px and np.any(keep):
        available = np.flatnonzero(keep)
        centers = pixels[
            generator.choice(
                available,
                size=int(local_dropout_regions),
                replace=len(available) < int(local_dropout_regions),
            )
        ]
        radius_squared = float(local_dropout_radius_px) ** 2
        for center in centers:
            delta = pixels.astype(np.float64) - center
            keep &= np.square(delta).sum(axis=1) > radius_squared

    keep &= generator.random(len(points)) >= float(hole_rate)
    output = points[keep].copy()
    kept_pixels = pixels[keep].copy()
    if noise_std_mm > 0:
        old_depth = output[:, 2].copy()
        new_depth = np.maximum(1.0, old_depth + generator.normal(0.0, noise_std_mm, len(output)))
        scale = new_depth / np.maximum(old_depth, 1.0e-6)
        output *= scale[:, None]
    record["output_points"] = int(len(output))
    return output.astype(np.float32), kept_pixels, record


def _axis_angle_matrix(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.asarray([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def _quaternion_xyzw_to_matrix(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _matrix_to_quaternion_xyzw(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = np.trace(matrix)
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    else:
        index = int(np.argmax(np.diag(matrix)))
        next_a, next_b = (1, 2) if index == 0 else ((2, 0) if index == 1 else (0, 1))
        scale = math.sqrt(1.0 + matrix[index, index] - matrix[next_a, next_a] - matrix[next_b, next_b]) * 2.0
        quaternion = np.zeros(4)
        quaternion[index] = 0.25 * scale
        quaternion[next_a] = (matrix[next_a, index] + matrix[index, next_a]) / scale
        quaternion[next_b] = (matrix[next_b, index] + matrix[index, next_b]) / scale
        quaternion[3] = (matrix[next_b, next_a] - matrix[next_a, next_b]) / scale
    return quaternion / np.linalg.norm(quaternion)


def perturb_extrinsic(extrinsic, translation_mm=0.0, rotation_deg=0.0, seed=0):
    if translation_mm < 0 or rotation_deg < 0:
        raise ValueError("calibration perturbation magnitudes must be non-negative")
    generator = np.random.default_rng(int(seed))
    translation = np.asarray(extrinsic["translation_m"], dtype=np.float64).copy()
    rotation = _quaternion_xyzw_to_matrix(extrinsic["quaternion_xyzw"])
    if translation_mm > 0:
        direction = generator.normal(size=3)
        direction /= np.linalg.norm(direction)
        translation += direction * translation_mm / 1000.0
    if rotation_deg > 0:
        axis = generator.normal(size=3)
        perturbation = _axis_angle_matrix(axis, math.radians(rotation_deg))
        rotation = perturbation @ rotation
    return {
        "translation_m": translation.tolist(),
        "quaternion_xyzw": _matrix_to_quaternion_xyzw(rotation).tolist(),
    }
