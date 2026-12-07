"""Conservative per-row AABB certificates for the exact pad clearance gate."""
import os

import numpy as np


def pad_gaps(hull, centers, rotations, dimensions, *, minimum_gap_m):
    original = hull.sufficient_gaps
    if os.environ.get('LITEARM_MIXED_PAD_CERTIFICATES', '0') != '1':
        return original(centers, rotations, dimensions, minimum_gap_m=minimum_gap_m)
    # Match the source validation, including proper rotation matrices.
    centers = np.asarray(centers, dtype=float)
    rotations = np.asarray(rotations, dtype=float)
    dimensions = np.asarray(dimensions, dtype=float)
    if (centers.ndim != 2 or centers.shape[1:] != (3,)
            or rotations.shape != (len(centers), 3, 3) or dimensions.shape != (3,)
            or not all(np.isfinite(v).all() for v in (centers, rotations, dimensions))
            or np.any(dimensions <= 0.) or not np.isfinite(minimum_gap_m) or minimum_gap_m < 0.
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-7)
            or not np.allclose(np.linalg.det(rotations), 1., atol=1e-7)):
        return original(centers, rotations, dimensions, minimum_gap_m=minimum_gap_m)
    extent = np.abs(rotations) @ (dimensions * .5)
    lower = np.maximum(hull.vertex_low-centers-extent,
                       centers-extent-hull.vertex_high).max(axis=1)
    remaining = lower < minimum_gap_m + 1e-12
    if remaining.all():
        return original(centers, rotations, dimensions, minimum_gap_m=minimum_gap_m)
    if remaining.any():
        lower[remaining] = original(centers[remaining], rotations[remaining], dimensions,
                                    minimum_gap_m=minimum_gap_m)
    return lower
