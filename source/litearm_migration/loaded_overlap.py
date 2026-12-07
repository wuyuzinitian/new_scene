"""Conservative broad phase for the loaded source-hull narrow phase."""

import os
import numpy as np
from scipy.spatial.transform import Rotation


def obstacle_hits(query, spheres, poses, sizes, active):
    if os.environ.get('LITEARM_LOADED_HULL_BROADPHASE') != '1':
        return {i: query(spheres, poses[i], sizes[i]) > 0. for i in active}
    spheres = np.asarray(spheres, dtype=np.float64)
    if not len(active) or not np.isfinite(spheres).all():
        return {i: query(spheres, poses[i], sizes[i]) > 0. for i in active}
    live = spheres[..., 3] > 0.
    empty = np.zeros(spheres.shape[:-1], dtype=bool)
    if not live.any():
        return dict.fromkeys(active, empty)
    clouds = spheres[live]
    low = (clouds[:, :3] - clouds[:, 3:]).min(axis=0)
    high = (clouds[:, :3] + clouds[:, 3:]).max(axis=0)
    inverse = np.asarray(poses[active], dtype=np.float64)
    half = np.asarray(sizes[active, :3], dtype=np.float64) / 2.
    rotation = Rotation.from_quat(inverse[:, [4, 5, 6, 3]]).as_matrix().transpose(0, 2, 1)
    center = -(rotation @ inverse[:, :3, None])[..., 0]
    extent = (np.abs(rotation) @ half[..., None])[..., 0]
    # A positive gap is a sufficient rejection witness. Near-tangent pairs
    # deliberately go through the original signed-depth test.
    separated = ((center - extent > high + 1e-9) |
                 (center + extent < low - 1e-9)).any(axis=1)
    return {i: empty if clear else query(spheres, poses[i], sizes[i]) > 0.
            for i, clear in zip(active, separated)}
