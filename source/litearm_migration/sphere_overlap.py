"""Cheap separating-axis witnesses for native sphere/box overlap masks."""
import os
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from numba import njit
except ImportError:
    njit = None


def _overlap_mask(local, radii, half):
    result = np.zeros(radii.shape, dtype=np.bool_)
    for row in range(radii.shape[0]):
        for sphere in range(radii.shape[1]):
            r = radii[row, sphere]
            if r <= 0.:
                continue
            x = abs(local[row, sphere, 0]) - half[0]
            y = abs(local[row, sphere, 1]) - half[1]
            z = abs(local[row, sphere, 2]) - half[2]
            # The guard excludes near-tangent cases from the cheap rejection.
            if max(x, y, z) > r + 1e-12:
                continue
            a, b, c = max(x, 0.), max(y, 0.), max(z, 0.)
            outside = np.sqrt((a*a + b*b) + c*c)
            inside = min(max(max(x, y), z), 0.)
            result[row, sphere] = r - (outside + inside) > 0.
    return result


try:
    _kernel = njit(cache=True, fastmath=False, nogil=True)(_overlap_mask) if njit else None
except (RuntimeError, OSError):
    _kernel = None


def prepared_query(spheres, original_depths):
    if _kernel is None or os.environ.get('LITEARM_FAST_SPHERE_OVERLAP', '0') != '1':
        return lambda pose, dims: original_depths(spheres, pose, dims) > 0.
    packed = np.asarray(spheres, dtype=np.float64)
    if packed.ndim != 3 or packed.shape[-1] != 4 or not np.isfinite(packed).all():
        return lambda pose, dims: original_depths(spheres, pose, dims) > 0.

    def compare(pose, dimensions):
        inverse = np.asarray(pose, dtype=np.float64)
        rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
        local = packed[..., :3] @ rotation.T + inverse[:3]
        half = np.asarray(dimensions[:3], dtype=np.float64) / 2
        if not np.isfinite(local).all() or not np.isfinite(half).all():
            return original_depths(spheres, pose, dimensions) > 0.
        return _kernel(local, packed[..., 3], half)

    return compare


def warm(original_depths):
    global _kernel
    if _kernel is not None and os.environ.get('LITEARM_FAST_SPHERE_OVERLAP', '0') == '1':
        try:
            prepared_query(np.ones((2, 2, 4)), original_depths)(
                [0., 0., 0., 1., 0., 0., 0.], [1., 1., 1.])
        except Exception as error:
            _kernel = None
            warnings.warn(f'LiteArm sphere-overlap JIT unavailable; using original: {error}',
                          RuntimeWarning)
