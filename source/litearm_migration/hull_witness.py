"""Strict shared-interior witnesses avoid expensive SAT for intersecting hulls."""
import functools
import os

import numpy as np


def interior_overlap(first, second, center, rotation):
    # Bounding-box centers are only candidates, not assumed interior points.
    # Requiring strict depth in BOTH hulls excludes touching/roundoff cases.
    margin = 1e-8
    a = (first.vertex_low + first.vertex_high) * .5
    b = (second.vertex_low + second.vertex_high) * .5
    for point_a, point_b in ((a, (a-center) @ rotation),
                             (rotation @ b+center, b)):
        da = -(first.axes @ point_a + first.offsets).max()
        db = -(second.axes @ point_b + second.offsets).max()
        if da > margin and db > margin:
            return -float(min(da, db))
    vertices = second.vertices @ rotation.T + center
    low = np.maximum(first.vertex_low, vertices.min(0))
    high = np.minimum(first.vertex_high, vertices.max(0))
    if np.all(high-low > 2.*margin):
        point = (low+high)*.5
        da = -(first.axes @ point + first.offsets).max()
        db = -(second.axes @ ((point-center) @ rotation) + second.offsets).max()
        if da > margin and db > margin:
            return -float(min(da, db))
    return None


def install():
    if os.environ.get('LITEARM_HULL_INTERIOR_WITNESS', '1') != '1':
        return
    from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
    original = ConvexSeparationProbe.sufficient_convex_gap
    if getattr(original, '_litearm_interior_witness', False):
        return

    @functools.wraps(original)
    def query(self, other, center, rotation, *, minimum_gap_m=0.):
        center = np.asarray(center, dtype=float)
        rotation = np.asarray(rotation, dtype=float)
        # Keep the source validation/error contract for malformed inputs.
        valid = (isinstance(other, ConvexSeparationProbe) and center.shape == (3,)
                 and rotation.shape == (3, 3) and np.isfinite(center).all()
                 and np.isfinite(rotation).all() and np.isfinite(minimum_gap_m)
                 and minimum_gap_m >= 0.
                 and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
                 and np.isclose(np.linalg.det(rotation), 1., atol=1e-7))
        if valid:
            overlap = interior_overlap(self, other, center, rotation)
            if overlap is not None:
                return overlap
        return original(self, other, center, rotation, minimum_gap_m=minimum_gap_m)

    query._litearm_interior_witness = True
    ConvexSeparationProbe.sufficient_convex_gap = query
