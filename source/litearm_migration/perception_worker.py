"""Use the V2 grasp worker with optional LiteArm geometry optimizations."""
from importlib.util import module_from_spec, spec_from_file_location
import os

import numpy as np

from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline.perception_geometry import points_inside_oriented_boxes as exact_inside


def foreground_pixels(masks, pixels, shape):
    if masks.ndim != 3 or masks.shape[1:] != shape:
        raise ValueError('SAM masks and RGB-D dimensions differ')
    # Preserve every point consumed by any SAM instance, in its original order.
    return np.any(masks, axis=0)[pixels[:, 1], pixels[:, 0]]


def load_masked_backend():
    from .runtime_overlay import DIRECTORY

    spec = spec_from_file_location('litearm_grasp_perception', DIRECTORY/'grasp_perception.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def points_inside_oriented_boxes(points_robot_m, boxes, margin_m=0.):
    points = np.asarray(points_robot_m, dtype=np.float64)
    margin = float(margin_m)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not np.isfinite(margin) or margin < 0.):
        return exact_inside(points, boxes, margin)
    inside = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 0], kind='stable')
    x = points[order, 0]
    for box in boxes:
        center = np.asarray(box['center'], dtype=float)
        dims = np.asarray(box['dimensions'], dtype=float)
        quat = np.asarray(box['quaternion_wxyz'], dtype=float)
        norm = np.linalg.norm(quat)
        if (center.shape != (3,) or dims.shape != (3,) or quat.shape != (4,)
                or not np.isfinite(center).all() or not np.isfinite(dims).all()
                or not np.isfinite(norm) or norm < 1e-10 or np.any(dims <= 0.)):
            inside |= exact_inside(points, [box], margin)
            continue
        half = dims * .5 + margin
        extent = np.abs(quat_wxyz_to_matrix(quat)) @ half
        pad = 64 * np.finfo(float).eps * max(1., np.linalg.norm(half), float(np.max(abs(center))))
        low, high = center - extent - pad, center + extent + pad
        first = np.searchsorted(x, low[0], side='left')
        last = np.searchsorted(x, high[0], side='right')
        ids = order[first:last]
        selected = points[ids]
        keep = (~inside[ids] & (selected[:, 1] >= low[1]) & (selected[:, 1] <= high[1])
                & (selected[:, 2] >= low[2]) & (selected[:, 2] <= high[2]))
        ids = ids[keep]
        if len(ids):
            inside[ids] = exact_inside(points[ids], [box], margin)
    return inside


if __name__ == '__main__':
    if os.environ.get('LITEARM_MASKED_GRASP_GEOMETRY') == '1':
        grasp_perception = load_masked_backend()
    else:
        from isaaclab_pipeline import grasp_perception

    if os.environ.get('LITEARM_FIXTURE_BROADPHASE') == '1':
        grasp_perception.points_inside_oriented_boxes = points_inside_oriented_boxes
    grasp_perception.main()
