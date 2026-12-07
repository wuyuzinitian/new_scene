"""Check payload corners against the two physical side rails."""
import os

import numpy as np
from scipy.spatial.transform import Rotation


def enabled():
    return os.environ.get('LITEARM_CHECK_PLACEMENT_RAILS') == '1'


def rail_overlaps(centers, rotations, half, rail):
    q = np.asarray(rail['quaternion_wxyz'])
    other = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    offset = centers - np.asarray(rail['center'])
    other_half = np.asarray(rail['dimensions']) / 2
    on_faces = abs(offset @ other) < (abs(other.T @ rotations) @ half + other_half)
    indices = np.flatnonzero(on_faces.all(axis=1))
    hits = np.zeros(len(centers), dtype=bool)
    if not len(indices):
        return hits
    rotations = rotations[indices]
    a = rotations.transpose(0, 2, 1)
    b = np.broadcast_to(other.T, a.shape)
    cross = np.cross(a[:, :, None], b[:, None, :]).reshape(len(a), 9, 3)
    axes = np.concatenate([a, cross], axis=1)
    gaps = (abs(np.einsum('nij,nj->ni', axes, offset[indices]))
            - abs(axes @ rotations) @ half - abs(axes @ other) @ other_half)
    degenerate = np.linalg.norm(axes, axis=2) < 1e-10
    hits[indices] = ((gaps < 0.) | degenerate).all(axis=1)
    return hits


def invalid_states(ee_pose, payload, rails):
    raw = ee_pose.quaternion.detach().cpu().numpy()
    tool_rot = Rotation.from_quat(raw[:, [1, 2, 3, 0]]).as_matrix()
    tool_pos = ee_pose.position.detach().cpu().numpy()
    local = np.asarray(payload['local_pose'])
    centers = tool_pos + tool_rot @ local[:3, 3]
    rotations = tool_rot @ local[:3, :3]
    half = np.asarray(payload['dimensions']) / 2
    return {rail['name']: rail_overlaps(centers, rotations, half, rail) for rail in rails}


def active_rails(planner, names, active):
    boxes = getattr(planner, '_collision_cuboids', {})
    return [boxes[name] for name, on in zip(names, active)
            if on and name in ('placement_frame_0', 'placement_frame_1') and name in boxes]
