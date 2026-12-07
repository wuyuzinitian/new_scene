"""Refine a rejected cylinder bounding box, without clearing other constraints."""
from functools import lru_cache
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation

from .assets import OUTPUT
from .scene import BASE_POSITION


def enabled():
    return os.environ.get('LITEARM_EXACT_LOADED_CYLINDERS') == '1'


@lru_cache(maxsize=2)
def _cylinders(path, inode, size, mtime_ns):
    manifest = json.loads(path.read_text())
    output = {}
    for box in manifest['static_cuboids']:
        if box['representation'] != 'cylinder_bounding_box':
            continue
        center = np.asarray(box['position_m']) - BASE_POSITION
        q = np.asarray(box['quaternion_wxyz'])
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        output[box['name']] = (center, rotation, np.asarray(box['dimensions_m']))
    return output


def cylinders():
    return _cylinders(*source_signature())


def source_signature():
    path = OUTPUT/'manifest.json'
    stat = path.stat()
    return path, stat.st_ino, stat.st_size, stat.st_mtime_ns


def sphere_gaps(spheres, center, rotation, dimensions):
    local = (spheres[..., :3] - center) @ rotation
    radial = np.linalg.norm(local[..., :2], axis=-1) - dimensions[0]/2
    axial = abs(local[..., 2]) - dimensions[2]/2
    signed = np.hypot(np.maximum(radial, 0.), np.maximum(axial, 0.))
    signed += np.minimum(np.maximum(radial, axial), 0.)
    return np.where(spheres[..., 3] > 0., signed - spheres[..., 3], np.inf)


def candidate_groups(spheres, names, sizes, poses, active, excluded, known):
    from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations

    if not np.isfinite(spheres).all():
        return {}
    removals = [[] for _ in spheres]
    for i, name in enumerate(names):
        if name not in known or name in excluded or not active[i]:
            continue
        center, rotation, dimensions = known[name]
        inverse = poses[i]
        if not np.allclose(sizes[i][:3], dimensions, rtol=0., atol=5e-6):
            continue
        inverse_rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
        if (not np.allclose(inverse_rotation, rotation.T, rtol=0., atol=5e-6)
                or not np.allclose(inverse[:3], -rotation.T @ center, rtol=0., atol=5e-6)):
            continue
        proxy_overlap = (obstacle_sphere_penetrations(spheres, inverse, sizes[i]) > 0.).any(axis=1)
        hit = np.flatnonzero(proxy_overlap)
        if not len(hit):
            continue
        # Leave a small numerical guard beyond the URDF surface. The native
        # world and self checks will be retried, not assumed to have passed.
        clear = (sphere_gaps(spheres[hit], center, rotation, dimensions) > .0001).all(axis=1)
        for row in hit[clear]:
            removals[row].append(name)
    groups = {}
    for row, removal in enumerate(removals):
        if removal:
            groups.setdefault(tuple(removal), []).append(row)
    return groups


def retry(planner, joint_names, rows, spheres, valid, names, sizes, poses, active, excluded):
    rejected = np.flatnonzero(~valid)
    if not enabled() or not len(rejected):
        return 0
    rescued = 0
    for removed, local in candidate_groups(spheres[rejected], names, sizes, poses,
                                           active, excluded, cylinders()).items():
        indices = rejected[local]
        planner.set_obstacle_states([(name, False) for name in removed])
        try:
            checked = np.asarray(planner.check_states(joint_names, rows[indices]), dtype=bool)
            if checked.shape != (len(indices),):
                raise RuntimeError('Incomplete physical-cylinder retry')
            valid[indices] = checked
            rescued += int(np.count_nonzero(checked))
        finally:
            planner.set_obstacle_states([(name, True) for name in removed])
    return rescued
