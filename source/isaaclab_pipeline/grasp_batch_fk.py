"""Vectorized URDF FK for independent collision-query states."""
import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_asset import origin_transform


class BatchLinkPoses:
    def __init__(self, root):
        joints = list(root.findall('joint'))
        children = {joint.find('child').get('link') for joint in joints}
        roots = {link.get('name') for link in root.findall('link')} - children
        if len(roots) != 1:
            raise ValueError('Expected one URDF root')
        self.root = roots.pop()
        self.steps = []
        known = {self.root}
        while joints:
            ready = [joint for joint in joints if joint.find('parent').get('link') in known]
            if not ready:
                raise ValueError('Disconnected URDF')
            for joint in ready:
                parent = joint.find('parent').get('link')
                child = joint.find('child').get('link')
                mimic = joint.find('mimic')
                axis = joint.find('axis')
                self.steps.append((parent, child, joint.get('name'), joint.get('type'),
                    origin_transform(joint.find('origin')),
                    np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else None,
                    None if mimic is None else (mimic.get('joint'),
                        float(mimic.get('multiplier', 1)), float(mimic.get('offset', 0)))))
                known.add(child)
                joints.remove(joint)

    def __call__(self, names, rows, fixed=None):
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != len(names) or not np.isfinite(rows).all():
            raise ValueError('Expected finite joint state rows')
        count = len(rows)
        values = dict(fixed or {})
        values.update(zip(names, rows.T))
        frames = {self.root: np.broadcast_to(np.eye(4), (count, 4, 4))}
        for parent, child, name, kind, origin, axis, mimic in self.steps:
            angle = values.get(name, 0.)
            if mimic is not None:
                source, multiplier, offset = mimic
                angle = values.get(source, 0.) * multiplier + offset
            transform = np.broadcast_to(origin, (count, 4, 4))
            if kind in ('revolute', 'continuous'):
                motion = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
                motion[:, :3, :3] = Rotation.from_rotvec(
                    np.broadcast_to(angle, (count,))[:, None] * axis).as_matrix()
                transform = transform @ motion
            elif kind == 'prismatic':
                transform = transform.copy()
                transform[:, :3, 3] += np.broadcast_to(angle, (count,))[:, None] * axis
            elif kind != 'fixed':
                raise ValueError(f'Unsupported joint type: {kind}')
            frames[child] = frames[parent] @ transform
        return frames
