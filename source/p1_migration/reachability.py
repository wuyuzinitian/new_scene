"""Evaluate representative P1 pick/place poses without moving scene assets."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from litearm_migration.assets import transform
from .preview import ARM_JOINTS


class ArmIK:
    def __init__(self, urdf):
        root = ET.parse(urdf).getroot()
        parents = {node.find('child').get('link'): node for node in root.findall('joint')}
        tip = 'graspgen_base'
        self.chain = []
        while tip in parents:
            joint = parents[tip]
            name = joint.get('name')
            index = ARM_JOINTS.index(name) if name in ARM_JOINTS else None
            axis = None if index is None else np.fromstring(joint.find('axis').get('xyz'), sep=' ')
            self.chain.insert(0, (transform(joint.find('origin')), index, axis))
            tip = joint.find('parent').get('link')
        self.bounds = np.array([[float(root.find(f'joint[@name="{name}"]/limit').get(key))
                                 for name in ARM_JOINTS] for key in ('lower', 'upper')])
        self.seeds = np.vstack([np.zeros(6), np.random.default_rng(42).uniform(*self.bounds, (8, 6))])

    def fk(self, q):
        return self._forward(q)

    def _forward(self, q, axes=None, pivots=None):
        pose = np.eye(4)
        for fixed, index, axis in self.chain:
            pose = pose @ fixed
            if index is not None:
                if axes is not None:
                    axes[index] = pose[:3, :3] @ axis
                    pivots[index] = pose[:3, 3]
                pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(q[index] * axis).as_matrix()
        return pose

    def offset_jacobian(self, q, tip_from_body):
        axes = np.empty((len(q), 3))
        pivots = np.empty_like(axes)
        pose = self._forward(q, axes, pivots) @ tip_from_body
        linear = np.cross(axes, pose[:3, 3] - pivots)
        return linear.T, axes.T, pose[:3, :3]

    def solve(self, position, rotation, seed=None):
        def residual(q):
            pose = self.fk(q)
            return np.r_[pose[:3, 3] - position,
                         .3 * Rotation.from_matrix(rotation.T @ pose[:3, :3]).as_rotvec()]

        candidates = self.seeds if seed is None else np.vstack([seed, self.seeds])
        for initial in candidates:
            result = least_squares(residual, initial, bounds=self.bounds, max_nfev=70)
            r = result.fun
            if np.linalg.norm(r[:3]) <= .002 and np.linalg.norm(r[3:]) <= .003:
                return result.x
        return None


def audit(report):
    ik = ArmIK(report['assembly_urdf'])
    base = np.asarray(report['robot_base_m'])
    base_axes = np.asarray(report['robot_axes_world'])
    feed_center, feed_axes = np.asarray(report['feed_center_m']), np.asarray(report['feed_axes_world'])
    belt = report['placement_belt']
    place_center, place_axes = np.asarray(belt['center_m']), np.asarray(belt['axes_world'])
    results = []
    zones = [('feed', feed_center, feed_axes, ((x, y) for x in (1.1, 1.25, 1.4) for y in (.18, .32))),
             ('place', place_center, place_axes, ((x, 0.) for x in (-.45, 0., .45)))]
    for label, center, axes, coordinates in zones:
        for x, y in coordinates:
            # Diagnostic only: 80 mm above the bearing surface represents a
            # small parcel face, not a generated or executable grasp.
            contact = center + np.array([x, y, .09]) @ axes
            result = dict(zone=label, reference_face_m=contact.tolist(), reachable=False)
            for tilt in (0., -30., 30., -45., 45.):
                for closing in axes[:2]:
                    normal = axes[2]
                    orientation = np.column_stack((closing, np.cross(-normal, closing), -normal))
                    orientation = orientation @ Rotation.from_euler('x', tilt, degrees=True).as_matrix()
                    target = contact - .195 * orientation[:, 2]
                    rotation = base_axes @ orientation
                    q = ik.solve(base_axes @ (target - base), rotation)
                    if q is None:
                        continue
                    pre = ik.solve(base_axes @ (target - base - .07 * orientation[:, 2]), rotation, q)
                    if pre is not None:
                        result.update(reachable=True, tilt_deg=tilt, tcp_m=target.tolist(),
                                      contact_joints_rad=q.tolist(), pregrasp_joints_rad=pre.tolist())
                        break
                if result['reachable']:
                    break
            results.append(result)
    return dict(results=results, scope='Multi-start geometric IK and endpoint limits only; '
                'not a collision or continuous-route certificate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(json.loads(args.preflight.read_text()))
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
