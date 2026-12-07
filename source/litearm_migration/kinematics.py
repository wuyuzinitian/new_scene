"""Seven-DOF URDF kinematics; installation diagnostics, not a path planner."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .assets import JOINT_NAMES, transform


class LiteArmKinematics:
    def __init__(self, urdf, tip='graspgen_base'):
        root = ET.parse(urdf).getroot()
        parents = {j.find('child').get('link'): j for j in root.findall('joint')}
        chain = []
        while tip in parents:
            joint = parents[tip]
            chain.append(joint)
            tip = joint.find('parent').get('link')
        self.chain = []
        for j in reversed(chain):
            kind = j.get('type')
            index = JOINT_NAMES.index(j.get('name')) if kind != 'fixed' else None
            axis = np.fromstring(j.find('axis').get('xyz'), sep=' ') if index is not None else None
            self.chain.append((transform(j.find('origin')), index, axis))
        limits = [root.find(f'joint[@name="{n}"]/limit') for n in JOINT_NAMES]
        self.lower = np.array([float(n.get('lower')) for n in limits])
        self.upper = np.array([float(n.get('upper')) for n in limits])

    def fk(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('Expected seven finite arm joint angles')
        result = np.eye(4)
        for origin, index, axis in self.chain:
            result = result @ origin
            if index is not None:
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
                result = result @ motion
        return result

    def solve(self, pose, reference, seeds=12):
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('Expected finite 4x4 pose')
        rng = np.random.default_rng(42)
        starts = [np.clip(reference, self.lower + 1e-8, self.upper - 1e-8)]
        starts += list(rng.uniform(self.lower, self.upper, size=(seeds - 1, 7)))

        def residual(q):
            actual = self.fk(q)
            return np.r_[actual[:3, 3] - pose[:3, 3],
                .3 * Rotation.from_matrix(pose[:3, :3].T @ actual[:3, :3]).as_rotvec()]

        solutions = []
        for seed in starts:
            result = least_squares(residual, seed, bounds=(self.lower, self.upper),
                max_nfev=120, ftol=1e-7, xtol=1e-7, gtol=1e-7)
            error = residual(result.x)
            if np.linalg.norm(error[:3]) < .002 and np.linalg.norm(error[3:]) / .3 < .01:
                solutions.append(result.x)
                if np.linalg.norm(result.x - reference) < .01:
                    break
        return sorted(solutions, key=lambda q: np.linalg.norm(q - reference))
