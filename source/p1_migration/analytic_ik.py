"""Closed-form pose IK for the ER7-910's planar shoulder and XYX wrist."""

import numpy as np

from .reachability import ArmIK


class AnalyticER7:
    def __init__(self, urdf):
        arm = ArmIK(urdf)
        active = [(fixed, axis) for fixed, index, axis in arm.chain if index is not None]
        fixed = np.linalg.multi_dot([t for t, i, _ in arm.chain if i is None])
        origins = np.stack([joint[:3, 3] for joint, _ in active])
        if not (np.allclose([axis for _, axis in active],
                            [[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]])
                and np.allclose([t[:3, :3] for t, _ in active], np.eye(3))
                and np.allclose(origins[[0, 5]], 0.) and np.allclose(origins[1, 1], 0.)
                and np.allclose(origins[2, :2], 0.) and np.allclose(origins[3, :2], 0.)
                and np.allclose(origins[4, 1:], 0.)
                and all(row[1] is not None for row in arm.chain[:6])):
            raise ValueError('URDF does not match the ER7-910 analytic chain')
        self.limits = arm.bounds
        self.shoulder_x, _, self.shoulder_z = origins[1]
        self.upper_length = origins[2, 2]
        fore_x, fore_z = origins[4, 0], origins[3, 2]
        self.lower_length = np.hypot(fore_x, fore_z)
        self.beta_offset = np.arctan2(fore_x, fore_z)
        self.tip = fixed

    def solve(self, poses, seed=None):
        """Return (N,8,6) nearest periodic branches and a corresponding valid mask."""
        poses = np.asarray(poses, dtype=float)
        seed = np.zeros(6) if seed is None else np.asarray(seed, dtype=float)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or seed.shape != (6,):
            raise ValueError('Expected batched 4x4 poses and one six-joint seed')
        wrist_rotation = poses[:, :3, :3] @ self.tip[:3, :3].T
        wrist = poses[:, :3, 3] - wrist_rotation @ self.tip[:3, 3]
        r = np.linalg.norm(wrist[:, :2], axis=1)
        q1 = np.arctan2(wrist[:, 1], wrist[:, 0])
        q1 = np.where(r > 1e-10, q1, seed[0])
        branches, reachable = [], []
        for sign in (1., -1.):
            shoulder = q1 + (np.pi if sign < 0. else 0.)
            x, z = sign * r - self.shoulder_x, wrist[:, 2] - self.shoulder_z
            l1, l2 = self.upper_length, self.lower_length
            c = (x * x + z * z - l1 * l1 - l2 * l2) / (2. * l1 * l2)
            elbow = np.arccos(np.clip(c, -1., 1.))
            for beta in (elbow, -elbow):
                pitch = np.arctan2(x, z) - np.arctan2(l2 * np.sin(beta), l1 + l2 * np.cos(beta))
                elbow_joint = beta - self.beta_offset
                phi = pitch + elbow_joint
                s, cs = np.sin(shoulder), np.cos(shoulder)
                t, ct = np.sin(phi), np.cos(phi)
                first_three = np.stack((cs * ct, -s, cs * t, s * ct, cs, s * t,
                                        -t, np.zeros_like(t), ct), axis=-1).reshape(-1, 3, 3)
                residual = first_three.transpose(0, 2, 1) @ wrist_rotation
                sin_b = np.linalg.norm(residual[:, 1:, 0], axis=1)
                b = np.arctan2(sin_b, residual[:, 0, 0])
                a = np.arctan2(residual[:, 1, 0], -residual[:, 2, 0])
                d = np.arctan2(residual[:, 0, 1], residual[:, 0, 2])
                singular = sin_b < 1e-9
                a = np.where(singular, seed[3], a)
                d = np.where(singular, np.arctan2(residual[:, 2, 1], residual[:, 1, 1]) - a, d)
                for j4, j5, j6 in ((a, b, d), (a + np.pi, -b, d + np.pi)):
                    branches.append(np.stack((shoulder, pitch, elbow_joint, j4, j5, j6), axis=-1))
                    reachable.append(np.abs(c) <= 1. + 1e-10)
        raw = np.stack(branches, axis=1)
        offsets = 2. * np.pi * np.arange(-2, 3)
        angles = raw[..., None] + offsets
        valid = (angles >= self.limits[0, :, None] - 1e-9) & (angles <= self.limits[1, :, None] + 1e-9)
        cost = np.where(valid, np.abs(angles - seed[:, None]), np.inf)
        index = np.argmin(cost, axis=-1)
        nearest = np.take_along_axis(angles, index[..., None], axis=-1)[..., 0]
        return nearest, (valid.any(axis=-1).all(axis=-1) & np.stack(reachable, axis=1))
