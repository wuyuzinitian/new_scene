import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from scripts.audit_grasp_workspace import PositionKinematics, parcel_samples, top_normal_geometric_bound
from isaaclab_pipeline.grasp_asset import link_poses
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES, PIPER_HOME_JOINTS


class WorkspaceAuditContract(unittest.TestCase):
    def test_geometric_bound_does_not_exclude_known_physical_poses(self):
        kin = PositionKinematics()
        for q in np.random.default_rng(68).uniform(kin.limits[:, 0], kin.limits[:, 1], (24, 6)):
            pose = link_poses(kin.root, dict(zip(PIPER_ARM_JOINT_NAMES, q)))['grasp_tcp']
            bound = top_normal_geometric_bound(kin, pose[:3, 3], -pose[:3, 2])
            self.assertTrue(bound['applicable'])
            self.assertFalse(bound['unreachable_for_any_yaw'])
        self.assertTrue(top_normal_geometric_bound(kin, [10., 10., 10.], [0., 0., 1.])[
            'unreachable_for_any_yaw'])

    def test_tcp_fk_and_jacobian_against_independent_urdf_and_difference(self):
        kin = PositionKinematics()
        for q in np.random.default_rng(19).uniform(kin.limits[:, 0], kin.limits[:, 1], (12, 6)):
            point, jac = kin.position_jacobian(q)
            expected = link_poses(kin.root, dict(zip(PIPER_ARM_JOINT_NAMES, q)))['grasp_tcp'][:3, 3]
            np.testing.assert_allclose(point, expected, atol=1e-12)
            difference = np.column_stack([(kin.position_jacobian(q+step)[0]-
                kin.position_jacobian(q-step)[0])/2e-6 for step in np.eye(6)*1e-6])
            np.testing.assert_allclose(jac, difference, atol=1e-9)

    def test_known_position_witness_and_far_point_not_verified(self):
        kin = PositionKinematics()
        q = np.asarray(PIPER_HOME_JOINTS)
        target = kin.position_jacobian(q)[0]
        self.assertTrue(kin.solve_position(target, [q])['verified'])
        self.assertFalse(kin.solve_position([10., 10., 10.], [q])['verified'])

    def test_one_recorded_frame_preserves_object_bounds_and_upper_face(self):
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        frame[:3, 3] = [-.1, -.7, 0.]
        box = dict(center=[.5, .2, .3], dimensions=[.2, .1, .08], quaternion_wxyz=[1., 0., 0., 0.])
        samples, top, normal = parcel_samples(box, frame)
        self.assertEqual(samples.shape, (27, 3))
        np.testing.assert_allclose(samples.min(axis=0), [-.35, -.30, .26])
        np.testing.assert_allclose(samples.max(axis=0), [-.25, -.10, .34])
        np.testing.assert_allclose(top, [-.3, -.2, .34])
        np.testing.assert_allclose(normal, [0., 0., 1.])


if __name__ == '__main__':
    unittest.main()
