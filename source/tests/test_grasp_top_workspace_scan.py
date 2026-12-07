import unittest
from unittest.mock import patch
import numpy as np

from scripts.audit_grasp_workspace import PositionKinematics, top_face_goals
from scripts.scan_grasp_top_workspace import screen


class TopWorkspaceScanContract(unittest.TestCase):
    def world(self):
        return dict(robot_frame_world_m=np.eye(4).tolist(), boxes=[dict(name='parcel_00',
            center=[.2, .1, .3], dimensions=[.2, .1, .08], quaternion_wxyz=[1., 0., 0., 0.])])

    def test_contact_tcp_and_normal_match_fixed_world_top_face(self):
        tool = PositionKinematics().base_to_tcp
        robot = np.eye(4)
        robot[:3, 3] = [-.3, -.45, .4]
        from scipy.spatial.transform import Rotation
        face, positions, quats = top_face_goals(self.world()['boxes'][0], np.eye(4), robot, 12, tool)
        rotations = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).as_matrix()
        actual_tcp = positions.reshape(-1, 3) + rotations @ tool[:3, 3] + robot[:3, 3]
        np.testing.assert_allclose(actual_tcp, np.repeat(face, 12, axis=0), atol=1e-12)
        np.testing.assert_allclose(rotations[:, :, 2], np.tile([0., 0., -1.], (108, 1)), atol=1e-12)
        np.testing.assert_allclose(face.max(0)-face.min(0), [.12, .06, 0.], atol=1e-12)

    def test_same_yaw_is_required_through_all_lift_samples(self):
        reachable = np.zeros((9, 4, 3), dtype=bool)
        reachable[0, 0] = [True, False, True]
        reachable[0, 1] = [False, True, False]
        reachable[1, 2] = True
        with patch('scripts.scan_grasp_top_workspace.inverse_suction_batch',
                   return_value=reachable.ravel().tolist()) as ik:
            rows = screen(self.world(), np.eye(4), PositionKinematics().base_to_tcp, 4, .12, 3)
        self.assertEqual(rows[0]['top_points_reachable'], 2)
        self.assertEqual(rows[0]['top_and_lift_points_reachable'], 1)
        positions, quats, _ = ik.call_args.args
        heights = positions.reshape(36, 3, 3)
        np.testing.assert_allclose(heights[:, 2]-heights[:, 0], np.tile([0., 0., .12], (36, 1)))
        np.testing.assert_allclose(quats[::3], quats[1::3])
        np.testing.assert_allclose(quats[::3], quats[2::3])


if __name__ == '__main__':
    unittest.main()
