import unittest
from unittest.mock import patch
import numpy as np
from scripts.audit_grasp_installation import (transform_to_shifted_base, installation_boxes,
                                             support_footprint_clear, sampled_vertical_lift_ik)


class MountFrameAuditContract(unittest.TestCase):
    def test_lift_screen_uses_world_up_and_unmodified_contact_pose(self):
        rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[:, :3, 3] = [[.2, .3, .4], [.4, .1, .5]]
        original = poses.copy()
        reference = np.zeros(6)
        with patch('scripts.audit_grasp_installation.inverse_suction_batch',
                   return_value=[True, True, True, True, False, True]) as ik:
            result = sampled_vertical_lift_ik(poses, rotation, reference, .12, 3)
        positions, quaternions, seed = ik.call_args.args
        np.testing.assert_array_equal(result, [True, False])
        for index in range(2):
            segment = positions[index*3:(index+1)*3]
            np.testing.assert_allclose(segment[0], poses[index, :3, 3])
            np.testing.assert_allclose((segment-segment[0]) @ rotation.T,
                                       [[0., 0., 0.], [0., 0., .06], [0., 0., .12]])
        np.testing.assert_array_equal(quaternions, np.tile([1., 0., 0., 0.], (6, 1)))
        np.testing.assert_array_equal(seed, reference)
        np.testing.assert_array_equal(poses, original)

    def test_base_height_changes_real_pedestal_but_not_world_fixture(self):
        frame = np.eye(4)
        frame[:3, 3] = [-.05, -.55, .30]
        boxes = [dict(name='robot_platform', center=[0., 0., .20], dimensions=[.5, .3, .04],
                      quaternion_wxyz=[1., 0., 0., 0.]),
                 dict(name='robot_platform_pedestal', center=[0., 0., -.06], dimensions=[.42, .24, .48],
                      quaternion_wxyz=[1., 0., 0., 0.]),
                 dict(name='feed_slope', center=[-.2, .3, 0.], dimensions=[.6, .72, .06],
                      quaternion_wxyz=[1., 0., 0., 0.])]
        world = dict(robot_frame_world_m=frame, static_boxes=boxes, boxes=[])
        delta = np.array([.05, -.15, -.30])
        moved = installation_boxes(world, delta, 0.)
        new_root = frame[:3, 3] + delta
        self.assertAlmostEqual(new_root[2] + moved[0]['center'][2] + .02, .22)
        self.assertAlmostEqual(moved[1]['dimensions'][2], .18)
        self.assertAlmostEqual(new_root[2] + moved[1]['center'][2] - .09, 0.)
        np.testing.assert_allclose(new_root + moved[2]['center'], frame[:3, 3] + boxes[2]['center'])

    def test_resized_support_keeps_fixtures_and_checks_actual_rotated_footprint(self):
        boxes = [dict(name=name, center=[0., 0., .2], dimensions=[.5, .3, .04],
                      quaternion_wxyz=[1., 0., 0., 0.])
                 for name in ('robot_platform', 'feed_slope')]
        world = dict(robot_frame_world_m=np.eye(4), static_boxes=boxes, boxes=[])
        output = installation_boxes(world, np.zeros(3), 0., .10)
        self.assertAlmostEqual(output[0]['dimensions'][0], .10)
        self.assertAlmostEqual(output[1]['dimensions'][0], .50)
        footprint = np.array([[-.04, -.08, 0.], [.04, .08, 0.]])
        self.assertTrue(support_footprint_clear(world, 0., .10, footprint))
        self.assertFalse(support_footprint_clear(world, np.pi / 2., .10, footprint))
        self.assertEqual(boxes[0]['dimensions'], [.5, .3, .04])
    def test_fixture_stays_world_fixed_and_support_moves_with_mount(self):
        frame = np.eye(4)
        boxes = [dict(name=name, center=[.2, .3, .1], dimensions=[.5, .3, .2],
                      quaternion_wxyz=[1., 0., 0., 0.])
                 for name in ('robot_platform', 'robot_platform_pedestal', 'feed_slope')]
        world = dict(robot_frame_world_m=frame, static_boxes=boxes, boxes=[])
        delta = np.array([.1, .05, -.1])
        moved = installation_boxes(world, delta, np.pi / 2.)
        new_rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        np.testing.assert_allclose(new_rotation @ moved[2]['center'] + delta, boxes[2]['center'])
        np.testing.assert_allclose(new_rotation @ moved[0]['center'] + delta,
                                   np.asarray(boxes[0]['center']) + delta)
        self.assertAlmostEqual(moved[1]['dimensions'][2], .1)

    def test_shift_and_yaw_preserve_world_grasp(self):
        frame = np.eye(4)
        frame[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        frame[:3, 3] = [-.1, -.5, .3]
        poses = np.eye(4)[None].copy()
        poses[0, :3, 3] = [.4, .3, .2]
        original = poses.copy()
        delta = np.array([.1, .05, -.2])
        shifted = transform_to_shifted_base(poses, frame, delta, np.pi / 2.)
        new = frame.copy()
        new[:3, 3] += delta
        new[:3, :3] = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ frame[:3, :3]
        np.testing.assert_allclose(new @ shifted[0], frame @ poses[0], atol=1.e-12)
        np.testing.assert_array_equal(poses, original)
