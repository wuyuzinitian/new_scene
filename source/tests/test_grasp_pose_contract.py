import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_perception import pose_nms
from isaaclab_pipeline.perception_fast_geometry import CachedProjector


class GraspPoseContract(unittest.TestCase):
    def test_parallel_gripper_half_turn_is_same_grasp(self):
        poses=np.repeat(np.eye(4)[None],3,axis=0)
        poses[1,:3,:3]=Rotation.from_euler('z',180,degrees=True).as_matrix()
        poses[2,0,3]=.05
        selected=pose_nms(poses,np.array([.9,.8,.7]))
        np.testing.assert_array_equal(selected,[0,2])

    def test_other_approach_or_jaw_axis_is_not_same_grasp(self):
        poses=np.repeat(np.eye(4)[None],3,axis=0)
        poses[1,:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        poses[2,:3,:3]=Rotation.from_euler('x',90,degrees=True).as_matrix()
        self.assertEqual(len(pose_nms(poses,np.array([.9,.8,.7]))),3)

    def test_metric_depth_and_pixel_indices(self):
        params=dict(fx=100.,fy=100.,cx=1.,cy=1.,depth_encoding='metric',depth_scale=1.)
        points,pixels,encoding=CachedProjector().project(np.ones((3,3),np.float32),params,params,(0,0,3,3))
        np.testing.assert_array_equal(points[4],[0,0,1000])
        np.testing.assert_array_equal(pixels[4],[1,1])
        self.assertEqual(encoding,'metric')


if __name__=='__main__':
    unittest.main()
