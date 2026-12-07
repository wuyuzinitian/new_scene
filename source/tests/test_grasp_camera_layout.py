import unittest
import numpy as np
from scripts.audit_grasp_camera_layout import segment_box_occlusion,view_rotation


class CameraLayoutTests(unittest.TestCase):
    def test_intersection_must_lie_on_observation_segment(self):
        box=dict(center=[0.,0.,0.],dimensions=[1.,1.,1.],quaternion_wxyz=[1.,0.,0.,0.])
        points=np.array([[2.,0.,0.],[-1.,0.,0.],[-3.,0.,0.],[2.,4.,0.]])
        np.testing.assert_array_equal(segment_box_occlusion([-2.,0.,0.],points,box),[True,False,False,False])

    def test_parallel_outside_slab_is_not_occluded(self):
        box=dict(center=[0.,0.,0.],dimensions=[1.,1.,1.],quaternion_wxyz=[1.,0.,0.,0.])
        self.assertFalse(segment_box_occlusion([-2.,1.,0.],[[2.,1.,0.]],box)[0])

    def test_camera_inside_robot_is_occluded(self):
        box=dict(center=[0.,0.,0.],dimensions=[1.,1.,1.],quaternion_wxyz=[1.,0.,0.,0.])
        self.assertTrue(segment_box_occlusion([0.,0.,0.],[[2.,0.,0.]],box)[0])

    def test_ros_view_axes_are_proper(self):
        rotation=view_rotation([.25,-.75,1.1],[-.28,0.,.35])
        np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation),1.)


if __name__=='__main__':unittest.main()
