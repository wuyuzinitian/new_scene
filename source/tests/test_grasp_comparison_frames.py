import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_comparison_frames import (to_robotiq_frame,restore_graspnet_scale,
    robotiq_open_pad_tip_depth)


class ComparisonFramesTests(unittest.TestCase):
    def setUp(self):
        self.poses=np.repeat(np.eye(4)[None],2,axis=0)
        self.poses[:,:3,:3]=Rotation.from_euler('xyz',[[.2,.4,.8],[1.,-.3,.2]]).as_matrix()
        self.poses[:,:3,3]=[[.1,.2,.3],[-.1,.5,.8]]

    def test_contact_baseline_preserved(self):
        out=to_robotiq_frame(self.poses,'contact-graspnet-pytorch')
        np.testing.assert_allclose(out[:,:3,3]+.195*out[:,:3,2],
            self.poses[:,:3,3]+.1034*self.poses[:,:3,2])
        np.testing.assert_array_equal(out[:,:3,:3],self.poses[:,:3,:3])

    def test_graspnet_axes_and_tip_preserved(self):
        depths=np.array([.01,.04]);out=to_robotiq_frame(self.poses,'graspnet-baseline',depths)
        np.testing.assert_allclose(out[:,:3,3]+.195*out[:,:3,2],
            self.poses[:,:3,3]+depths[:,None]*self.poses[:,:3,0])
        np.testing.assert_array_equal(out[:,:3,0],self.poses[:,:3,1])
        np.testing.assert_allclose(np.linalg.det(out[:,:3,:3]),1.)

    def test_raw_graspgen_unchanged(self):
        np.testing.assert_array_equal(to_robotiq_frame(self.poses,'graspgen'),self.poses)

    def test_invalid_rejected(self):
        bad=self.poses.copy();bad[0,0,0]=12
        with self.assertRaises(ValueError):to_robotiq_frame(bad,'contact-graspnet-pytorch')
        with self.assertRaises(ValueError):to_robotiq_frame(self.poses,'graspnet-baseline')

    def test_camera_transform_commutes_with_tool_conversion(self):
        transform=np.eye(4);transform[:3,:3]=Rotation.from_euler('xyz',[.1,.8,-.2]).as_matrix()
        transform[:3,3]=[.2,-.3,.6]
        for model in ('contact-graspnet-pytorch','graspnet-baseline'):
            depths=np.array([.01,.03])
            np.testing.assert_allclose(to_robotiq_frame(transform[None]@self.poses,model,depths),
                transform[None]@to_robotiq_frame(self.poses,model,depths),atol=1e-12)

    def test_empty_predictions_supported(self):
        self.assertEqual(to_robotiq_frame(np.empty((0,4,4)),
            'graspnet-baseline',np.empty(0)).shape,(0,4,4))

    def test_virtual_aperture_scale_keeps_pixels_and_rotation(self):
        scale=.1/.128;native=self.poses.copy();native[:,:3,3]*=scale
        output,widths,depths,contacts=restore_graspnet_scale(native,[.08,.1],[.01,.04],
            self.poses[:,:3,3]*scale,scale)
        np.testing.assert_allclose(output,self.poses)
        np.testing.assert_allclose(widths,[.1024,.128]);np.testing.assert_allclose(depths,[.0128,.0512])
        np.testing.assert_allclose(contacts,self.poses[:,:3,3])
        np.testing.assert_allclose(output[:,:2,3]/output[:,2:3,3],native[:,:2,3]/native[:,2:3,3])

    def test_actual_urdf_pad_front_is_not_legacy_tcp(self):
        from isaaclab_pipeline.grasp_asset import URDF
        depth=robotiq_open_pad_tip_depth(URDF)
        self.assertAlmostEqual(depth,.2119631043025199)
        self.assertGreater(depth,.195)
        raw=self.poses.copy()
        out=to_robotiq_frame(raw,'graspnet-baseline',np.array([.01,.04]),tcp_depth_m=depth)
        np.testing.assert_allclose(out[:,:3,3]+depth*out[:,:3,2],
            raw[:,:3,3]+np.array([.01,.04])[:,None]*raw[:,:3,0])
