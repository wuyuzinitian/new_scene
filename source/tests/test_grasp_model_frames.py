import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.geometry import invert_transform
from isaaclab_pipeline.grasp_model_frames import model_frame_to_robot,transform_points


class ModelFrameContract(unittest.TestCase):
    def test_each_frame_preserves_world_points_and_original_pose_by_rigid_roundtrip(self):
        extrinsic=np.eye(4);extrinsic[:3,:3]=Rotation.from_euler('xyz',[.4,1.1,.2]).as_matrix()
        extrinsic[:3,3]=[.1,-.2,.7]
        world=np.eye(4);world[:3,:3]=Rotation.from_euler('z',1.57).as_matrix()
        world[:3,3]=[-.2,-.4,.44]
        points=np.array([[.1,.2,.3],[.2,.1,.8]])
        pose=np.eye(4);pose[:3,3]=points[0]
        for frame in ('camera','robot','world'):
            robot_from_model=model_frame_to_robot(frame,extrinsic,world)
            model_from_camera=invert_transform(robot_from_model)@extrinsic
            local=transform_points(points,model_from_camera)
            np.testing.assert_allclose(transform_points(local,robot_from_model),
                transform_points(points,extrinsic),atol=1e-12)
            np.testing.assert_allclose(robot_from_model@model_from_camera@pose,extrinsic@pose,atol=1e-12)
        np.testing.assert_array_equal(model_frame_to_robot('robot',extrinsic,world),np.eye(4))

    def test_bad_frames_or_nonrigid_calibration_are_not_silently_repaired(self):
        with self.assertRaises(ValueError):model_frame_to_robot('unknown',np.eye(4),np.eye(4))
        for bad in (np.eye(3),np.full((4,4),np.nan),np.diag([2.,1.,1.,1.])):
            with self.assertRaises(ValueError):model_frame_to_robot('camera',bad,np.eye(4))
        with self.assertRaises(ValueError):transform_points([[np.nan,0.,1.]],np.eye(4))


if __name__=='__main__':unittest.main()
