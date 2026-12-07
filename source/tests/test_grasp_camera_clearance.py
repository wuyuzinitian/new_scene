import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_camera_clearance import ObservedRegionCameraGuard


class ObservedCameraClearanceContract(unittest.TestCase):
    def points(self):
        return np.asarray([[x,y,1.] for x in (-.1,.1) for y in (-.1,.1)])

    def guard(self):
        return ObservedRegionCameraGuard(self.points(),np.eye(4),[[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]],(100,100))

    def box(self,center):
        return dict(name='known_urdf_hand',center=center,dimensions=[.06]*3,quaternion_wxyz=[1.,0.,0.,0.])

    def test_projected_robot_in_front_blocks_but_behind_does_not(self):
        guard=self.guard()
        report=guard.evaluate([self.box([0.,0.,.5])])
        self.assertFalse(report['passed'])
        self.assertEqual(report['occluding_links'],['known_urdf_hand'])
        self.assertTrue(guard.evaluate([self.box([0.,0.,2.])])['passed'])
        self.assertTrue(guard.evaluate([self.box([.5,0.,.5])])['passed'])

    def test_whole_body_crossing_camera_plane_fails_closed(self):
        self.assertFalse(self.guard().evaluate([self.box([0.,0.,0.])])['passed'])
        self.assertTrue(self.guard().evaluate([self.box([0.,0.,-.5])])['passed'])

    def test_camera_extrinsic_rotation_preserves_coverage(self):
        transform=np.eye(4);transform[:3,:3]=Rotation.from_euler('xyz',[.2,.3,-.5]).as_matrix()
        transform[:3,3]=[.5,.1,-.3]
        guard=ObservedRegionCameraGuard(self.points()@transform[:3,:3].T+transform[:3,3],transform,
            [[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]],(100,100))
        box=self.box(transform[:3,:3]@[0.,0.,.5]+transform[:3,3])
        box['quaternion_wxyz']=Rotation.from_matrix(transform[:3,:3]).as_quat()[[3,0,1,2]]
        self.assertAlmostEqual(guard.evaluate([box])['projected_robot_coverage_fraction'],
            self.guard().evaluate([self.box([0.,0.,.5])])['projected_robot_coverage_fraction'])

    def test_swept_observed_region_covers_possible_moved_parcel(self):
        points=self.points();swept=np.vstack([points,points+[.3,0.,0.]])
        guard=ObservedRegionCameraGuard(swept,np.eye(4),[[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]],(100,100))
        box=self.box([.15,0.,.5])
        self.assertTrue(self.guard().evaluate([box])['passed'])
        self.assertFalse(guard.evaluate([box])['passed'])

    def test_invalid_calibration_does_not_claim_camera_clear(self):
        transform=np.eye(4);transform[0,0]=2.
        with self.assertRaises(ValueError):
            ObservedRegionCameraGuard(self.points(),transform,np.eye(3),(100,100))
        with self.assertRaises(ValueError):
            ObservedRegionCameraGuard(self.points()-[0.,0.,2.],np.eye(4),np.eye(3),(100,100))
