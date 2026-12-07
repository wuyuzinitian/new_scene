import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_payload_latch import latch_local_frame


class PayloadLatchTests(unittest.TestCase):
    def setUp(self):
        self.contact=dict(passed=True,target_force_norm_n=[2.,3.],required_force_norm_n=.1)

    def test_measured_relative_frame_preserves_pose(self):
        flange=np.eye(4);flange[:3,:3]=Rotation.from_euler('xyz',[.2,-.4,.8]).as_matrix()
        flange[:3,3]=[.4,.2,.7]
        parcel=np.eye(4);parcel[:3,:3]=Rotation.from_euler('xyz',[-.1,.6,1.]).as_matrix()
        parcel[:3,3]=[.45,.3,.65]
        original=parcel.copy()
        local=latch_local_frame(flange,parcel,self.contact)
        np.testing.assert_allclose(flange@local,parcel,atol=1e-12)
        np.testing.assert_array_equal(parcel,original)

    def test_rejects_missing_unilateral_and_nonfinite_contact(self):
        for contact in (None,{},dict(self.contact,passed=False),
                dict(self.contact,target_force_norm_n=[0.,3.]),
                dict(self.contact,target_force_norm_n=[np.nan,3.]),
                dict(self.contact,required_force_norm_n=0.)):
            with self.subTest(contact=contact),self.assertRaises(ValueError):
                latch_local_frame(np.eye(4),np.eye(4),contact)

    def test_rejects_nonrigid_or_nonfinite_frames(self):
        for bad in (np.zeros((4,4)),np.eye(3),np.full((4,4),np.nan),np.diag([2.,1.,1.,1.])):
            with self.subTest(frame=bad),self.assertRaises(ValueError):
                latch_local_frame(bad,np.eye(4),self.contact)
