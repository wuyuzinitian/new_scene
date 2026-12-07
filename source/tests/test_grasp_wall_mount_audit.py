import unittest
import numpy as np

from scripts.audit_grasp_wall_mount import mount_frame,rebase_box,wall_support_world
from isaaclab_pipeline.piper_asset import PIPER_TABLETOP_MOUNT_HEIGHT_M
from isaaclab_pipeline.geometry import invert_transform


class WallMountAuditTests(unittest.TestCase):
    def frame(self):
        frame=np.eye(4);frame[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        frame[:3,3]=[-.1,-.445,.45]
        return frame

    def test_anchor_and_world_grasp_preserved_both_sides(self):
        old=self.frame();pose=np.eye(4);pose[:3,3]=[.4,.2,-.1]
        for pitch in (0.,np.pi/2,-np.pi/2):
            new,anchor=mount_frame(old,pitch)
            np.testing.assert_allclose(new[:3,3]+new[:3,:3]@[0,0,PIPER_TABLETOP_MOUNT_HEIGHT_M],anchor)
            np.testing.assert_allclose(new@(invert_transform(new)@old@pose),old@pose,atol=1e-12)

    def test_fixture_front_face_matches_anchor_and_boxes_rebase_roundtrip(self):
        old=self.frame();new,anchor=mount_frame(old,np.pi/2)
        plate,post=wall_support_world(new,anchor,.16)
        self.assertAlmostEqual(plate['center'][1]+.02,anchor[1])
        self.assertAlmostEqual(post['center'][2]+post['dimensions'][2]/2,plate['center'][2]-.15)
        rebased=rebase_box(plate,invert_transform(new))
        np.testing.assert_allclose(rebase_box(rebased,new)['center'],plate['center'],atol=1e-12)
