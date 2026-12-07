import unittest
import numpy as np
from scripts.audit_grasp_model_sampling import observed_enclosure


class ObservedEnclosureAudit(unittest.TestCase):
    def test_convex_extrema_match_every_observed_point_at_unmodified_poses(self):
        rng=np.random.default_rng(42)
        points=rng.normal(size=(200,3))*.02
        poses=np.repeat(np.eye(4)[None],3,axis=0)
        poses[1,0,3]=.1
        poses[2,:3,:3]=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        passed,extents=observed_enclosure(poses,points,.128)
        for index,pose in enumerate(poses):
            local=(points-pose[:3,3])@pose[:3,:3]
            np.testing.assert_allclose(extents[index],[local[:,0].min(),local[:,0].max()],atol=1e-14)
            self.assertEqual(passed[index],bool(local[:,0].min()>=-.064 and local[:,0].max()<=.064))

    def test_coplanar_visible_patch_is_not_invented_as_a_hidden_full_box(self):
        points=np.array([[0.,0.,.1],[.01,0.,.1],[-.01,0.,.1]])
        passed,extents=observed_enclosure(np.eye(4)[None],points,.128)
        self.assertTrue(passed[0])
        np.testing.assert_allclose(extents,[[-.01,.01]])


if __name__=='__main__':unittest.main()
