import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_mechanics_replay import translate_context_pose


class RecordedFixtureTranslation(unittest.TestCase):
    def test_copies_preserve_gravity_attitude_and_relative_geometry(self):
        old=np.eye(4);old[:3,:3]=Rotation.from_euler('xyz',[.2,.3,.4]).as_matrix()
        old[:3,3]=[.1,.2,.3]
        new=old.copy();new[:3,3]+=[0.,10.,.5]
        obj=np.eye(4);obj[:3,3]=[.3,.5,.1]
        translated=translate_context_pose(obj,old,new)
        np.testing.assert_allclose(np.linalg.inv(new)@translated,np.linalg.inv(old)@obj,atol=1e-12)
        np.testing.assert_array_equal(translated[:3,:3],obj[:3,:3])

    def test_rotating_a_recorded_gravity_scene_is_rejected(self):
        changed=np.eye(4);changed[:3,:3]=Rotation.from_euler('x',.1).as_matrix()
        with self.assertRaisesRegex(ValueError,'world attitude'):
            translate_context_pose(np.eye(4),np.eye(4),changed)


if __name__=='__main__':unittest.main()
