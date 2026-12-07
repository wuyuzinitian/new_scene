import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_source_planning import source_contact_blacklisted


class JawFailureBlacklistContract(unittest.TestCase):
    def test_same_or_exchanged_jaws_keep_source_thirty_mm_radius(self):
        failed=np.eye(4)
        for degrees in (0.,180.):
            pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('z',degrees,degrees=True).as_matrix()
            pose[0,3]=.029
            self.assertTrue(source_contact_blacklisted(pose,[failed]))
            pose[0,3]=.031
            self.assertFalse(source_contact_blacklisted(pose,[failed]))

    def test_perpendicular_jaws_at_same_contact_are_a_different_grasp(self):
        pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('z',90.,degrees=True).as_matrix()
        self.assertFalse(source_contact_blacklisted(pose,[np.eye(4)]))

    def test_approach_difference_is_not_hidden_by_identical_nominal_contact(self):
        pose=np.eye(4);pose[:3,:3]=Rotation.from_euler('y',45.,degrees=True).as_matrix()
        pose[:3,3]=[0.,0.,.195]-.195*pose[:3,2]
        self.assertFalse(source_contact_blacklisted(pose,[np.eye(4)]))

    def test_matching_does_not_change_original_predictions(self):
        pose=np.eye(4);old=pose.copy();before=pose.copy()
        self.assertTrue(source_contact_blacklisted(pose,[old]))
        np.testing.assert_array_equal(pose,before)
        np.testing.assert_array_equal(old,before)


if __name__=='__main__':unittest.main()
