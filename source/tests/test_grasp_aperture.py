import itertools
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.audit_grasp_aperture import full_body_width_bounds


class FullBodyApertureAudit(unittest.TestCase):
    def box(self):
        return np.asarray(list(itertools.product((-.05,.05),(-.10,.10),(-.15,.15))))

    def test_box_certificate_bounds_the_known_minimum_enclosing_width(self):
        report=full_body_width_bounds(self.box())
        self.assertLessEqual(report['full_body_width_lower_bound_m'],.1)
        self.assertAlmostEqual(report['full_body_width_lower_bound_m'],.1,places=7)
        self.assertAlmostEqual(report['tested_direction_width_upper_bound_m'],.1,places=7)
        self.assertGreaterEqual(report['certificate_minimum_face_slack_m'],0.)

    def test_certificate_is_invariant_to_rotation_translation_and_input_order(self):
        original=self.box();points=original@Rotation.from_euler('xyz',[.2,.6,.7]).as_matrix().T+[3.,-2.,1.]
        report=full_body_width_bounds(points[::-1])
        self.assertAlmostEqual(report['full_body_width_lower_bound_m'],.1,places=7)
        self.assertAlmostEqual(report['tested_direction_width_upper_bound_m'],.1,places=7)
        np.testing.assert_array_equal(original,self.box())

    def test_planar_or_nonfinite_geometry_has_no_fabricated_certificate(self):
        for points in (np.zeros((8,3)),np.full((8,3),np.nan),np.zeros((3,3))):
            with self.assertRaises(ValueError):full_body_width_bounds(points)


if __name__=='__main__':
    unittest.main()
