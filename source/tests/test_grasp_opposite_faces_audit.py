import unittest
from scripts.compare_grasp_opposite_faces import box_closing_line


class OppositeFacesAuditTests(unittest.TestCase):
    def test_centered_opposite_faces_fit(self):
        row=box_closing_line([0,0,0],[1,0,0],[.1,.2,.2])
        self.assertTrue(row['usable_opposite_face_proxy'])
        self.assertAlmostEqual(row['required_symmetric_aperture_m'],.1)

    def test_adjacent_faces_not_opposed(self):
        row=box_closing_line([0,.08,0],[2**-.5,2**-.5,0],[.2,.2,.2])
        self.assertTrue(row['intersects']);self.assertFalse(row['opposite_faces'])

    def test_excess_width_and_miss_explicit(self):
        self.assertFalse(box_closing_line([0,0,0],[1,0,0],[.15,.2,.2])['usable_opposite_face_proxy'])
        self.assertFalse(box_closing_line([0,.3,0],[1,0,0],[.1,.2,.2])['intersects'])
