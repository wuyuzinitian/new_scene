import unittest
from scripts.audit_grasp_source_distances import classify_pair


class IndependentCollisionClassification(unittest.TestCase):
    def test_separation_within_clearance_is_not_a_false_rejection(self):
        self.assertEqual(classify_pair(False,.001,.003),'source_clear_but_inside_margin')
        self.assertEqual(classify_pair(False,.004,.003),'source_clear_at_native_margin')

    def test_intersection_is_not_misreported_as_clearance(self):
        self.assertEqual(classify_pair(True,0.,.003),'source_convex_overlap')

    def test_invalid_distances_fail_closed(self):
        for distance in (-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):classify_pair(False,distance,.003)


if __name__=='__main__':unittest.main()
