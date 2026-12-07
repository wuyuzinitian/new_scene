import unittest
import numpy as np

from isaaclab_pipeline.grasp_candidates import observed_seating_clearance


class SeatingClearanceContract(unittest.TestCase):
    def test_centred_hanging_grip_needs_no_extra_height(self):
        points=np.tile([0.,0.,.17],(30,1));saved=points.copy()
        result=observed_seating_clearance(points,[0.,0.,1.],.20,.12)
        self.assertAlmostEqual(result['planned_lift_rise_m'],.12)
        np.testing.assert_array_equal(points,saved)

    def test_corner_margin_is_the_vertical_drop_of_the_visible_centre(self):
        result=observed_seating_clearance(np.tile([.14,0.,.18],(30,1)),[0.,0.,1.],.20,.12)
        self.assertAlmostEqual(result['estimated_pivot_drop_m'],np.hypot(.14,.02)-.02)
        self.assertAlmostEqual(result['planned_lift_rise_m'],.12+np.hypot(.14,.02)-.02)
        self.assertIn('not a measured COM',result['scope'])

    def test_geometry_and_gravity_are_required(self):
        for points,up,height in (([],[0.,0.,1.],.12),([[np.nan,0.,.2]],[0.,0.,1.],.12),
                ([[0.,0.,.2]],[0.,0.,0.],.12),([[0.,0.,.2]],[0.,0.,1.],0.)):
            with self.assertRaises(ValueError):observed_seating_clearance(points,up,.20,height)
