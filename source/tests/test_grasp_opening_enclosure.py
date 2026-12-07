import unittest
import numpy as np
from isaaclab_pipeline.grasp_candidates import observed_opening_enclosure


class ObservedOpeningEnclosure(unittest.TestCase):
    def test_visible_body_outside_jaws_fails_full_body_enclosure_only(self):
        points=np.array([[-.024,0.,.19],[.173,0.,.20],[.01,0.,.18]])
        report=observed_opening_enclosure(points,.128)
        self.assertFalse(report['passed'])
        self.assertFalse(report['unseen_extent_bounded'])
        np.testing.assert_array_equal(report['visible_closing_axis_extent_m'],[-.024,.173])

    def test_recorded_successful_grasps_remain_eligible(self):
        for extent in ((-.0588256,.0542735),(-.0413341,.0512247)):
            points=np.array([[extent[0],0.,.19],[extent[1],0.,.19]])
            self.assertTrue(observed_opening_enclosure(points,.128)['passed'])

    def test_narrow_but_off_center_body_is_not_assumed_to_slide_into_jaws(self):
        points=np.array([[.05,0.,.19],[.09,0.,.19]])
        self.assertLess(np.ptp(points[:,0]),.128)
        self.assertFalse(observed_opening_enclosure(points,.128)['passed'])

    def test_invisible_surface_is_not_invented_or_required(self):
        self.assertTrue(observed_opening_enclosure([[.01,0.,.19]],.128)['passed'])

    def test_invalid_observation_is_not_treated_as_an_empty_grasp(self):
        for points,width in (([],.128),([[np.nan,0.,0.]],.128),([[0.,0.,0.]],0.)):
            with self.assertRaises(ValueError):observed_opening_enclosure(points,width)

    def test_full_body_enclosure_is_not_a_production_gate_for_finite_fingers(self):
        from types import SimpleNamespace
        from isaaclab_pipeline.grasp_source_planning import JawPiperSelection,LearnedCandidate
        points=np.array([[-.03,0.,.19],[.03,0.,.19],[.20,.20,.19]])
        self.assertFalse(observed_opening_enclosure(points,.128)['passed'])
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.task=SimpleNamespace(jaw_gaps=[.128,0.],pad_z_centers=[.18,.2],
            pad_half_extents=[.004,.015,.035])
        runner.target_contexts={'parcel':dict(points=points)}
        runner.tool_records=[]
        candidate=LearnedCandidate(7,.9,np.eye(4),'parcel',{},dict(supported=None),{})
        self.assertTrue(runner.tool_candidate_quality(candidate))
        self.assertEqual(candidate.score,.9)
        np.testing.assert_array_equal(candidate.pose,np.eye(4))
        self.assertNotIn('opening_enclosure',candidate.support)
        self.assertEqual(runner.tool_quality_counts['unsupported_rejected'],0)


if __name__=='__main__':unittest.main()
