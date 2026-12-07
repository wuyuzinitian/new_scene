import unittest
import numpy as np
from isaaclab_pipeline.grasp_release import release_centers_world,forecast_jaw_release


class ReleaseZoneContract(unittest.TestCase):
    def box(self):
        return dict(name='released',center=[.4,-.1,.5],dimensions=[.1,.1,.1],quaternion_wxyz=[1.,0.,0.,0.])

    def test_opening_forecast_uses_encoder_velocity_without_waiting_or_moving_actor(self):
        box=self.box();predicted,report=forecast_jaw_release(box,.2,2.,.22)
        self.assertAlmostEqual(report['horizon_s'],.1)
        self.assertAlmostEqual(predicted['center'][2],.5-.5*9.81*.1**2)
        self.assertEqual(predicted['center'][:2],box['center'][:2])
        self.assertEqual(box['center'],[.4,-.1,.5])
        self.assertEqual(report['fixed_dwell_s'],0.)
        self.assertTrue(report['actual_world_recheck_required'])
        self.assertTrue(report['prediction_is_not_execution_authority'])

    def test_open_hand_has_no_invented_future_motion_and_landing_is_floor_limited(self):
        box=self.box()
        self.assertEqual(forecast_jaw_release(box,0.,2.,.22)[0],box)
        predicted,_=forecast_jaw_release(box,.7,2.,.22)
        self.assertAlmostEqual(predicted['center'][2],.27)
        self.assertEqual(predicted['quaternion_wxyz'],box['quaternion_wxyz'])
        self.assertEqual(predicted['dimensions'],box['dimensions'])

    def test_invalid_release_forecast_parameters_cannot_silently_default(self):
        for angle,velocity in ((float('nan'),2.),(.2,0.),(.2,-2.)):
            with self.assertRaises(ValueError):forecast_jaw_release(self.box(),angle,velocity,.22)

    def test_every_rotation_remains_clear_of_belt_edge_with_opening_margin(self):
        dimensions=np.asarray([.0837744,.0598693,.2116909])
        centers=release_centers_world(dimensions,dimensions/2,.22,.72)
        self.assertTrue(centers)
        radius=float(np.linalg.norm(dimensions)/2)
        for center in centers:
            self.assertGreaterEqual(center[0]-radius,.10)
            self.assertLessEqual(abs(center[1])+radius+.04,.36)
            self.assertGreaterEqual(center[0],.30)

    def test_impossible_belt_width_has_no_fabricated_release(self):
        self.assertEqual(release_centers_world([.5,.5,.5],[.25,.25,.25],.22,.72),[])

    def test_invalid_geometry_is_not_used_for_release(self):
        with self.assertRaises(ValueError):
            release_centers_world([.1,.1,np.nan],[.05,.05,.05],.22,.72)


if __name__=='__main__':
    unittest.main()
