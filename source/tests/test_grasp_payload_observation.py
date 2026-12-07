import unittest
import numpy as np
from isaaclab_pipeline.grasp_self_filter import observed_payload_geometry
from isaaclab_pipeline.lookahead import speculative_lift_capture_ready


class PayloadObservationTests(unittest.TestCase):
    def test_visible_points_are_bound_to_tool_without_object_truth(self):
        tool=np.eye(4);tool[:3,3]=[.1,.2,.3]
        points=np.asarray([[x,y,z] for x in (.08,.13) for y in (.18,.24) for z in (.4,.42)])
        observation=observed_payload_geometry(points,tool)
        local=points-tool[:3,3]
        self.assertTrue(np.all(abs(local-observation['center_ee'])<=np.asarray(observation['dimensions'])/2))
        self.assertEqual(observation['source'],'selected_instance_rgbd_points_and_measured_encoder_fk')
        self.assertEqual(np.asarray(observation['corners_ee']).shape,(8,3))
        self.assertFalse(speculative_lift_capture_ready(observation,[.1,.2,.31],1.))
        self.assertTrue(speculative_lift_capture_ready(observation,[.1,.2,.34],1.))

    def test_invalid_observation_is_rejected(self):
        for points in (np.zeros((3,3)),np.full((8,3),np.nan)):
            with self.assertRaises(ValueError):
                observed_payload_geometry(points,np.eye(4))
