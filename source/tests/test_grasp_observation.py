import unittest
import numpy as np
from isaaclab_pipeline.grasp_observation import (
    frame_depth_consistency,instance_geometry_support,rank_distinct_instances)


class InstanceRankingContract(unittest.TestCase):
    def setUp(self):
        self.masks=np.zeros((3,12,12),dtype=bool)
        self.masks[0,:5,:5]=True
        self.masks[1,:5,:5]=True
        self.masks[2,7:,7:]=True

    def test_confidence_selects_duplicate_despite_height_jitter(self):
        self.assertEqual(rank_distinct_instances(self.masks,[.9,.4,.8],[.30,.301,.20]),[0,2])

    def test_separate_higher_parcel_stays_first_even_with_lower_confidence(self):
        self.assertEqual(rank_distinct_instances(self.masks,[.9,.4,.6],[.30,.301,.40]),[2,0])

    def test_confidence_ties_are_deterministic(self):
        self.assertEqual(rank_distinct_instances(self.masks,[.9,.9,.8],[.30,.301,.20]),[0,2])

    def test_invalid_confidence_is_not_silently_ranked(self):
        with self.assertRaises(ValueError):
            rank_distinct_instances(self.masks,[.9,np.nan,.8],[.3,.3,.2])
        with self.assertRaises(ValueError):
            rank_distinct_instances(self.masks,[.9,.8],[.3,.3,.2])


class ObservationFreshnessContract(unittest.TestCase):
    def test_robot_mask_fragment_is_not_promoted_to_parcel(self):
        mask=np.ones((64,64),dtype=bool)
        pixels=np.column_stack([np.arange(100)%64,np.arange(100)//64])
        report=instance_geometry_support(mask,pixels)
        self.assertFalse(report['passed'])
        self.assertEqual(report['foreground_points'],100)

    def test_small_but_fully_supported_parcel_is_preserved(self):
        mask=np.zeros((64,64),dtype=bool);mask[:10,:10]=True
        y,x=np.mgrid[:10,:10]
        report=instance_geometry_support(mask,np.column_stack([x.ravel(),y.ravel()]))
        self.assertTrue(report['passed'])
        self.assertEqual(report['foreground_fraction'],1.)

    def setUp(self):
        self.depth=np.ones((32,32),dtype=np.float32)
        y,x=np.mgrid[:32,:32];self.pixels=np.column_stack([x.ravel(),y.ravel()])

    def test_stationary_scene(self):
        self.assertTrue(frame_depth_consistency(self.depth,self.depth.copy(),self.pixels)['passed'])

    def test_moved_surface(self):
        self.assertFalse(frame_depth_consistency(self.depth,self.depth+.02,self.pixels)['passed'])

    def test_new_occlusion_or_missing_depth(self):
        current=self.depth.copy();current[:8]=0
        self.assertFalse(frame_depth_consistency(self.depth,current,self.pixels)['passed'])

    def test_empty_samples_are_not_a_fresh_frame(self):
        self.assertFalse(frame_depth_consistency(self.depth,self.depth,np.empty((0,2),int))['passed'])

    def test_outside_pixels_rejected(self):
        with self.assertRaises(ValueError):
            frame_depth_consistency(self.depth,self.depth,np.asarray([[32,0]]))


if __name__=='__main__':
    unittest.main()
