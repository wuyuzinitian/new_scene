from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.grasp_input import official_full_instance,load_recorded_inputs,official_filter_cloud,stable_sample_cloud


def test_stable_sampling_keeps_shared_point_order_when_mask_membership_changes():
    points = np.random.default_rng(0).random((256, 3), dtype=np.float32)
    chosen = stable_sample_cloud(points, 64, 42)
    mask = np.any(np.all(points[:, None] == chosen[None], axis=-1), axis=1)
    subset = points[np.r_[np.flatnonzero(mask), np.flatnonzero(~mask)[::3]]][::-1]
    np.testing.assert_array_equal(chosen, stable_sample_cloud(subset, 64, 42))
    assert stable_sample_cloud(points[:4], 10, 42).shape == (10, 3)
    assert not np.array_equal(chosen, stable_sample_cloud(points, 64, 7))


class OfficialObjectInput(unittest.TestCase):
    def test_dense_camera_filter_removes_small_remote_island_before_sampling(self):
        rng=np.random.default_rng(42)
        target=rng.uniform([-.03,-.03,.5],[.03,.03,.51],size=(1000,3)).astype(np.float32)
        island=rng.uniform([.2,.2,.7],[.201,.201,.701],size=(10,3)).astype(np.float32)
        cloud=np.concatenate((target,island));original=cloud.copy()
        points,stats=official_filter_cloud(cloud)
        self.assertGreater(len(points),900)
        self.assertLessEqual(len(points),len(target))
        self.assertTrue(np.all(points[:,2]<.6))
        self.assertEqual(stats['filter_frame'],'camera')
        self.assertEqual(stats['filter_passes'],2)
        np.testing.assert_array_equal(cloud,original)

    def test_dense_filter_rejects_insufficient_or_nonfinite_observations(self):
        for cloud in (np.zeros((20,3)),np.full((30,3),np.nan),np.zeros((30,2))):
            with self.assertRaises(ValueError):official_filter_cloud(cloud)

    def test_original_filters_and_sampler_keep_full_cloud_and_raw_outputs(self):
        poses=torch.eye(4).repeat(3,1,1);scores=torch.arange(3,dtype=torch.float32)
        sampler=SimpleNamespace(model=torch.nn.Linear(3,1),sample=Mock(return_value=(poses,scores,None)))
        filtering=Mock(side_effect=lambda value:(value[:-1],value[-1:]))
        cloud=np.arange(90,dtype=np.float32).reshape(30,3)*.001
        result,recorded,stats=official_full_instance(sampler,cloud,3,42,filter_points=filtering)
        self.assertIs(result[0],poses);self.assertIs(result[1],scores)
        self.assertEqual(filtering.call_count,2)
        np.testing.assert_array_equal(recorded,cloud[:-2])
        self.assertEqual(stats['filtered_points'],28)
        args,kwargs=sampler.sample.call_args
        np.testing.assert_array_equal(args[0].numpy(),cloud[:-2])
        self.assertEqual(kwargs,dict(threshold=-1.,num_grasps=3,remove_outliers=False))

    def test_empty_filtered_support_never_enters_the_model(self):
        sampler=SimpleNamespace(model=torch.nn.Linear(3,1),sample=Mock())
        with self.assertRaisesRegex(ValueError,'more than20'):
            official_full_instance(sampler,np.zeros((25,3)),3,42,
                filter_points=lambda value:(value[:10],value[10:]))
        sampler.sample.assert_not_called()

    def test_variable_input_recording_and_legacy_recording_remain_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=np.zeros((21,3));b=np.ones((27,3))
            np.savez(root/'graspgen_input_points_camera_m.npz',instance_1=b,instance_0=a)
            rows=load_recorded_inputs(root)
            np.testing.assert_array_equal(rows[0],a);np.testing.assert_array_equal(rows[1],b)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=np.zeros((2048,3))
            np.save(root/'graspgen_input_points_camera_m.npy',a)
            rows=load_recorded_inputs(root)
            self.assertEqual(len(rows),1);np.testing.assert_array_equal(rows[0],a)


if __name__=='__main__':unittest.main()
