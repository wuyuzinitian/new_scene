import unittest
from unittest.mock import patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_point_filter import point_cloud_outlier_removal


def reference(points,threshold=.014,k=20):
    points=torch.as_tensor(points).float()
    distance=torch.cdist(points,points,p=1)
    distance.fill_diagonal_(float('inf'))
    mask=torch.topk(distance,k,dim=1,largest=False).values.mean(1)<threshold
    return points[mask],points[~mask]


class ExactPointFilter(unittest.TestCase):
    def test_parallel_query_preserves_point_order_and_filter_result(self):
        points=np.random.default_rng(42).normal(0,.05,(10000,3)).astype(np.float32)
        outputs=[]
        for workers in ('1','4'):
            with patch.dict('os.environ',{'GRASP_POINT_FILTER_WORKERS':workers}):
                outputs.append(point_cloud_outlier_removal(points))
        for a,b in zip(*outputs):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_matches_original_dense_l1_on_varied_clouds(self):
        rng=np.random.default_rng(42)
        for size in (32,96,257):
            for scale in (.002,.008,.02):
                with self.subTest(size=size,scale=scale):
                    points=rng.normal(0,scale,(size,3)).astype(np.float32)
                    for actual,expected in zip(point_cloud_outlier_removal(points),reference(points)):
                        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_self_ties_and_duplicate_points_match_original(self):
        points=np.repeat(np.asarray([[0.,0.,0.],[.01,0.,0.],[.07,.04,0.]],dtype=np.float32),32,axis=0)
        for actual,expected in zip(point_cloud_outlier_removal(points),reference(points)):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_near_threshold_rows_use_exact_original_dense_computation(self):
        points=torch.arange(21,dtype=torch.float32)[:,None]*torch.tensor([[.001,0.,0.]])
        distance=torch.cdist(points,points,p=1);distance.fill_diagonal_(float('inf'))
        threshold=float(torch.topk(distance,20,dim=1,largest=False).values.mean(1)[10])
        report={}
        for actual,expected in zip(point_cloud_outlier_removal(points,threshold,diagnostics=report),reference(points,threshold)):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        self.assertGreater(report['exact_dense_boundary_rows'],0)

    def test_rejects_invalid_clouds_and_too_few_neighbors(self):
        for points in (np.zeros((20,3)),np.zeros((40,2)),np.full((40,3),np.nan)):
            with self.subTest(shape=points.shape),self.assertRaises(ValueError):
                point_cloud_outlier_removal(points)


if __name__=='__main__':unittest.main()
