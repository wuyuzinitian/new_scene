import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from isaaclab_pipeline import scene2_conveyor as layout
from isaaclab_pipeline.geometry import quat_wxyz_to_matrix


class SpreadLayoutTests(unittest.TestCase):
    def assets(self):
        return [SimpleNamespace(dimensions_m=(.14+.005*i,.065+.007*i,.04+.002*i)) for i in range(8)]

    def test_single_layer_has_four_cm_tangent_gap_and_preserves_dimensions(self):
        assets=self.assets();before=[a.dimensions_m for a in assets]
        poses=layout.spread_slope_parcel_poses(assets)
        centers=[];half=[]
        for asset,(position,quaternion) in zip(assets,poses):
            rotation=layout.SCENE2_SLOPE_ROTATION.T@quat_wxyz_to_matrix(quaternion)
            dimensions=np.abs(rotation)@asset.dimensions_m
            centers.append(layout.SCENE2_SLOPE_ROTATION.T@position)
            half.append(dimensions/2)
            point=np.asarray(position)-layout.SCENE2_SLOPE_NORMAL_W*(dimensions[2]/2+.006)
            self.assertAlmostEqual(point[2],layout.slope_surface_z(point[0]))
            self.assertLessEqual(abs(point[1])+dimensions[1]/2,layout.SCENE2_BELT_WIDTH_M/2-.02+1e-9)
            support_center=(layout.SCENE2_SLOPE_HIGH_X_M+layout.SCENE2_SLOPE_LOW_X_M)/2
            tangent_offset=(point[0]-support_center)/layout.SCENE2_SLOPE_ROTATION[0,0]
            self.assertLessEqual(abs(tangent_offset)+dimensions[0]/2,
                layout.SCENE2_SLOPE_LENGTH_M/2-.02+1e-9)
        centers=np.asarray(centers);half=np.asarray(half)
        for i in range(8):
            for j in range(i):
                separation=abs(centers[i,:2]-centers[j,:2])-half[i,:2]-half[j,:2]
                self.assertGreaterEqual(float(max(separation)),.04-1e-9)
        self.assertEqual(before,[a.dimensions_m for a in assets])

    def test_explicit_layout_switch_and_original_default(self):
        assets=self.assets()
        with patch.dict(os.environ,{'GRASP_PARCEL_LAYOUT':'stacked'}):
            original=layout.initial_slope_parcel_poses(assets,42)
        with patch.dict(os.environ,{'GRASP_PARCEL_LAYOUT':'spread'}):
            self.assertEqual(layout.initial_slope_parcel_poses(assets,42),
                layout.spread_slope_parcel_poses(assets))
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(layout.initial_slope_parcel_poses(assets,42),original)

    def test_oversize_or_invalid_input_rejected_not_rescaled(self):
        for assets,gap in ((self.assets(),0.),(self.assets()[:1],.04),
                ([SimpleNamespace(dimensions_m=(1.,1.,.1))]*8,.04)):
            with self.assertRaises(ValueError):layout.spread_slope_parcel_poses(assets,gap)

    def test_spaced_retains_stack_rotations_and_increases_column_distances(self):
        assets=self.assets()
        with patch.dict(os.environ,{'GRASP_PARCEL_LAYOUT':'stacked'}):
            original=layout.initial_slope_parcel_poses(assets,42)
        with patch.dict(os.environ,{'GRASP_PARCEL_LAYOUT':'spaced'}):
            spaced=layout.initial_slope_parcel_poses(assets,42)
        for before,after in zip(original,spaced):
            self.assertEqual(before[1],after[1])
        first=np.asarray([p[0][:2] for p in original])
        second=np.asarray([p[0][:2] for p in spaced])
        for i in range(8):
            for j in range(i):
                self.assertGreaterEqual(np.linalg.norm(second[i]-second[j])+1e-9,
                    np.linalg.norm(first[i]-first[j]))
