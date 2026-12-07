import importlib
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from isaaclab_pipeline import scene2_conveyor as layout


class BaseOffsetContract(unittest.TestCase):
    def test_default_and_invalid_offsets(self):
        np.testing.assert_allclose(layout.scene2_robot_base_position([0.,0.,0.]),[-.05,-.55,.30])
        np.testing.assert_allclose(layout.scene2_robot_base_position([0.,-.10,.05]),[-.05,-.65,.35])
        for value in ([0.,0.],[0.,0.,float('nan')],[0.,0.,-.5]):
            with self.assertRaises(ValueError):
                layout.scene2_robot_base_position(value)

    def test_world_workspaces_camera_and_original_package_poses_do_not_move(self):
        assets=[SimpleNamespace(dimensions_m=(.14+.002*i,.10+.001*i,.04+.002*i)) for i in range(8)]
        initial=layout.initial_slope_parcel_poses(assets,42)
        names=('SCENE2_PICKUP_MIN_B','SCENE2_PICKUP_MAX_B','SCENE2_PERCEPTION_MIN_B',
            'SCENE2_PERCEPTION_MAX_B','SCENE2_TRANSFER_MIN_B','SCENE2_TRANSFER_MAX_B',
            'SCENE2_CAMERA_EGRESS_TCP_B_M')
        world={name:layout.SCENE2_ROBOT_ROTATION_W@getattr(layout,name)+layout.SCENE2_ROBOT_BASE_W
            for name in names}
        camera=layout.SCENE2_RGBD_CAMERA_W.copy()
        marker=layout.scene2_transfer_zone_marker()
        try:
            with patch.dict(os.environ,{'GRASP_ROBOT_BASE_OFFSET_W':'[0.02,-0.1,0.05]'}):
                importlib.reload(layout)
                for name in names:
                    np.testing.assert_allclose(layout.SCENE2_ROBOT_ROTATION_W@getattr(layout,name)
                        +layout.SCENE2_ROBOT_BASE_W,world[name],atol=1e-12)
                for before,after in zip(initial,layout.initial_slope_parcel_poses(assets,42)):
                    np.testing.assert_array_equal(before[0],after[0])
                    np.testing.assert_array_equal(before[1],after[1])
                np.testing.assert_array_equal(layout.SCENE2_RGBD_CAMERA_W,camera)
                self.assertEqual(layout.scene2_transfer_zone_marker(),marker)
        finally:
            importlib.reload(layout)


if __name__=='__main__':
    unittest.main()
