from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.grasp_initialization import initialize_parcels_after_robot_reset,robot_mount_report


class SceneInitialization(unittest.TestCase):
    def test_mount_audit_detects_default_root_instead_of_requested_offset(self):
        self.assertTrue(robot_mount_report([-.10,-.445,.45],[-.10,-.445,.45])['passed'])
        report=robot_mount_report([-.10,-.445,.45],[-.05,-.55,.30])
        self.assertFalse(report['passed'])
        self.assertGreater(report['error_m'],.15)

    def parcel_mock(self):
        return Mock(data=SimpleNamespace(object_link_pos_w=torch.zeros((1,2,3))))

    def test_initialization_preserves_configured_poses_and_zeros_warmup_velocity(self):
        parcels=self.parcel_mock()
        poses=[([1.,2.,3.],[1.,0.,0.,0.]),([-1.,.2,.3],[0.,0.,0.,1.])]
        report=initialize_parcels_after_robot_reset(parcels,poses,2)
        actual=parcels.write_object_pose_to_sim.call_args.args[0].numpy()
        np.testing.assert_allclose(actual,[[[1.,2.,3.,1.,0.,0.,0.],[-1.,.2,.3,0.,0.,0.,1.]]])
        np.testing.assert_array_equal(parcels.write_object_velocity_to_sim.call_args.args[0],np.zeros((1,2,6)))
        parcels.write_object_pose_to_sim.assert_called_once()
        parcels.write_object_velocity_to_sim.assert_called_once()
        self.assertFalse(report['runtime_pose_override'])

    def test_runtime_initialization_is_rejected_without_actor_writes(self):
        parcels=self.parcel_mock()
        with self.assertRaises(RuntimeError):
            initialize_parcels_after_robot_reset(parcels,[([0.,0.,0.],[1.,0.,0.,0.])],3)
        parcels.write_object_pose_to_sim.assert_not_called()
        parcels.write_object_velocity_to_sim.assert_not_called()

    def test_invalid_source_pose_does_not_partially_initialize(self):
        parcels=self.parcel_mock()
        for poses in ([([0.,0.,0.],[0.,0.,0.,0.])], [([float('nan'),0.,0.],[1.,0.,0.,0.])]):
            with self.assertRaises(ValueError):initialize_parcels_after_robot_reset(parcels,poses,0)
        parcels.write_object_pose_to_sim.assert_not_called()
