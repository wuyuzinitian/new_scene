"""Held-grip squeeze must stay armed through lift until intentional release."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class HeldGripContract(unittest.TestCase):
    def task(self, attached=0, target=.05):
        robot=SimpleNamespace(
            data=SimpleNamespace(joint_pos_target=torch.tensor([[target]])),
            set_joint_position_target=Mock(),
        )
        task=GraspSortingTask.__new__(GraspSortingTask)
        task.robot=robot
        task.drive_ids=[0]
        task.attached=attached
        task.held_grip_active=False
        task.payload_adsorbed=False
        task.hand_force_n=10.
        task.args=SimpleNamespace(encoder_close_force_n=125.,gripper_controller='hybrid')
        task._piper_runtime=SimpleNamespace(releasing=False)
        return task

    def test_begin_held_grip_arms_force_close_to_full_close_target(self):
        task=self.task()
        GraspSortingTask.begin_held_grip(task)
        self.assertTrue(task.held_grip_active)
        self.assertEqual(task.hand_force_n,125.)
        self.assertEqual(task.robot._grasp_motor_mode_override,'force')
        task.robot.set_joint_position_target.assert_called_once()
        target=task.robot.set_joint_position_target.call_args.args[0]
        self.assertAlmostEqual(float(target[0,0]),.7)

    def test_maintain_rearms_target_if_dropped_below_closing_threshold(self):
        task=self.task(target=.08)
        GraspSortingTask.begin_held_grip(task)
        task.robot.set_joint_position_target.reset_mock()
        task.robot.data.joint_pos_target[0,0]=.08
        GraspSortingTask.maintain_held_grip(task)
        task.robot.set_joint_position_target.assert_called_once()
        self.assertAlmostEqual(float(task.robot.set_joint_position_target.call_args.args[0][0,0]),.7)

    def test_maintain_skips_while_releasing_or_unattached(self):
        task=self.task(target=.08)
        GraspSortingTask.begin_held_grip(task)
        task.robot.set_joint_position_target.reset_mock()
        task._piper_runtime.releasing=True
        GraspSortingTask.maintain_held_grip(task)
        task.robot.set_joint_position_target.assert_not_called()
        task._piper_runtime.releasing=False
        task.attached=None
        GraspSortingTask.maintain_held_grip(task)
        task.robot.set_joint_position_target.assert_not_called()

    def test_end_held_grip_clears_force_override(self):
        task=self.task()
        GraspSortingTask.begin_held_grip(task)
        GraspSortingTask.end_held_grip(task)
        self.assertFalse(task.held_grip_active)
        self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_transport_ready_requires_bilateral_selected_parcel_contact(self):
        task=self.task()
        missing=GraspSortingTask.held_grip_transport_ready(task,dict(
            passed=False,target_force_norm_n=[20.,0.],required_force_norm_n=.1))
        self.assertFalse(missing['passed'])
        self.assertEqual(missing['reason'],'missing_bilateral_selected_parcel_contact')
        weak=GraspSortingTask.held_grip_transport_ready(task,dict(
            passed=True,target_force_norm_n=[20.,0.05],required_force_norm_n=.1))
        self.assertFalse(weak['passed'])
        ready=GraspSortingTask.held_grip_transport_ready(task,dict(
            passed=True,target_force_norm_n=[20.,18.],required_force_norm_n=.1))
        self.assertTrue(ready['passed'])
        self.assertIsNone(ready['reason'])

    def test_payload_adsorb_locks_and_clears(self):
        task=self.task()
        task.flange_id=0
        task.flange_to_tool=np.eye(4)
        task.held_relative_reference=None
        task.adsorbed_aperture_rad=None
        task.scene=SimpleNamespace(env_prim_paths=['/World/envs/env_0'])
        task.robot.root_physx_view=SimpleNamespace(link_paths=[['/Robot/link6']])
        task.parcels=SimpleNamespace(write_object_pose_to_sim=Mock(),write_object_velocity_to_sim=Mock(),
            root_physx_view=SimpleNamespace(prim_paths=['/Parcel_0','/Parcel_1','/Parcel_2','/Parcel_3']),
            data=SimpleNamespace(object_link_pos_w=torch.tensor([[[.1,0.,1.]]]*4).transpose(0,1),
                object_link_quat_w=torch.tensor([[[1.,0.,0.,0.]]]*4).transpose(0,1)))
        task.robot.data=SimpleNamespace(
            joint_pos=torch.tensor([[.35]]),
            joint_pos_target=torch.tensor([[.7]]),
            body_pos_w=torch.tensor([[[0.,0.,1.]]]),
            body_quat_w=torch.tensor([[[1.,0.,0.,0.]]]),
            body_lin_vel_w=torch.tensor([[[1.,0.,0.]]]),
            body_ang_vel_w=torch.tensor([[[0.,0.,1.]]]),
        )
        relative=np.eye(4);relative[0,3]=.1
        task.physical_carried_relative=lambda:relative.copy()
        contact=dict(passed=True,target_force_norm_n=[2.,3.],required_force_norm_n=.1)
        usd=SimpleNamespace(get_context=lambda:SimpleNamespace(get_stage=lambda:'stage'))
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules',
                {'omni':SimpleNamespace(usd=usd),'omni.usd':usd}), patch(
                'isaaclab_pipeline.grasp_payload_latch.PhysicalPayloadLatch') as factory:
            latch=factory.return_value;latch.engage.return_value=dict(mode='physx_fixed_joint')
            task.cycle_dir=Path(directory)
            GraspSortingTask.begin_payload_adsorb(task,3,bilateral_contact=contact)
            self.assertEqual(latch.engage.call_args.args[:2],('/Robot/link6','/Parcel_3'))
            self.assertEqual(latch.engage.call_args.args[-1],contact)
        self.assertTrue(task.payload_adsorbed)
        self.assertEqual(task.attached,3)
        self.assertIsNotNone(task.held_relative_reference)
        self.assertAlmostEqual(task.adsorbed_aperture_rad,.35)
        self.assertEqual(task.robot._grasp_motor_mode_override,'position')
        task.parcels.write_object_pose_to_sim.assert_not_called()
        task.parcels.write_object_velocity_to_sim.assert_not_called()
        GraspSortingTask.end_payload_adsorb(task)
        latch.release.assert_called_once()
        self.assertFalse(task.payload_adsorbed)
        self.assertIsNone(task.adsorbed_aperture_rad)

    def test_maintain_position_holds_adsorbed_aperture(self):
        task=self.task(target=.7)
        task.payload_adsorbed=True
        task.adsorbed_aperture_rad=.35
        task.held_grip_active=True
        task.robot.data.joint_pos=torch.tensor([[.35]])
        GraspSortingTask.maintain_held_grip(task)
        self.assertEqual(task.robot._grasp_motor_mode_override,'position')
        target=float(task.robot.set_joint_position_target.call_args.args[0][0,0])
        self.assertAlmostEqual(target,.35)


if __name__=='__main__':
    unittest.main()
