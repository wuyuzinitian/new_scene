import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch

from isaaclab_pipeline.grasp_arm_feedforward import measured_recovery_gravity_hold


class RecoveryGravityContract(unittest.TestCase):
    def task(self):
        data=SimpleNamespace(joint_effort_target=torch.full((1,6),.2))
        robot=SimpleNamespace(data=data,set_joint_position_target=Mock(),
            set_joint_velocity_target=Mock(),set_joint_effort_target=Mock())
        return SimpleNamespace(attached=None,robot=robot,arm_ids=list(range(6)),
            planner=SimpleNamespace(joint_names=tuple('abcdef')),
            q=lambda:np.full(6,.3),timing_parameters=lambda:dict(payload_attached=False),
            dynamics=SimpleNamespace(static_reports=Mock(return_value=[dict(passed=True,
                static_torques_nm=[0.,2.,-1.,.3,.2,.1])])) )

    def test_measured_hold_uses_bounded_model_gravity_and_restores_effort(self):
        task=self.task();report={}
        with measured_recovery_gravity_hold(task,report):
            self.assertTrue(task._recovery_gravity_hold_active)
            np.testing.assert_allclose(task.robot.set_joint_position_target.call_args.args[0],.3)
            np.testing.assert_allclose(task.robot.set_joint_effort_target.call_args.args[0],
                [[0.,2.,-1.,.3,.2,.1]])
        self.assertFalse(hasattr(task,'_recovery_gravity_hold_active'))
        np.testing.assert_allclose(task.robot.set_joint_effort_target.call_args.args[0],.2)
        self.assertTrue(report['effort_target_restored'])
        self.assertFalse(report['external_contact_load_certified'])

    def test_fault_and_static_limit_failure_restore_original_control(self):
        task=self.task();report={}
        with self.assertRaisesRegex(RuntimeError,'test fault'):
            with measured_recovery_gravity_hold(task,report):raise RuntimeError('test fault')
        self.assertTrue(report['effort_target_restored'])
        task=self.task();task.dynamics.static_reports.return_value=[dict(passed=False)]
        with self.assertRaisesRegex(RuntimeError,'torque budget'):
            with measured_recovery_gravity_hold(task,{}):self.fail('unbounded gravity command')
        task.robot.set_joint_position_target.assert_not_called()
        np.testing.assert_allclose(task.robot.set_joint_effort_target.call_args.args[0],.2)

    def test_missing_or_nonfinite_model_torque_is_not_applied(self):
        for torque in ([0.]*5,[float('nan')]*6):
            task=self.task();task.dynamics.static_reports.return_value=[dict(passed=True,static_torques_nm=torque)]
            with self.assertRaises(RuntimeError):
                with measured_recovery_gravity_hold(task,{}):self.fail('invalid torque')
            task.robot.set_joint_position_target.assert_not_called()
