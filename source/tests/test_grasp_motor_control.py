from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.grasp_motor_control import (motor_command,apply_motor_command,native_motor_observation,
    aperture_motor_speed_limit,empty_hand_actuation_timeout)
from isaaclab_pipeline.grasp_asset import grasp_force_torque_limit


class GripperMotorContract(unittest.TestCase):
    def test_empty_hand_deadline_uses_motor_travel_not_a_shorter_fixed_timer(self):
        self.assertEqual(empty_hand_actuation_timeout(.7,0.),.6)
        timeout=empty_hand_actuation_timeout(.7,0.,.25)
        self.assertAlmostEqual(timeout,.7/aperture_motor_speed_limit(.25)+.25)
        self.assertGreater(timeout,.6)
        self.assertEqual(empty_hand_actuation_timeout(.1,0.,.25),.6)
        with self.assertRaises(ValueError):empty_hand_actuation_timeout(float('nan'),0.,.25)
    def test_aperture_rate_conversion_is_bounded_and_does_not_change_default_motor(self):
        from isaaclab_pipeline.grasp_asset import jaw_force_geometry
        _,derivative=jaw_force_geometry()
        limit=aperture_motor_speed_limit(.25)
        self.assertLessEqual(max(abs(derivative))*limit,.25)
        self.assertLess(limit,2.)
        for bad in (0.,-.1,.251,float('nan')):
            with self.assertRaises(ValueError):aperture_motor_speed_limit(bad)
        robot,_=self.robot(True)
        robot.write_joint_velocity_limit_to_sim=Mock()
        apply_motor_command(robot,[0],125.,'hybrid')
        robot.write_joint_velocity_limit_to_sim.assert_not_called()

    def test_opt_in_rate_changes_only_motor_cap_once_and_keeps_force_budget(self):
        robot,actuator=self.robot(True)
        actuator.velocity_limit=torch.tensor([[2.]])
        robot.write_joint_velocity_limit_to_sim=Mock()
        robot._grasp_aperture_speed_m_s=.25
        expected=motor_command(.56,.7,125.,'hybrid')
        command=apply_motor_command(robot,[0],125.,'hybrid')
        self.assertAlmostEqual(command['torque_limit_nm'],expected['torque_limit_nm'],places=6)
        self.assertAlmostEqual(command['feedforward_effort_nm'],expected['feedforward_effort_nm'],places=6)
        robot.write_joint_velocity_limit_to_sim.assert_called_once()
        self.assertEqual(robot.write_joint_velocity_limit_to_sim.call_args.kwargs['joint_ids'],[0])
        self.assertAlmostEqual(float(actuator.velocity_limit[0,0]),aperture_motor_speed_limit(.25),places=6)
        apply_motor_command(robot,[0],125.,'hybrid')
        robot.write_joint_velocity_limit_to_sim.assert_called_once()

    def test_reused_robot_restores_legacy_cap_when_the_rate_option_is_removed(self):
        robot,actuator=self.robot(True)
        actuator.velocity_limit=torch.tensor([[2.]])
        robot.write_joint_velocity_limit_to_sim=Mock()
        robot._grasp_aperture_speed_m_s=.25
        apply_motor_command(robot,[0],125.,'hybrid')
        robot._grasp_aperture_speed_m_s=None
        apply_motor_command(robot,[0],125.,'hybrid')
        self.assertEqual(float(actuator.velocity_limit[0,0]),2.)
        self.assertFalse(hasattr(robot,'_grasp_applied_motor_velocity_limit_rad_s'))
        apply_motor_command(robot,[0],125.,'hybrid')
        self.assertEqual(robot.write_joint_velocity_limit_to_sim.call_count,2)

    def test_native_observation_records_inputs_not_measured_output_torque(self):
        view=Mock()
        for name in ('get_dof_positions','get_dof_velocities','get_dof_actuation_forces',
                'get_dof_stiffnesses','get_dof_dampings','get_dof_max_forces',
                'get_dof_position_targets','get_dof_velocity_targets'):
            getattr(view,name).return_value=torch.tensor([[0.,2.]])
        result=native_motor_observation(SimpleNamespace(root_physx_view=view),1)
        self.assertEqual(len(result),8)
        self.assertEqual(result['native_motor_actuation_input_nm'],2.)
        self.assertNotIn('measured_torque_nm',result)
        view.get_dof_positions.return_value=torch.tensor([[0.,float('nan')]])
        with self.assertRaises(RuntimeError):
            native_motor_observation(SimpleNamespace(root_physx_view=view),1)

    def test_force_closure_uses_existing_budget_even_at_narrow_aperture(self):
        for angle in np.linspace(0.,.7,15):
            for force in (10.,30.,125.):
                command=motor_command(angle,.7,force,'force')
                self.assertTrue(command['closing_force_control'])
                self.assertEqual(command['stiffness'],0.)
                self.assertEqual(command['damping'],0.)
                self.assertEqual(command['feedforward_effort_nm'],grasp_force_torque_limit(angle,force))
                self.assertLessEqual(command['feedforward_effort_nm'],14.)
        command=motor_command(.56,.7,125.,'force')
        self.assertGreater(command['feedforward_effort_nm'],2.*40.*(.7-.56))

    def test_opening_never_retains_closing_feedforward(self):
        for target in (0.,.1,.4,.6):
            command=motor_command(.65,target,10.,'force')
            self.assertFalse(command['closing_force_control'])
            self.assertEqual(command['feedforward_effort_nm'],0.)
            self.assertEqual(command['stiffness'],40.)
            self.assertEqual(command['damping'],1.)

    def test_position_mode_preserves_original_pd(self):
        command=motor_command(.56,.7,125.,'position')
        self.assertEqual(command['stiffness'],40.)
        self.assertEqual(command['damping'],1.)
        self.assertEqual(command['feedforward_effort_nm'],0.)

    def robot(self,implicit):
        actuator=SimpleNamespace(is_implicit_model=implicit,effort_limit=torch.tensor([[14.]]),
            stiffness=torch.tensor([[40.]]),damping=torch.tensor([[1.]]))
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.56]]),
            joint_pos_target=torch.tensor([[.7]])),actuators=dict(fingers=actuator),
            set_joint_effort_target=Mock(),write_joint_effort_limit_to_sim=Mock(),
            write_joint_stiffness_to_sim=Mock(),write_joint_damping_to_sim=Mock())
        return robot,actuator

    def test_model_and_native_caps_synchronized_and_opening_clears_torque(self):
        robot,actuator=self.robot(True)
        command=apply_motor_command(robot,[0],125.,'force')
        self.assertAlmostEqual(float(actuator.effort_limit[0,0]),command['torque_limit_nm'],places=5)
        self.assertEqual(float(actuator.stiffness[0,0]),0.)
        self.assertEqual(float(actuator.damping[0,0]),0.)
        robot.write_joint_stiffness_to_sim.assert_called_once()
        robot.write_joint_damping_to_sim.assert_called_once()
        self.assertGreater(float(robot.set_joint_effort_target.call_args.args[0][0,0]),0.)
        robot.data.joint_pos_target[0,0]=0.
        apply_motor_command(robot,[0],10.,'force')
        self.assertEqual(float(robot.set_joint_effort_target.call_args.args[0][0,0]),0.)
        self.assertEqual(float(actuator.stiffness[0,0]),40.)
        self.assertEqual(float(actuator.damping[0,0]),1.)
        self.assertEqual(robot.write_joint_stiffness_to_sim.call_count,2)

    def test_implicit_diagnostic_clamp_matches_native_limit(self):
        robot,actuator=self.robot(True)
        command=apply_motor_command(robot,[0],30.,'position')
        self.assertAlmostEqual(float(actuator.effort_limit[0,0]),command['torque_limit_nm'],places=5)

    def test_pusher_position_override_reaches_native_step_without_raising_force_budget(self):
        robot,actuator=self.robot(True)
        expected=apply_motor_command(robot,[0],125.,'force')
        robot._grasp_motor_mode_override='position'
        actual=apply_motor_command(robot,[0],125.,'force')
        self.assertFalse(actual['closing_force_control'])
        self.assertEqual(actual['feedforward_effort_nm'],0.)
        self.assertEqual(actual['torque_limit_nm'],expected['torque_limit_nm'])
        del robot._grasp_motor_mode_override
        self.assertTrue(apply_motor_command(robot,[0],125.,'force')['closing_force_control'])

    def test_mixed_actuator_mode_refused(self):
        for mode in ('force','position'):
            robot,_=self.robot(False)
            with self.assertRaises(RuntimeError):
                apply_motor_command(robot,[0],125.,mode)
            robot.set_joint_effort_target.assert_not_called()

    def test_unbounded_or_unknown_requests_refused(self):
        for args in ((.5,.7,126.,'force'),(.5,.7,125.,'unknown'),(.5,1.,125.,'force'),
                (float('nan'),.7,125.,'force')):
            with self.assertRaises(ValueError):
                motor_command(*args)


if __name__=='__main__':
    unittest.main()
