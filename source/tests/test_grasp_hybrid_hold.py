from pathlib import Path
import ast
import inspect
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from isaaclab_pipeline.grasp_encoder_closure import EncoderClosure
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_motor_control import motor_command,GRIPPER_CONTROLLERS


class HybridGripContract(unittest.TestCase):
    def test_scene_and_cli_use_the_same_controller_registry(self):
        from isaaclab_pipeline.scene2_conveyor import build_scene2_cfg
        self.assertIn('hybrid',GRIPPER_CONTROLLERS)
        source=ast.parse(inspect.getsource(build_scene2_cfg))
        self.assertTrue(any(isinstance(n,ast.Compare) and isinstance(n.left,ast.Name) and
            n.left.id=='grasp_motor_controller' and any(isinstance(x,ast.Name) and
                x.id=='GRIPPER_CONTROLLERS' for x in n.comparators) for n in ast.walk(source)))
        cli=ast.parse((Path(__file__).resolve().parents[1]/'isaaclab_pipeline/run_grasp_sort.py').read_text())
        argument=next(n for n in ast.walk(cli) if isinstance(n,ast.Call) and n.args and
            isinstance(n.args[0],ast.Constant) and n.args[0].value=='--gripper-controller')
        self.assertEqual(next(k.value.id for k in argument.keywords if k.arg=='choices'),'GRIPPER_CONTROLLERS')

    def test_hold_uses_existing_force_budget_and_opening_stays_position_controlled(self):
        hold=motor_command(.63,.7,125.,'hybrid')
        original=motor_command(.63,.7,125.,'position')
        self.assertEqual(hold['torque_limit_nm'],original['torque_limit_nm'])
        self.assertEqual(hold['feedforward_effort_nm'],hold['torque_limit_nm'])
        self.assertEqual(hold['stiffness'],0.)
        opened=motor_command(.63,0.,125.,'hybrid')
        self.assertEqual(opened['stiffness'],40.)
        self.assertEqual(opened['feedforward_effort_nm'],0.)

    def test_existing_obstruction_can_settle_without_requiring_new_motion(self):
        monitor=EncoderClosure(.3,minimum_motion_rad=0.)
        for i in range(4):monitor.observe((i+1)*.01,.3,0.)
        self.assertTrue(monitor.accepted)
        empty=EncoderClosure(.3,minimum_motion_rad=0.)
        empty.observe(.01,.7,0.)
        self.assertFalse(empty.accepted)

    def test_closure_positions_first_then_force_holds_before_acceptance_without_force_sensor_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)),
                joint_vel=torch.zeros((1,1))),set_joint_position_target=Mock())
            sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
            counts={};commands=[]
            def step(count):
                phase=robot._grasp_motor_mode_override
                counts[phase]=counts.get(phase,0)+1
                robot.data.joint_pos[0,0]=min(.2,counts[phase]*.1) if phase=='position' else min(.3,.2+counts[phase]*.05)
            task=SimpleNamespace(robot=robot,drive_ids=[0],cycle_dir=Path(directory),
                args=SimpleNamespace(gripper_controller='hybrid'),step=step,
                update_hand_force_limit=lambda:commands.append(robot._grasp_motor_mode_override),
                scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor})
            _,report=GraspSortingTask.close_from_encoder(task,0)
            self.assertTrue(report['accepted'])
            self.assertEqual([row['name'] for row in report['phases']],['position_close','bounded_force_hold'])
            self.assertGreater(commands.count('force'),0)
            self.assertFalse(hasattr(robot,'_grasp_motor_mode_override'))
            self.assertFalse(report['contact_forces_used_for_acceptance'])

    def test_explicit_soft_close_keeps_full_hold_force_and_restores_motor_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)),
                joint_vel=torch.zeros((1,1))),set_joint_position_target=Mock())
            sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
            task=SimpleNamespace(robot=robot,drive_ids=[0],cycle_dir=Path(directory),
                args=SimpleNamespace(gripper_controller='hybrid',encoder_close_force_n=25.),
                scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor})
            commands=[]
            def step(count):robot.data.joint_pos[0,0]=.2
            task.step=step
            task.update_hand_force_limit=lambda:commands.append((robot._grasp_motor_mode_override,task.hand_force_n))
            _,report=GraspSortingTask.close_from_encoder(task,0)
            self.assertTrue(report['accepted'])
            self.assertTrue(all(force==25. for phase,force in commands if phase=='position'))
            self.assertTrue(all(force==125. for phase,force in commands if phase=='force'))
            self.assertTrue(any(phase=='force' for phase,_ in commands))
            self.assertEqual(task.hand_force_n,125.)
            self.assertFalse(hasattr(robot,'_grasp_motor_mode_override'))
