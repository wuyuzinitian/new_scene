from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
import numpy as np
import torch
from isaaclab_pipeline.grasp_execution import GraspSortingTask,NoCheckedRecoveryError


class GraspRecoveryContract(unittest.TestCase):
    def test_already_open_measured_retreat_gap_failure_uses_existing_checked_contact_escape(self):
        from unittest.mock import Mock,patch
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory)
            task.hand_force_n=125.
            task.check_full_opening.return_value=dict(passed=False)
            def command(*args,**kwargs):
                task.robot.data.joint_pos[0,0]=.0033
                return np.zeros((12,2,3))
            task.command_hand=Mock(side_effect=command)
            with patch.object(GraspSortingTask,'recover_open_hand_contact',return_value=dict(passed=True)) as escape:
                GraspSortingTask._recover_failed_contact_impl(task,2)
            escape.assert_called_once_with(task,2)
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['retreat_completed'])
            self.assertFalse(report['attempts'][0]['measured_endpoint_full_opening']['passed'])
            self.assertTrue(report['attempts'][0]['open_hand_contact_escape']['passed'])
            self.assertEqual(task.command_hand.call_count,1)

    def test_open_endpoint_failure_cannot_be_cleared_by_a_failed_escape(self):
        from unittest.mock import Mock,patch
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory)
            task.hand_force_n=125.;task.check_full_opening.return_value=dict(passed=False)
            task.robot.data.joint_pos[0,0]=0.
            with patch.object(GraspSortingTask,'recover_open_hand_contact',
                    side_effect=NoCheckedRecoveryError('No checked full-pad exit')) as escape:
                with self.assertRaisesRegex(RuntimeError,'No checked full-pad exit'):
                    GraspSortingTask._recover_failed_contact_impl(task,2)
            escape.assert_called_once()
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertFalse(report['retreat_completed'])

    def partial_noncontact_task(self,directory,force=0.):
        task=self.open_contact_task(directory)
        task.robot.data.joint_pos[0,0]=.35
        task.scene={name:SimpleNamespace(data=SimpleNamespace(
            net_forces_w=torch.zeros((1,2,3)),force_matrix_w=torch.zeros((1,1,8,3))))
            for name in ('finger_contacts','left_parcel_contacts','right_parcel_contacts')}
        task.scene['left_parcel_contacts'].data.force_matrix_w[0,0,6,0]=force
        def open_hand(*args,**kwargs):
            task.robot.data.joint_pos[0,0]=0.
            return np.zeros((4,2,3))
        task.command_hand.side_effect=open_hand
        return task

    def test_measured_noncontact_partial_hand_can_exit_before_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.partial_noncontact_task(directory)
            report=GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
            self.assertTrue(report['passed']);self.assertTrue(report['final_noncontact_evidence']['passed'])
            task.recover_failed_grasp.assert_called_once_with(open_after=True,minimum_directional_distance_m=.07)
            self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_partial_retreat_does_not_ignore_other_parcel_contacts_or_nan(self):
        for force in (1.,float('nan')):
            with self.subTest(force=force),tempfile.TemporaryDirectory() as directory:
                task=self.partial_noncontact_task(directory,force)
                with self.assertRaises(NoCheckedRecoveryError):
                    GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
                task.recover_failed_grasp.assert_not_called();task.command_hand.assert_not_called()

    def one_sided_task(self,directory,left_target_n,right_target_n=0.,left_net_extra_n=0.):
        task=self.partial_noncontact_task(directory)
        task.scene['finger_contacts'].body_names=['rq_left_inner_finger','rq_right_inner_finger']
        task.scene['left_parcel_contacts'].data.force_matrix_w[0,0,2,2]=left_target_n
        task.scene['right_parcel_contacts'].data.force_matrix_w[0,0,2,2]=right_target_n
        task.scene['finger_contacts'].data.net_forces_w[0,0,2]=left_target_n+left_net_extra_n
        task.scene['finger_contacts'].data.net_forces_w[0,1,2]=right_target_n
        def open_hand(*args,**kwargs):
            task.robot.data.joint_pos[0,0]=0.
            for name in ('finger_contacts','left_parcel_contacts','right_parcel_contacts'):
                data=task.scene[name].data
                data.net_forces_w.zero_();data.force_matrix_w.zero_()
            return np.zeros((4,2,3))
        task.command_hand.side_effect=open_hand
        return task

    def test_one_finger_resting_on_the_failed_target_can_retreat_before_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.one_sided_task(directory,28.)
            report=GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
            self.assertTrue(report['passed']);self.assertFalse(report['initial_noncontact_evidence']['passed'])
            self.assertTrue(report['initial_noncontact_evidence']['one_sided_target_only'])
            task.recover_failed_grasp.assert_called_once_with(open_after=True,minimum_directional_distance_m=.07)

    def test_squeeze_or_unexplained_finger_load_still_blocks_partial_retreat(self):
        for left,right,extra in ((28.,3.,0.),(28.,0.,2.)):
            with self.subTest(right=right,extra=extra),tempfile.TemporaryDirectory() as directory:
                task=self.one_sided_task(directory,left,right,extra)
                with self.assertRaises(NoCheckedRecoveryError):
                    GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
                task.recover_failed_grasp.assert_not_called()

    def test_partial_retreat_requires_unfiltered_finger_contact_clearance(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.partial_noncontact_task(directory)
            task.scene['finger_contacts'].data.net_forces_w[0,1,0]=1.
            with self.assertRaises(NoCheckedRecoveryError):
                GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
            task.recover_failed_grasp.assert_not_called()

    def test_partial_retreat_never_opens_before_checked_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.partial_noncontact_task(directory)
            task.check_full_opening.return_value=dict(passed=False)
            with self.assertRaises(NoCheckedRecoveryError):
                GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)
            task.command_hand.assert_not_called()

    def test_partial_retreat_needs_actual_not_only_commanded_full_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.partial_noncontact_task(directory)
            task.command_hand.side_effect=None
            with self.assertRaisesRegex(NoCheckedRecoveryError,'actual full opening'):
                GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)

    def test_partial_retreat_rechecks_all_contacts_after_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.partial_noncontact_task(directory)
            def open_hand(*args,**kwargs):
                task.robot.data.joint_pos[0,0]=0.
                task.scene['right_parcel_contacts'].data.force_matrix_w[0,0,7,0]=2.
                return np.zeros((4,2,3))
            task.command_hand.side_effect=open_hand
            with self.assertRaisesRegex(NoCheckedRecoveryError,'contact clearance'):
                GraspSortingTask.recover_closed_empty_contact(task,2,noncontact_partial=True)

    def open_contact_task(self,directory,force=0.,endpoint=True):
        from unittest.mock import Mock
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.0015]])),
            set_joint_position_target=Mock())
        return SimpleNamespace(robot=robot,drive_ids=[0],attached=None,cycle_dir=Path(directory),
            jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
            pad_half_extents=np.asarray([.00375,.015,.035]),
            recover_failed_grasp=Mock(),check_full_opening=Mock(return_value=dict(passed=endpoint)),
            check_partial_opening=Mock(return_value=dict(passed=True)),
            command_hand=Mock(return_value=np.full((4,2,3),force)))

    def test_open_contact_escape_requires_checked_retreat_and_measured_clearance(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory)
            task.robot._grasp_motor_mode_override='force'
            report=GraspSortingTask.recover_open_hand_contact(task,2)
            self.assertTrue(report['passed']);self.assertFalse(report['empty_hand_assumed'])
            task.recover_failed_grasp.assert_called_once_with(open_after=True,minimum_directional_distance_m=.07)
            task.command_hand.assert_called_once_with(0.,.4,contact_target=2)
            self.assertEqual(task.robot._grasp_motor_mode_override,'force')

    def test_open_contact_escape_rejects_partial_opening_attached_or_nan(self):
        for kind in ('partial','attached','nan'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                task=self.open_contact_task(directory)
                if kind=='partial':task.robot.data.joint_pos[0,0]=.1
                if kind=='nan':task.robot.data.joint_pos[0,0]=float('nan')
                if kind=='attached':task.attached=2
                with self.assertRaises(NoCheckedRecoveryError):
                    GraspSortingTask.recover_open_hand_contact(task,2)
                task.recover_failed_grasp.assert_not_called()

    def test_open_contact_escape_checks_remaining_sweep_before_command_and_final_world_after(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory)
            events=[]
            task.recover_failed_grasp.side_effect=lambda **kwargs:events.append('retreat')
            task.check_partial_opening.side_effect=lambda angle:events.append('sweep') or dict(passed=True)
            task.command_hand.side_effect=lambda *args,**kwargs:events.append('open') or np.zeros((4,2,3))
            task.check_full_opening.side_effect=lambda:events.append('endpoint') or dict(passed=True)
            report=GraspSortingTask.recover_open_hand_contact(task,2)
            self.assertTrue(report['passed'])
            self.assertEqual(events,['retreat','sweep','open','endpoint'])

    def test_open_contact_escape_never_commands_an_unproved_remaining_sweep(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory)
            task.check_partial_opening.return_value=dict(passed=False)
            with self.assertRaises(NoCheckedRecoveryError):
                GraspSortingTask.recover_open_hand_contact(task,2)
            task.command_hand.assert_not_called();task.check_full_opening.assert_not_called()

    def test_open_contact_escape_does_not_clear_unproved_endpoint_or_remaining_force(self):
        for kind in ('endpoint','force','nan'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                task=self.open_contact_task(directory,force=float('nan') if kind=='nan' else 1.,
                    endpoint=kind!='endpoint')
                with self.assertRaises(NoCheckedRecoveryError):
                    GraspSortingTask.recover_open_hand_contact(task,2)
                task.command_hand.assert_called_once_with(0.,.4,contact_target=2)
                self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_contact_recovery_tries_checked_escape_only_after_measured_full_open(self):
        from unittest.mock import Mock,patch
        with tempfile.TemporaryDirectory() as directory:
            task=self.open_contact_task(directory,force=1.)
            task.hand_force_n=125.
            def command(target,seconds,contact_target=None):
                task.robot.data.joint_pos[0,0]=target
                return np.ones((12,2,3))
            task.command_hand=command;task.check_partial_opening=Mock(return_value=dict(passed=True))
            with patch.object(GraspSortingTask,'recover_open_hand_contact',return_value=dict(passed=True)) as escape:
                GraspSortingTask.recover_failed_contact(task,2)
            escape.assert_called_once_with(task,2)
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['released']);self.assertTrue(report['retreat_completed'])

    def test_checked_recovery_uses_normal_opening_budget_not_reduced_closing_request(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            q=torch.tensor([[.4]])
            task=SimpleNamespace(hand_force_n=10.,cycle_dir=Path(directory),drive_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
                check_partial_opening=Mock(return_value=dict(passed=True)),
                recover_failed_grasp=Mock(),check_full_opening=Mock(return_value=dict(passed=True)))
            def command(target,seconds,contact_target=None):
                self.assertEqual(task.hand_force_n,125.)
                self.assertEqual(contact_target,2)
                q[0,0]=target
                return np.zeros((12,2,3))
            task.command_hand=command
            GraspSortingTask.recover_failed_contact(task,2)
            task.check_partial_opening.assert_called_once()
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['retreat_completed'])
            self.assertEqual(report['opening_force_request_n'],125.)

    def closed_empty_task(self,directory,endpoint_clear=True,force=0.):
        from unittest.mock import Mock
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.7]])),
            set_joint_position_target=Mock())
        def retreat(**kwargs):
            self.assertEqual(kwargs,dict(open_after=True))
            self.assertEqual(robot._grasp_motor_mode_override,'position')
            self.assertAlmostEqual(float(robot.set_joint_position_target.call_args.args[0][0,0]),.7,places=6)
        return SimpleNamespace(robot=robot,drive_ids=[0],attached=None,
            jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
            cycle_dir=Path(directory),recover_failed_grasp=Mock(side_effect=retreat),
            check_full_opening=Mock(return_value=dict(passed=endpoint_clear)),
            command_hand=Mock(return_value=np.full((4,2,3),force)))

    def test_closed_empty_retreat_preserves_angle_then_checks_actual_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.closed_empty_task(directory)
            report=GraspSortingTask.recover_closed_empty_contact(task,1)
            self.assertTrue(report['passed']);task.recover_failed_grasp.assert_called_once_with(open_after=True)
            task.command_hand.assert_called_once_with(0.,.4,contact_target=1)
            self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_closed_empty_retreat_never_opens_from_unchecked_endpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.closed_empty_task(directory,endpoint_clear=False)
            task.robot._grasp_motor_mode_override='force'
            with self.assertRaisesRegex(NoCheckedRecoveryError,'endpoint'):
                GraspSortingTask.recover_closed_empty_contact(task,1)
            task.command_hand.assert_not_called()
            self.assertEqual(task.robot._grasp_motor_mode_override,'force')

    def test_closed_empty_retreat_rejects_possible_carried_object_or_remaining_force(self):
        for kind in ('partial','attached','force','nan'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                task=self.closed_empty_task(directory,force=1. if kind=='force' else 0.)
                if kind=='partial':task.robot.data.joint_pos[0,0]=.4
                if kind=='nan':task.robot.data.joint_pos[0,0]=float('nan')
                if kind=='attached':task.attached=1
                with self.assertRaises(NoCheckedRecoveryError):
                    GraspSortingTask.recover_closed_empty_contact(task,1)
                if kind!='force':task.recover_failed_grasp.assert_not_called()

    def test_target_only_closed_sweep_failure_tries_checked_retreat_not_blind_open(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            task=self.closed_empty_task(directory)
            task.parcels=SimpleNamespace(object_names=['other','target'])
            task.check_partial_opening=lambda angle:dict(passed=False,
                reason='contact_penetration_increased',obstacle='target')
            with patch.object(GraspSortingTask,'recover_closed_empty_contact',return_value=dict(passed=True)) as fallback:
                GraspSortingTask.recover_failed_contact(task,1)
            fallback.assert_called_once_with(task,1)
            task.command_hand.assert_not_called()
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['retreat_completed'])

    def test_closed_empty_hand_exits_before_attempting_to_open_into_neighbor(self):
        from unittest.mock import patch,Mock
        with tempfile.TemporaryDirectory() as directory:
            task=self.closed_empty_task(directory)
            task.check_full_opening.return_value=dict(passed=False,obstacle='neighbor')
            task.check_partial_opening=Mock(side_effect=AssertionError('Do not wedge empty fingers into neighbor'))
            with patch.object(GraspSortingTask,'recover_closed_empty_contact',return_value=dict(passed=True)) as fallback:
                GraspSortingTask.recover_failed_contact(task,1)
            fallback.assert_called_once_with(task,1);task.command_hand.assert_not_called()
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['released']);self.assertEqual(report['attempts'][0]['stage'],'closed_empty_before_opening')

    def test_soft_camera_objective_ranks_checked_retreats_without_weakening_hard_guard(self):
        from unittest.mock import Mock,patch
        with tempfile.TemporaryDirectory() as directory:
            def plan(*args,**kwargs):
                distance=float(np.linalg.norm(args[2]))
                return SimpleNamespace(success=True,status='checked',positions=np.asarray([np.zeros(6),np.full(6,distance)]))
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                plan_contact_escape_interpolated=plan,check_recovery_curve=lambda *args:dict(passed=True))
            task=SimpleNamespace(sync_world=lambda:[],q=lambda:np.zeros(6),planner=planner,
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),execute=Mock())
            preference=Mock(side_effect=lambda q:dict(score=abs(float(q[0])-.06),passed=False))
            with patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task,endpoint_preference=preference,
                    endpoint_guard=lambda q:dict(passed=q[0]>.01))
            task.execute.assert_called_once()
            self.assertAlmostEqual(task.execute.call_args.args[0].positions[-1,0],.06)
            self.assertTrue(all(call.args[0][0]>.01 for call in preference.call_args_list))

    def test_recovery_camera_guard_selects_checked_clear_endpoint(self):
        from unittest.mock import Mock,patch
        with tempfile.TemporaryDirectory() as directory:
            def plan(*args,**kwargs):
                distance=float(np.linalg.norm(args[2]))
                return SimpleNamespace(success=True,status='checked',positions=np.asarray([np.zeros(6),np.full(6,distance)]))
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                plan_contact_escape_interpolated=plan,check_recovery_curve=lambda *args:dict(passed=True))
            task=SimpleNamespace(sync_world=lambda:[],q=lambda:np.zeros(6),planner=planner,
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),execute=Mock())
            guard=Mock(side_effect=lambda q:dict(passed=q[0]>=.015))
            with patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task,endpoint_guard=guard)
            self.assertEqual(guard.call_count,3)
            task.execute.assert_called_once()
            self.assertAlmostEqual(task.execute.call_args.args[0].positions[-1,0],.015)

    def test_measured_endpoint_is_rechecked_before_final_full_open(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory:
            q=torch.tensor([[.4]]);commands=[]
            def command(target,seconds,contact_target=None):
                q[0,0]=target;commands.append((target,seconds));return np.zeros((12,2,3))
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),drive_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
                command_hand=command,check_partial_opening=lambda angle:dict(passed=True),
                recover_failed_grasp=Mock(),check_full_opening=Mock(side_effect=[dict(passed=False),dict(passed=True)]))
            GraspSortingTask.recover_failed_contact(task,2)
            self.assertEqual(task.recover_failed_grasp.call_count,2)
            self.assertEqual(commands[-1],(0.,.4))
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertFalse(report['attempts'][0]['measured_endpoint_full_opening']['passed'])
            self.assertTrue(report['attempts'][1]['measured_endpoint_full_opening']['passed'])

    def test_no_measured_clearance_never_starts_final_unchecked_full_open(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            q=torch.tensor([[.1]]);commands=[]
            def command(target,seconds,contact_target=None):
                q[0,0]=target;commands.append(seconds);return np.zeros((12,2,3))
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),drive_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
                command_hand=command,check_partial_opening=lambda angle:dict(passed=True),
                recover_failed_grasp=lambda **kwargs:None,check_full_opening=lambda:dict(passed=False))
            with patch.object(GraspSortingTask,'recover_open_hand_contact',
                    side_effect=NoCheckedRecoveryError('Measured retreat endpoint has no checked exit')) as escape:
                with self.assertRaisesRegex(RuntimeError,'Measured retreat endpoint'):
                    GraspSortingTask.recover_failed_contact(task,2)
            self.assertGreater(escape.call_count,0)
            self.assertNotIn(.4,commands)

    def test_clear_contact_can_open_farther_until_arm_retreat_becomes_available(self):
        with tempfile.TemporaryDirectory() as directory:
            q=torch.tensor([[.4]]);proofs=[];retreats=[];commands=[]
            def command(target,seconds,contact_target=None):
                q[0,0]=target;commands.append(target)
                return np.zeros((12,2,3))
            def retreat(**kwargs):
                retreats.append(float(q[0,0]))
                if q[0,0]>.28:
                    raise NoCheckedRecoveryError('no route at this finger angle')
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),command_hand=command,
                check_partial_opening=lambda angle:proofs.append(angle) or dict(passed=True),
                recover_failed_grasp=retreat,check_full_opening=lambda:dict(passed=True))
            GraspSortingTask.recover_failed_contact(task,2)
            self.assertGreater(len(proofs),3);self.assertEqual(len(proofs),len(retreats))
            self.assertEqual(commands[-1],0.)
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['released']);self.assertTrue(report['retreat_completed'])
            self.assertTrue(all('retreat_error' in row for row in report['attempts'][:-1]))

    def test_motion_fault_is_not_mistaken_for_an_unavailable_retreat(self):
        with tempfile.TemporaryDirectory() as directory:
            calls=[];q=torch.tensor([[.4]])
            def command(target,seconds,contact_target=None):
                q[0,0]=target;calls.append(target)
                return np.zeros((12,2,3))
            def fault(**kwargs):
                raise RuntimeError('actuator execution fault')
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),command_hand=command,
                check_partial_opening=lambda angle:dict(passed=True),recover_failed_grasp=fault,
                check_full_opening=lambda:dict(passed=True))
            with self.assertRaisesRegex(RuntimeError,'actuator execution fault'):
                GraspSortingTask.recover_failed_contact(task,2)
            self.assertEqual(len(calls),1)
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertFalse(report['retreat_completed'])
            self.assertEqual(report['failure'],'actuator execution fault')

    def test_release_can_use_more_than_three_checked_opening_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            q=torch.tensor([[.55]]);proofs=[];recovered=[]
            angles=np.linspace(0.,.7,8);gaps=np.linspace(.128,0.,8)
            def command(target,seconds,contact_target=None):
                q[0,0]=target
                clear=np.interp(target,angles,gaps)>.06
                return np.full((max(1,round(seconds/.01)),2,3),0. if clear else 1.)
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),drive_ids=[0],
                jaw_angles=angles,jaw_gaps=gaps,command_hand=command,
                check_partial_opening=lambda angle:proofs.append(angle) or dict(passed=True),
                recover_failed_grasp=lambda **kwargs:recovered.append(True),check_full_opening=lambda:dict(passed=True))
            GraspSortingTask.recover_failed_contact(task,2)
            self.assertGreater(len(proofs),3);self.assertEqual(recovered,[True])

    def test_unsafe_finger_sweep_never_commands_opening_or_arm_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.4]]))),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
                check_partial_opening=lambda angle:dict(passed=False,reason='neighbor collision'),
                command_hand=lambda *args,**kwargs:self.fail('Unproved finger motion'),
                recover_failed_grasp=lambda **kwargs:self.fail('Unproved arm motion'))
            with self.assertRaisesRegex(RuntimeError,'not collision-safe'):
                GraspSortingTask.recover_failed_contact(task,2)
            self.assertFalse(json.loads((Path(directory)/'failed_contact_release.json').read_text())['released'])

    def test_partial_release_observes_contact_settling_without_widening_again(self):
        with tempfile.TemporaryDirectory() as directory:
            commands=[];q=torch.tensor([[.4]])
            def command(target,seconds,contact_target=None):
                commands.append((target,seconds));q[0,0]=target
                if len(commands)==1:
                    forces=np.zeros((12,2,3));forces[-3:,1,0]=[.25,.51,.26]
                    return forces
                return np.zeros((max(1,round(seconds/.01)),2,3))
            recovered=[]
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),command_hand=command,
                check_partial_opening=lambda angle:dict(passed=True),
                recover_failed_grasp=lambda **kwargs:recovered.append(True),check_full_opening=lambda:dict(passed=True))
            GraspSortingTask.recover_failed_contact(task,2)
            self.assertEqual(recovered,[True])
            self.assertEqual([seconds for _,seconds in commands],[.12,.01,.01,.4])
            self.assertTrue(all(angle==commands[0][0] for angle,_ in commands[:-1]))
            report=json.loads((Path(directory)/'failed_contact_release.json').read_text())
            self.assertTrue(report['released'])
            self.assertAlmostEqual(report['attempts'][0]['observation_s'],.14)

    def test_side_exit_is_checked_when_upward_exits_are_unreachable(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as directory:
            checked=[];executed=[]
            def plan(*args,**kwargs):
                destination=np.asarray(args[2]);checked.append(destination)
                return SimpleNamespace(success=destination[1]>.004,status='checked',
                    positions=np.asarray([np.zeros(6),np.ones(6)*.01]))
            task=SimpleNamespace(sync_world=lambda:[],q=lambda:np.zeros(6),
                planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                    plan_contact_escape_interpolated=plan,
                    check_recovery_curve=lambda *args:dict(passed=True)),
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),
                opening_sweep_at=lambda q:dict(passed=True),
                execute=lambda *args,**kwargs:executed.append(kwargs))
            with mock.patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',
                    return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task,open_after=True)
            self.assertTrue(any(row[1]>.004 for row in checked))
            self.assertEqual(executed,[dict(recovery=True)])

    def test_recovery_does_not_execute_until_full_open_sweep_is_clear(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as directory:
            endpoints=[];executed=[]
            def opening(q):
                endpoints.append(q)
                return dict(passed=len(endpoints)>1)
            plan=SimpleNamespace(success=True,status='checked',
                positions=np.asarray([np.zeros(6),np.ones(6)*.01]))
            task=SimpleNamespace(sync_world=lambda:[],q=lambda:np.zeros(6),
                planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                    plan_contact_escape_interpolated=lambda *args,**kwargs:plan,
                    check_recovery_curve=lambda *args:dict(passed=True)),
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),
                opening_sweep_at=opening,execute=lambda *args,**kwargs:executed.append(True))
            with mock.patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',
                    return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task,open_after=True)
            self.assertEqual(len(endpoints),2)
            self.assertEqual(executed,[True])

    def test_short_reachable_exit_is_not_lost_to_a_thirty_mm_minimum(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as directory:
            distances=[];executed=[]
            def plan(*args,**kwargs):
                distance=float(np.linalg.norm(args[2]));distances.append(distance)
                return SimpleNamespace(success=abs(distance-.015)<1e-8,status='checked',
                    positions=np.asarray([np.zeros(6),np.ones(6)*.01]))
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                plan_contact_escape_interpolated=plan,
                check_recovery_curve=lambda *args:dict(passed=True))
            task=SimpleNamespace(sync_world=lambda:[],q=lambda:np.zeros(6),planner=planner,
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),
                execute=lambda *args,**kwargs:executed.append(True))
            with mock.patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',
                    return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task)
            np.testing.assert_allclose(distances,[.005,.01,.015])
            self.assertEqual(executed,[True])

    def test_partial_open_precedes_retreat_and_full_open_follows_it(self):
        with tempfile.TemporaryDirectory() as directory:
            events=[];q=torch.tensor([[.4]])
            def command(target,seconds,contact_target=None):
                events.append(('open',target));q[0,0]=target
                return np.zeros((12,2,3))
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=q)),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),command_hand=command,
                check_partial_opening=lambda angle:dict(passed=True),
                recover_failed_grasp=lambda **kwargs:events.append(('retreat',kwargs)),check_full_opening=lambda:dict(passed=True))
            GraspSortingTask.recover_failed_contact(task,2)
            self.assertGreater(events[0][1],0.)
            self.assertEqual(events[1],('retreat',dict(open_after=True)))
            self.assertEqual(events[2],('open',0.))

    def test_failed_partial_release_never_starts_arm_retreat(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(hand_force_n=125.,cycle_dir=Path(directory),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.4]]))),drive_ids=[0],
                jaw_angles=np.linspace(0.,.7,8),jaw_gaps=np.linspace(.128,0.,8),
                check_partial_opening=lambda angle:dict(passed=True),
                command_hand=lambda *args,**kwargs:np.ones((12,2,3)),
                recover_failed_grasp=lambda **kwargs:self.fail('Still contacting parcel must not retreat'))
            with self.assertRaisesRegex(RuntimeError,'remains in contact'):
                GraspSortingTask.recover_failed_contact(task,2)

    def test_current_invalid_start_retreats_and_requires_recapture(self):
        with tempfile.TemporaryDirectory() as directory:
            recovered=[];synced=[]
            task=SimpleNamespace(sync_world=lambda:synced.append(True),q=lambda:np.zeros(6),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=np.zeros((1,1)))),drive_ids=[0],
                planner=SimpleNamespace(check_state=lambda *args:(False,'world_contact')),
                cycle_dir=Path(directory),recover_failed_grasp=lambda:recovered.append(True))
            self.assertFalse(GraspSortingTask.prepare_pick_start(task))
            self.assertEqual(recovered,[True]);self.assertEqual(synced,[True])

    def test_valid_start_does_not_add_a_retreat(self):
        task=SimpleNamespace(sync_world=lambda:None,q=lambda:np.zeros(6),
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=np.zeros((1,1)))),drive_ids=[0],
            planner=SimpleNamespace(check_state=lambda *args:(True,'valid')),
            recover_failed_grasp=lambda:self.fail('A valid start must not retreat'))
        self.assertTrue(GraspSortingTask.prepare_pick_start(task))

    def test_release_opening_excludes_only_a_separated_just_released_parcel(self):
        def task(force,released='parcel_01'):
            states=[]
            matrix=torch.zeros((1,1,8,3));matrix[0,0,1,2]=force
            sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=matrix))
            planner=SimpleNamespace(release_departure_obstacle=released,set_obstacle_states=states.append)
            value=SimpleNamespace(planner=planner,attached=None,drive_ids=[0],
                scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor},
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.3]]))),
                sync_world=lambda:[],q=lambda:np.zeros(6),
                opening_sweep_at=lambda joints:dict(passed=states[-1]==[('parcel_01',False)],checks=[1]))
            return value,states
        separated,states=task(0.)
        report=GraspSortingTask.released_parcel_opening(separated)
        self.assertTrue(report['passed']);self.assertEqual(report['released_obstacle_excluded'],'parcel_01')
        self.assertEqual(states,[[('parcel_01',False)],[('parcel_01',True)]])
        touching,states=task(2.)
        self.assertIsNone(GraspSortingTask.released_parcel_opening(touching));self.assertEqual(states,[])
        unreleased,states=task(0.,None)
        self.assertIsNone(GraspSortingTask.released_parcel_opening(unreleased));self.assertEqual(states,[])

    def test_failed_targets_retry_only_once_after_other_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(deferred={1},deferred_retried=set(),cycle_dir=Path(directory))
            self.assertTrue(GraspSortingTask.begin_deferred_retry(task))
            self.assertEqual(task.deferred,set())
            task.deferred.add(1)
            self.assertFalse(GraspSortingTask.begin_deferred_retry(task))
            task.deferred.add(2)
            self.assertTrue(GraspSortingTask.begin_deferred_retry(task))
            self.assertEqual(task.deferred,{1})
            self.assertEqual(task.deferred_retried,{1,2})

    def test_recovery_rechecks_curve_and_requests_explicit_execution_mode(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as directory:
            calls=[];executed=[]
            plan=SimpleNamespace(success=True,status='checked',positions=np.asarray([np.zeros(6),np.ones(6)*.01]))
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                plan_contact_escape_interpolated=lambda *args,**kwargs:plan,
                check_recovery_curve=lambda *args:calls.append(args) or dict(passed=True))
            task=SimpleNamespace(sync_world=lambda:None,q=lambda:np.zeros(6),planner=planner,
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),
                execute=lambda *args,**kwargs:executed.append((args,kwargs)))
            with mock.patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',
                    return_value=[dict(passed=True)]):
                GraspSortingTask.recover_failed_grasp(task)
            self.assertEqual(len(calls),1)
            self.assertTrue(executed[0][1]['recovery'])
            self.assertEqual(executed[0][0][1],'failed_grasp_retreat')

    def test_uncertified_recovery_stops_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=SimpleNamespace(success=False,status='collision')
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,0.],[1.,0.,0.,0.]),
                plan_contact_escape_interpolated=lambda *args,**kwargs:plan)
            task=SimpleNamespace(sync_world=lambda:None,q=lambda:np.zeros(6),planner=planner,
                frame=lambda:np.eye(4),contact_links=('pads',),cycle_dir=Path(directory),
                oriented_recovery_plan=lambda *args:None,
                execute=lambda *args,**kwargs:self.fail('Unchecked recovery must not execute'))
            with self.assertRaisesRegex(RuntimeError,'no checked local retreat'):
                GraspSortingTask.recover_failed_grasp(task)
            self.assertTrue(json.loads((Path(directory)/'recovery_proposals.json').read_text()))


if __name__=='__main__':
    unittest.main()
