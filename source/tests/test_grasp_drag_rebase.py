import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_top_drag import rebase_two_tip_drag,execute_leveled_contact_drag


class ContactReferenceRebase(unittest.TestCase):
    def fixture(self,directory):
        measured=np.arange(6,dtype=float)*.1
        position=np.asarray([.3,.2,.4])
        xyzw=Rotation.from_euler('xyz',[.1,.2,.3]).as_quat();quat=xyzw[[3,0,1,2]]
        plan=SimpleNamespace(success=True,status='CHECKED')
        planner=SimpleNamespace(tcp_pose=Mock(return_value=(position,quat)),enable_obstacle=Mock(),
            plan_cartesian_line_interpolated=Mock(return_value=plan))
        task=SimpleNamespace(q=lambda:measured.copy(),planner=planner,drive_ids=[0],
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.6]]))),
            cycle_dir=Path(directory),sync_world=Mock())
        acquisition=dict(reason='two_tip_contact_acquired',two_tip_acquisition=dict(ready=True),
            source_path_progress_s=0.,final_target_preserved=True,final_command_joints_rad=measured+.001)
        proposal=dict(direction_robot=[-1.,0.,0.],requested_object_shift_m=.04)
        return task,acquisition,proposal,measured,position,quat,plan

    def test_rebase_uses_encoders_and_new_orientation_not_old_target_geometry(self):
        with tempfile.TemporaryDirectory() as out:
            task,acquisition,proposal,q,position,quat,expected=self.fixture(out)
            plan,start,feedback=rebase_two_tip_drag(task,proposal,dict(name='parcel_05'),acquisition)
            self.assertIs(plan,expected)
            args=task.planner.plan_cartesian_line_interpolated.call_args.args
            np.testing.assert_array_equal(args[1],q)
            np.testing.assert_allclose(args[2],position+[-.04,0.,0.])
            np.testing.assert_array_equal(args[3],quat)
            rotation=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
            np.testing.assert_allclose(feedback['normal_force_normal_robot'],-rotation[:,2])
            self.assertAlmostEqual(float(feedback['normal_force_normal_robot']@feedback['normal_tip_span_robot_m']),0.)
            self.assertEqual(task.planner.enable_obstacle.call_args_list[-1].args,('parcel_05',True))
            report=json.loads((Path(out)/'two_tip_drag_rebase.json').read_text())
            self.assertTrue(report['new_feedback_offsets_zero'])
            self.assertFalse(report['runtime_actor_pose_override'])

    def test_failed_acquisition_is_never_rebased(self):
        with tempfile.TemporaryDirectory() as out:
            task,acquisition,proposal,*_=self.fixture(out)
            for altered in (dict(acquisition,reason='contact_force_guard'),
                    dict(acquisition,source_path_progress_s=.1),dict(acquisition,final_target_preserved=False),
                    dict(acquisition,two_tip_acquisition=dict(ready=False))):
                with self.assertRaises(ValueError):rebase_two_tip_drag(task,proposal,dict(name='parcel_05'),altered)
            task.planner.tcp_pose.assert_not_called()

    def test_target_collision_restores_on_replanning_exception(self):
        with tempfile.TemporaryDirectory() as out:
            task,acquisition,proposal,*_=self.fixture(out)
            task.planner.plan_cartesian_line_interpolated.side_effect=RuntimeError('native failure')
            with self.assertRaises(RuntimeError):rebase_two_tip_drag(task,proposal,dict(name='parcel_05'),acquisition)
            self.assertEqual(task.planner.enable_obstacle.call_args_list[-1].args,('parcel_05',True))

    def test_shorter_checked_prefix_keeps_original_observed_goal(self):
        with tempfile.TemporaryDirectory() as out:
            task,acquisition,proposal,*_=self.fixture(out)
            task.planner.plan_cartesian_line_interpolated.side_effect=[
                SimpleNamespace(success=False,status='IK_FAIL'),SimpleNamespace(success=True,status='CHECKED')]
            plan,_,_=rebase_two_tip_drag(task,proposal,dict(name='parcel_05'),acquisition)
            self.assertTrue(plan.success)
            calls=task.planner.plan_cartesian_line_interpolated.call_args_list
            np.testing.assert_allclose(calls[0].args[2]-calls[1].args[2],[-.02,0.,0.])
            report=json.loads((Path(out)/'two_tip_drag_rebase.json').read_text())
            self.assertEqual(report['remaining_stroke_m'],.04)
            self.assertEqual([row['distance_m'] for row in report['attempts']],[.04,.02])


class ReacquisitionContinuation(unittest.TestCase):
    def test_loaded_tips_use_explicit_load_and_share_gravity_budget(self):
        with tempfile.TemporaryDirectory() as out:
            task,proposal,level=self.fixture(out)
            proposal['contact_mode']='loaded-tips';event=dict(normal_target_n=8.)
            task.args.top_drag_force_aggregation='mean'
            task.args.top_drag_contact_load_feedforward=True
            with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',side_effect=[
                    self.state(0.),self.state(0.),self.state(.04)]), \
                    patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase',side_effect=[
                        level,dict(reason='completed')]) as execute, \
                    patch('isaaclab_pipeline.grasp_top_drag.rebase_two_tip_drag',
                        return_value=(SimpleNamespace(success=True,status='CHECKED'),np.zeros(3),{})), \
                    patch('isaaclab_pipeline.grasp_contact_feedforward.capture_contact_load',
                        return_value=dict(wrench_robot=np.arange(6,dtype=float))) as capture:
                execute_leveled_contact_drag(task,proposal,dict(name='parcel'),Mock(),event)
            for call in execute.call_args_list:
                self.assertEqual(call.kwargs['normal_force_target_n'],8.)
                self.assertEqual(call.kwargs['normal_force_aggregation'],'mean')
                self.assertTrue(call.kwargs['reserve_gravity_effort'])
                np.testing.assert_array_equal(call.kwargs['captured_contact_wrench_robot'],np.arange(6))
            self.assertEqual(capture.call_count,2)
            self.assertEqual(event['execution']['reason'],'completed')

    def state(self,advance):
        return dict(joints=np.zeros(6),center=np.asarray([advance,0.,0.]),
            feedback=dict(normal_force_normal_robot=np.asarray([0.,0.,1.])))

    def fixture(self,directory):
        task=SimpleNamespace(cycle_dir=Path(directory),args=SimpleNamespace(top_drag_force_aggregation='maximum'))
        proposal=dict(direction_robot=np.asarray([1.,0.,0.]),requested_object_shift_m=.04,
            contact_normal_robot=np.asarray([0.,0.,1.]),allowed_contact_links=['pad'])
        level=dict(reason='two_tip_contact_acquired',executed=True,observed_target_contact=True,
            two_tip_acquisition=dict(ready=True),source_path_progress_s=0.,final_target_preserved=True)
        return task,proposal,level

    def test_loss_reacquires_and_rebases_remaining_stroke_without_extending_goal(self):
        with tempfile.TemporaryDirectory() as out:
            task,proposal,level=self.fixture(out);event={};root=task.cycle_dir
            with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',side_effect=[
                    self.state(0.),self.state(0.),self.state(.01),self.state(.01),self.state(.01),self.state(.04)]), \
                    patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase',side_effect=[level,
                        dict(reason='two_tip_contact_lost'),level,dict(reason='completed')]) as execute, \
                    patch('isaaclab_pipeline.grasp_top_drag.rebase_two_tip_drag',
                        return_value=(SimpleNamespace(success=True,status='CHECKED'),np.zeros(3),{})) as rebase:
                execute_leveled_contact_drag(task,proposal,dict(name='parcel'),Mock(),event)
            self.assertEqual([call.args[1] for call in execute.call_args_list],['level','drag','level','drag'])
            for call in rebase.call_args_list:
                np.testing.assert_allclose(call.kwargs['goal_contact_center'],[.04,0.,0.])
            self.assertEqual(event['execution']['reason'],'completed')
            self.assertAlmostEqual(event['outward_tool_travel_m'],.04)
            self.assertEqual(len(event['contact_cycles']),2)
            self.assertEqual(task.cycle_dir,root)

    def test_repeated_no_progress_stops_instead_of_claiming_completion(self):
        with tempfile.TemporaryDirectory() as out:
            task,proposal,level=self.fixture(out);event={}
            with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',return_value=self.state(0.)), \
                    patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase',
                        side_effect=[level,dict(reason='two_tip_contact_lost')]*3), \
                    patch('isaaclab_pipeline.grasp_top_drag.rebase_two_tip_drag',
                        return_value=(SimpleNamespace(success=True,status='CHECKED'),np.zeros(3),{})):
                execute_leveled_contact_drag(task,proposal,dict(name='parcel'),Mock(),event)
            self.assertEqual(event['execution']['reason'],'two_tip_recontact_no_progress')
            self.assertEqual(len(event['contact_cycles']),3)

    def test_contact_failure_or_exception_never_starts_tangent_motion(self):
        with tempfile.TemporaryDirectory() as out:
            task,proposal,_=self.fixture(out);event={};root=task.cycle_dir
            with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',return_value=self.state(0.)), \
                    patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase',
                        return_value=dict(reason='normal_tilt_offset_guard')) as execute, \
                    patch('isaaclab_pipeline.grasp_top_drag.rebase_two_tip_drag') as rebase:
                execute_leveled_contact_drag(task,proposal,dict(name='parcel'),Mock(),event)
            self.assertEqual(execute.call_count,1);rebase.assert_not_called()
            self.assertEqual(event['execution']['reason'],'normal_tilt_offset_guard')
            with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',side_effect=RuntimeError('native')):
                with self.assertRaises(RuntimeError):
                    execute_leveled_contact_drag(task,proposal,dict(name='parcel'),Mock(),event)
            self.assertEqual(task.cycle_dir,root)
            self.assertEqual(event['execution']['reason'],'two_tip_contact_exception')
