import json
from pathlib import Path
from types import SimpleNamespace,MethodType
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class LoadedPreflightContract(unittest.TestCase):
    def test_invalid_forecast_cannot_start_physical_approach(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'loaded_transfer_preflight.json'
            report=dict(passed=True,checked_before_physical_grip=True,target='parcel',start_joints_rad=0.)
            path.write_text(json.dumps(report))
            task=SimpleNamespace(execute=Mock(side_effect=AssertionError('No invalid forecast execution')))
            choice=dict(loaded_transfer_preflight=str(path),target=dict(name='parcel'),
                contact=SimpleNamespace(positions=np.zeros((2,6))))
            with self.assertRaisesRegex(RuntimeError,'no matching complete'):
                GraspSortingTask.pick(task,choice)
            task.execute.assert_not_called()

    def task(self,directory):
        contact=np.zeros(6);end=np.full(6,.1)
        lift=SimpleNamespace(success=True,status='checked_lift',positions=np.stack([contact,end]),
            prepared_dynamics=object())
        transport=SimpleNamespace(success=True,status='checked_transport',
            positions=np.stack([end,np.full(6,.2)]),prepared_dynamics=object())
        def tcp(names,q):
            return [0.,0.,float(np.asarray(q)[0])],[1.,0.,0.,0.]
        def lift_search(*args,**kwargs):
            if kwargs.get('continuation') is not None:
                kwargs['continuation'](lift)
            return lift
        task=SimpleNamespace(attached=None,drive_ids=[0],
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.02]]))),
            jaw_gaps=[.128,0.],jaw_angles=[0.,.7],hand=SimpleNamespace(set_angle=Mock()),
            planner=SimpleNamespace(attach_object=Mock(return_value=True),detach_object=Mock(),
                enable_obstacle=Mock(),tcp_pose=tcp,check_attached_transfer=Mock(return_value=dict(passed=True))),
            lift_path=Mock(side_effect=lift_search),transport_path=Mock(return_value=transport),
            contact_links=('pad',),cycle_dir=Path(directory),
            execute=Mock(side_effect=AssertionError('Preflight must not execute the robot')))
        task.plan_loaded_transfer=MethodType(GraspSortingTask.plan_loaded_transfer,task)
        return task

    def target(self):
        return dict(name='parcel_05',index=5,center=[.1,.2,.3],quaternion_wxyz=[1.,0.,0.,0.])

    def test_future_transport_starts_at_lift_end_with_same_relative_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory);parameters=dict(predicted=True)
            physical=task.robot.data.joint_pos.clone()
            passed,status=GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,parameters)
            self.assertTrue(passed)
            kwargs=task.transport_path.call_args.kwargs
            np.testing.assert_allclose(kwargs['start'],np.full(6,.1))
            future_tool,future_object,relative=kwargs['carried']
            np.testing.assert_allclose(future_object,future_tool@relative)
            np.testing.assert_allclose(future_object[:3,3],[.1,.2,.4])
            self.assertIs(kwargs['parameters'],parameters)
            self.assertEqual(kwargs['label_prefix'],'preflight_')
            self.assertIsNone(task.attached)
            torch.testing.assert_close(task.robot.data.joint_pos,physical)
            task.execute.assert_not_called()
            task.planner.detach_object.assert_called_once()
            task.planner.enable_obstacle.assert_called_once_with('parcel_05',True)
            self.assertAlmostEqual(task.hand.set_angle.call_args.args[0],.02,places=6)
            report=json.loads((Path(directory)/'loaded_transfer_preflight.json').read_text())
            self.assertTrue(report['passed'] and report['prediction_only'] and report['transport_checked'])
            with np.load(report['source_paths'],allow_pickle=False) as paths:
                np.testing.assert_array_equal(paths['lift_positions'][-1],paths['transport_positions'][0])

    def test_no_loaded_route_is_rejected_without_physical_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory)
            task.transport_path.return_value=SimpleNamespace(success=False,status='NO_CONTINUOUS_LOADED_ROUTE')
            passed,status=GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{})
            self.assertFalse(passed);self.assertEqual(status,'NO_CERTIFIED_LIFT_TRANSPORT_PAIR')
            task.execute.assert_not_called()
            self.assertIsNone(task.attached)
            self.assertFalse((Path(directory)/'loaded_transfer_preflight.npz').exists())
            report=json.loads((Path(directory)/'loaded_transfer_preflight.json').read_text())
            self.assertFalse(report['passed']);self.assertTrue(report['transport_checked'])
            self.assertEqual(report['continuation_attempts'][0]['transport_status'],'NO_CONTINUOUS_LOADED_ROUTE')

    def test_unretimed_geometry_is_not_a_certified_full_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory)
            task.transport_path.return_value.prepared_dynamics=None
            passed,status=GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{})
            self.assertFalse(passed);self.assertEqual(status,'NO_CERTIFIED_LIFT_TRANSPORT_PAIR')

    def test_attach_failure_and_solver_exception_restore_virtual_hand_and_target(self):
        for fault in ('attach','solver'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as directory:
                task=self.task(directory)
                if fault=='attach':
                    task.planner.attach_object.return_value=False
                    self.assertFalse(GraspSortingTask.preflight_loaded_transfer(
                        task,np.zeros(6),self.target(),.08,{})[0])
                    task.lift_path.assert_not_called()
                else:
                    task.lift_path.side_effect=RuntimeError('worker/schema fault')
                    with self.assertRaisesRegex(RuntimeError,'worker/schema fault'):
                        GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{})
                task.planner.detach_object.assert_called_once()
                task.planner.enable_obstacle.assert_called_once_with('parcel_05',True)
                self.assertAlmostEqual(task.hand.set_angle.call_args.args[0],.02,places=6)
                task.transport_path.assert_not_called()
                task.execute.assert_not_called()

    def test_explicit_transport_does_not_read_live_arm_state_or_payload_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            start=np.full(6,.1);parameters={'future_payload':True};carried=(np.eye(4),)*3
            plan=SimpleNamespace(success=True,positions=np.stack([start,np.full(6,.2)]))
            goals=Mock(return_value=[dict(joint_positions=np.full(6,.2))])
            timed=Mock(return_value=True)
            task=SimpleNamespace(q=Mock(side_effect=AssertionError('No live q in predicted transport')),
                release_goals=goals,prepare_plan_timing=timed,cycle_dir=Path(directory),
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=Mock(return_value=[plan]),
                    check_attached_transfer_batch=Mock(return_value=[dict(passed=True)])))
            result=GraspSortingTask.transport_path(task,self.target(),start=start,carried=carried,
                parameters=parameters,hand_angle=.3,label_prefix='predicted_')
            self.assertIs(result,plan)
            self.assertIs(goals.call_args.kwargs['carried'],carried)
            self.assertIs(goals.call_args.kwargs['parameters'],parameters)
            np.testing.assert_array_equal(task.planner.plan_fixed_goal_options_interpolated.call_args.args[1],start)
            self.assertIs(timed.call_args.kwargs['parameters'],parameters)
            task.q.assert_not_called()

    def test_fast_transport_defers_slow_search_without_claiming_infeasibility(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory),
                release_goals=Mock(return_value=[dict(joint_positions=np.ones(6))]),
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=Mock(return_value=[]),
                    plan_joint_positions=Mock(side_effect=AssertionError('No trajopt in fast tier'))))
            with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',
                    side_effect=AssertionError('Graph is retained for complete tier')):
                result=GraspSortingTask.transport_path(task,self.target(),start=np.zeros(6),
                    parameters={},allow_trajopt=False)
            self.assertFalse(result.success)
            self.assertEqual(result.status,'DEFERRED_LOADED_TRANSPORT_FALLBACK')
            task.planner.plan_joint_positions.assert_not_called()

    def test_deferred_transport_resumes_exact_goals_without_repeating_ik_or_interpolation(self):
        with tempfile.TemporaryDirectory() as directory:
            graph=SimpleNamespace(success=True,status='checked_graph',
                positions=np.stack([np.zeros(6),np.ones(6)]))
            task=SimpleNamespace(cycle_dir=Path(directory),
                release_goals=Mock(return_value=[dict(joint_positions=np.ones(6))]),
                prepare_plan_timing=Mock(return_value=True),
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=Mock(return_value=[]),
                    plan_joint_positions=Mock(return_value=SimpleNamespace(success=False,status='trajopt_failed')),
                    check_attached_transfer=Mock(return_value=dict(passed=True))))
            with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',return_value=graph) as fallback:
                deferred=GraspSortingTask.transport_path(task,self.target(),start=np.zeros(6),
                    parameters={},allow_trajopt=False)
                fallback.assert_not_called()
                selected=deferred.resume_loaded_search()
            self.assertIs(selected,graph)
            task.release_goals.assert_called_once()
            task.planner.plan_fixed_goal_options_interpolated.assert_called_once()
            task.planner.check_attached_transfer.assert_called_once()
            task.prepare_plan_timing.assert_called_once()
            fallback.assert_called_once()

    def test_empty_release_pool_resume_remains_failure_without_new_search(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory),release_goals=Mock(return_value=[]),
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=Mock()))
            deferred=GraspSortingTask.transport_path(task,self.target(),start=np.zeros(6),
                parameters={},allow_trajopt=False)
            result=deferred.resume_loaded_search()
            self.assertFalse(result.success)
            self.assertEqual(result.status,'NO_CONTINUOUS_LOADED_ROUTE')
            task.release_goals.assert_called_once()
            task.planner.plan_fixed_goal_options_interpolated.assert_not_called()

    def test_complete_transport_trajopt_first_still_needs_payload_proof_and_certified_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            graph=SimpleNamespace(success=True,status='checked_graph',
                positions=np.stack([np.zeros(6),np.ones(6)]))
            task=SimpleNamespace(cycle_dir=Path(directory),
                release_goals=Mock(return_value=[dict(joint_positions=np.ones(6))]),
                prepare_plan_timing=Mock(return_value=True),
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=Mock(return_value=[]),
                    plan_joint_positions=Mock(return_value=graph),
                    check_attached_transfer=Mock(return_value=dict(passed=True))))
            with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',return_value=graph) as prm:
                selected=GraspSortingTask.transport_path(task,self.target(),start=np.zeros(6),parameters={})
                self.assertIs(selected,graph)
                task.planner.plan_joint_positions.assert_called_once()
                self.assertFalse(task.planner.plan_joint_positions.call_args.kwargs['enable_graph'])
                prm.assert_not_called()
                task.prepare_plan_timing.assert_called_once()
                task.planner.check_attached_transfer.return_value=dict(passed=False,reason='payload_obb_collision')
                task.prepare_plan_timing.reset_mock()
                selected=GraspSortingTask.transport_path(task,self.target(),start=np.zeros(6),parameters={})
                self.assertFalse(selected.success)
                self.assertEqual(task.planner.plan_joint_positions.call_count,2)
                prm.assert_called_once()
                task.prepare_plan_timing.assert_not_called()

    def test_first_lift_tier_controls_transport_fallback_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory)
            GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{},first_lift_only=True)
            self.assertFalse(task.transport_path.call_args.kwargs['allow_trajopt'])
            GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{},first_lift_only=False)
            self.assertFalse(task.transport_path.call_args.kwargs['allow_trajopt'])

    def test_configured_lift_distance_is_shared_by_prediction_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task(directory);task.args=SimpleNamespace(lift_rise_m=.22)
            passed,_=GraspSortingTask.preflight_loaded_transfer(task,np.zeros(6),self.target(),.08,{})
            self.assertTrue(passed)
            self.assertEqual(task.lift_path.call_args.kwargs['rise_m'],.22)
            GraspSortingTask.plan_loaded_transfer(task,self.target(),start=np.zeros(6),
                tool=np.eye(4),obj=np.eye(4),parameters={},hand_angle=.3,rise_m=.18)
            self.assertEqual(task.lift_path.call_args.kwargs['rise_m'],.18)
            for value in (0.,-.1,float('nan'),float('inf')):
                with self.assertRaises(ValueError):
                    GraspSortingTask.plan_loaded_transfer(task,self.target(),rise_m=value)
    def test_selector_rejects_no_route_before_returning_a_physical_grasp(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);poses=np.eye(4)[None]
            np.savez(root/'predictions.npz',poses_robot_m=poses,poses_camera_m=poses,scores=[.9])
            np.savez(root/'observed_instances.npz',masks=np.ones((1,1,1),dtype=bool),
                target_mask_index=0,pixels=np.zeros((12,2),dtype=int),
                points_robot_m=np.tile([0.,0.,.195],(12,1)))
            box=dict(index=0,name='parcel',center=[0.,0.,.195],dimensions=[.1]*3)
            plan=SimpleNamespace(success=True,status='clear',positions=np.stack([np.zeros(6),np.full(6,.01)]))
            planner=SimpleNamespace(check_state=lambda *args:(True,'clear'),
                analytic_batch_goal_candidates=lambda names,q,pre,quats:
                    [[dict(joint_positions=np.zeros(6))] for _ in pre],
                check_states=lambda names,values:[True]*len(values),
                plan_cartesian_line_interpolated=lambda *args,**kwargs:plan,
                enable_obstacle=Mock())
            task=SimpleNamespace(args=SimpleNamespace(max_grasp_width=.12,grasp_ranking='stability'),
                finished=set(),deferred=set(),failed_poses=[],sync_world=lambda:[box],boxes=lambda:[box],
                frame=lambda:np.eye(4),q=lambda:np.zeros(6),cycle_dir=root,planner=planner,hand_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                jaw_angles=[],jaw_gaps=[],pad_z_centers=[],pad_half_extents=[],
                closing_sweep_clear=lambda *args:(True,[]),predicted_grasp_timing=lambda *args:{},
                screen_predicted_payload=Mock(return_value=dict(passed=True)),
                dynamics=SimpleNamespace(static_reports=lambda *args:[dict(passed=True)]),
                preflight_loaded_transfer=Mock(return_value=(False,'NO_CONTINUOUS_LOADED_ROUTE')),
                joint_path=Mock(return_value=plan))
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',
                    return_value=dict(observed_width_m=.08,closing_span_m=[-.04,.04])),\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                selected=GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0)))
                self.assertIsNone(selected)
                self.assertTrue(all(not call.kwargs['first_lift_only']
                    for call in task.preflight_loaded_transfer.call_args_list))
                task.preflight_loaded_transfer.reset_mock()
                task.args.loaded_pair_search='tiered'
                task.preflight_loaded_transfer.side_effect=lambda *args,**kwargs:(False,
                    'DEFERRED_ALTERNATE_LIFT_SEARCH' if kwargs['first_lift_only'] else 'NO_CERTIFIED_LIFT_TRANSPORT_PAIR')
                selected=GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0)))
            self.assertIsNone(selected)
            task.preflight_loaded_transfer.assert_called()
            scopes=[call.kwargs['first_lift_only'] for call in task.preflight_loaded_transfer.call_args_list]
            self.assertIn(False,scopes)
            first_complete=scopes.index(False)
            self.assertTrue(all(scopes[:first_complete]))
            self.assertFalse(any(scopes[first_complete:]))
            self.assertEqual(len(scopes),2*first_complete)
            task.joint_path.assert_called()
            rows=json.loads((root/'candidate_plans_rank_0.json').read_text())
            checks=[row for row in rows if row['stage']=='loaded_transfer_preflight']
            self.assertTrue(checks)
            self.assertTrue(all(not row['passed'] for row in checks))
            task.joint_path.reset_mock()
            task.joint_path.return_value=SimpleNamespace(success=False,status='NEEDS_GRAPH')
            task.preflight_loaded_transfer.reset_mock()
            task.preflight_loaded_transfer.side_effect=None
            task.preflight_loaded_transfer.return_value=(False,'NO_LOADED_ROUTE')
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',
                    return_value=dict(observed_width_m=.08,closing_span_m=[-.04,.04])),\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                self.assertIsNone(GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0))))
            self.assertTrue(task.joint_path.call_args_list)
            self.assertTrue(any(call.kwargs.get('allow_trajopt',True)
                for call in task.joint_path.call_args_list))
            task.preflight_loaded_transfer.assert_not_called()
            task.preflight_loaded_transfer.reset_mock()
            task.preflight_loaded_transfer.side_effect=None
            task.preflight_loaded_transfer.return_value=(True,'LOADED_ROUTE_CHECKED')
            task.joint_path.return_value=SimpleNamespace(success=False,status='APPROACH_BLOCKED')
            task.args.grasp_ik_batch_size=1
            task.args.defer_pregrasp_trajopt=True
            planner.analytic_batch_goal_candidates=Mock(wraps=planner.analytic_batch_goal_candidates)
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',
                    return_value=dict(observed_width_m=.08,closing_span_m=[-.04,.04])),\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                self.assertIsNone(GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0))))
            task.preflight_loaded_transfer.assert_not_called()
            approach_scopes=[call.kwargs.get('allow_trajopt',True)
                for call in task.joint_path.call_args_list]
            self.assertIn(False,approach_scopes)
            self.assertIn(True,approach_scopes)
            self.assertEqual(planner.analytic_batch_goal_candidates.call_count,12)
            self.assertTrue(all(len(call.args[2])==1
                for call in planner.analytic_batch_goal_candidates.call_args_list))
            bound=json.loads((root/f'planning_world_{root.name}.json').read_text())
            self.assertEqual(bound['perception_predictions'],str((root/'predictions.npz').resolve()))
            self.assertEqual(bound['selected_instance_rank'],0)
            task.screen_predicted_payload.return_value=dict(passed=False,reason='palm_collision')
            task.joint_path.reset_mock();task.preflight_loaded_transfer.reset_mock()
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',
                    return_value=dict(observed_width_m=.08,closing_span_m=[-.04,.04])),\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                self.assertIsNone(GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0))))
            task.joint_path.assert_not_called()
            task.preflight_loaded_transfer.assert_not_called()


if __name__=='__main__':
    unittest.main()
