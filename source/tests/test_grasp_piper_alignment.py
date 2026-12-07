from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import json
import tempfile
import threading
import unittest

import numpy as np
import torch

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_piper_planning import (configure_planner,LoadedToolAdapter,
    compile_loaded_route,reachable_original_ids,split_preparation,store_preflight,admit_closing_pairs,concatenate)
from isaaclab_pipeline.grasp_route_reuse import load_selected_route
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class PiperPlanningAlignmentTests(unittest.TestCase):
    def test_uses_physical_time_branch_ranking_and_existing_proof_caches(self):
        planner=SimpleNamespace();configure_planner(planner)
        np.testing.assert_array_equal(planner.motion_reference_speed_limits,np.full(6,5.))
        np.testing.assert_array_equal(planner.motion_reference_acceleration_limits,np.full(6,5.))
        self.assertTrue(planner.reuse_loaded_collision_proofs)
        self.assertTrue(planner.reuse_unloaded_collision_proofs)

    def test_endpoint_screen_is_pipers_shared_screen_without_pose_change(self):
        poses=np.tile(np.eye(4),(3,1,1));poses[:,0,3]=[.1,.2,.3]
        original=poses.copy()
        with patch('isaaclab_pipeline.grasp_piper_planning.reachable_candidate_ids',return_value={0,2}) as shared:
            self.assertEqual(reachable_original_ids(poses,np.zeros(6)),{0,2})
        candidates=shared.call_args.args[0]
        self.assertEqual(len(candidates),3)
        np.testing.assert_array_equal(candidates[0].tcp_contact_m,poses[0,:3,3])
        np.testing.assert_array_equal(candidates[0].pregrasp_m,poses[0,:3,3]-.015*poses[0,:3,2])
        np.testing.assert_array_equal(poses,original)

    def test_tool_adapter_changes_contact_links_only(self):
        planner=SimpleNamespace(plan_contact_escape_interpolated=Mock(),check_attached_transfer=Mock())
        adapter=LoadedToolAdapter(planner,('pad_left','pad_right'))
        adapter.plan_contact_escape_interpolated('names','q','p','r',target_name='parcel')
        adapter.check_attached_transfer('names','curve','parcel')
        self.assertEqual(planner.check_attached_transfer.call_args.kwargs,
            dict(contact_link_names=('pad_left','pad_right')))
        self.assertEqual(planner.plan_contact_escape_interpolated.call_args.kwargs,
            dict(target_name='parcel',contact_link_names=('pad_left','pad_right')))

    def preparation(self):
        values=np.arange(30,dtype=float).reshape(5,6)*.01
        lift=PlannedTrajectory(True,'lift',PIPER_ARM_JOINT_NAMES,positions=values[:3],selected_goal=values[2])
        chain=PlannedTrajectory(True,'blended',PIPER_ARM_JOINT_NAMES,positions=values,selected_goal=values[-1])
        return dict(success=True,trajectory=lift,drop_plan_result=dict(optimized_loaded_chain=chain),
            extraction_attempts=[dict(success=True)],joint_space_queries=0)

    def test_shared_complete_source_is_saved_without_unblending_or_separate_time_laws(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory));result=self.preparation()
            plan=split_preparation(result);target=dict(name='parcel',index=0);report={}
            store_preflight(task,target,plan.positions[0],np.eye(4),.3,plan,report)
            (Path(directory)/'loaded_transfer_preflight.json').write_text(json.dumps(report,
                default=lambda value:value.tolist()))
            choice=dict(target=target,contact=SimpleNamespace(positions=plan.positions[:1]),
                loaded_transfer_preflight=str(Path(directory)/'loaded_transfer_preflight.json'))
            values,boundary,_=load_selected_route(choice,PIPER_ARM_JOINT_NAMES)
            np.testing.assert_array_equal(values,result['drop_plan_result']['optimized_loaded_chain'].positions)
            self.assertEqual(boundary,2)
            self.assertTrue(report['timing_deferred_to_actual_payload'])

    def test_compiler_calls_shared_route_and_restores_world_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            checker=SimpleNamespace(_cube_tensor_list=[None,None,[torch.tensor([True,False])]],
                _env_obbs_names=[['support','parcel']])
            planner=SimpleNamespace(motion_gen=SimpleNamespace(world_collision=checker),set_obstacle_states=Mock())
            task=SimpleNamespace(args=SimpleNamespace(lift_rise_m=.12),planner=planner,
                frame=lambda:np.eye(4),cycle_dir=Path(directory),contact_links=('pad',))
            with patch('isaaclab_pipeline.grasp_piper_planning.release_options',return_value=([],[[1.,0.,0.,0.]])),patch(
                    'isaaclab_pipeline.grasp_piper_planning.preflight_loaded_route',
                    return_value=dict(success=False,status='blocked',extraction_attempts=[],joint_space_queries=0)) as shared:
                result=compile_loaded_route(task,dict(index=0,name='parcel'),start=np.zeros(6),
                    tool=np.eye(4),obj=np.eye(4),hand_angle=.3,first_lift_only=True)
            self.assertFalse(result.success)
            self.assertFalse(shared.call_args.kwargs['allow_repair'])
            self.assertTrue(shared.call_args.kwargs['defer_timing'])
            self.assertTrue(shared.call_args.kwargs['preserve_release_poses'])
            planner.set_obstacle_states.assert_called_once_with([('support',True),('parcel',False)])

    def test_unfinished_valid_background_is_not_cancelled_at_release(self):
        with tempfile.TemporaryDirectory() as directory:
            future=Future();cancel=threading.Event()
            pending=dict(cycle=1,planning_future=future,planning_cancel=cancel)
            task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper'),ready_next_planning=pending,
                cycle_dir=Path(directory))
            self.assertIsNone(GraspSortingTask.adopt_next_planning(task,1,0))
            self.assertFalse(cancel.is_set());self.assertFalse(future.cancelled())
            self.assertIs(task.ready_next_planning,pending)

    def test_ready_initial_hint_is_adopted_without_waiting_for_refinement_or_replanning(self):
        from tests.test_grasp_lookahead import DetachedLookaheadTests
        with tempfile.TemporaryDirectory() as directory:
            task,result=DetachedLookaheadTests().adoption_task(directory)
            task.args=SimpleNamespace(planning_backend='piper')
            initial=Future();initial.set_result(result);refinement=Future();cancel=threading.Event()
            task.ready_next_planning=dict(cycle=1,planning_future=refinement,
                initial_plan_future=initial,planning_cancel=cancel)
            with patch('isaaclab_pipeline.grasp_piper_planning.revalidate_preflight',return_value=(True,'cached')) as reuse:
                choice=GraspSortingTask.adopt_next_planning(task,1,0)
            self.assertIsNotNone(choice);self.assertTrue(cancel.is_set())
            self.assertFalse(refinement.done());reuse.assert_called_once()
            task.preflight_loaded_transfer.assert_not_called()

    def test_piper_unloaded_fallback_uses_fixed_endpoint_curobo_not_custom_prm(self):
        blocked=PlannedTrajectory(False,'blocked',PIPER_ARM_JOINT_NAMES)
        checked=PlannedTrajectory(True,'checked',PIPER_ARM_JOINT_NAMES,positions=np.zeros((2,6)))
        planner=SimpleNamespace(tcp_pose=Mock(return_value=([0.,0.,0.],[1.,0.,0.,0.])),
            plan_pose_interpolated=Mock(return_value=blocked),plan_joint_positions=Mock(return_value=checked))
        task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper'),planner=planner)
        with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path') as prm:
            self.assertIs(GraspSortingTask.joint_path(task,np.zeros(6),np.ones(6)),checked)
        prm.assert_not_called()
        self.assertEqual(planner.plan_joint_positions.call_args.kwargs,
            dict(max_attempts=1,timeout=.2,enable_graph=False))

    def test_shared_backend_is_cli_default_and_single_curve_execution_stays_shared(self):
        import ast
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'isaaclab_pipeline/run_grasp_sort.py').read_text())
        call=next(node for node in ast.walk(tree) if isinstance(node,ast.Call) and node.args and
            isinstance(node.args[0],ast.Constant) and node.args[0].value=='--planning-backend')
        self.assertEqual(next(entry.value.value for entry in call.keywords if entry.arg=='default'),'piper')

    def test_initial_checked_result_is_published_before_optional_refinement(self):
        from isaaclab_pipeline.grasp_lookahead import plan_next_snapshot
        resources=Future();resources.set_result(SimpleNamespace(planner=SimpleNamespace(
            detach_object=Mock(),check_state=Mock(return_value=(True,None))),hand=object(),dynamics=object()))
        perception=Future();perception.set_result(dict(metadata=dict(distinct_instance_count=1)))
        initial=Future();pending=dict(future=perception,initial_plan_future=initial,
            request=dict(workspace_bounds_robot_m={}))
        choice=dict(candidate=7,pregrasp=SimpleNamespace(positions=np.zeros((2,6))),
            contact=SimpleNamespace(positions=np.zeros((2,6))),loaded_transfer_preflight='initial.json')
        def refine(snapshot,selected):
            self.assertTrue(initial.done())
            self.assertEqual(initial.result()['choice']['loaded_transfer_preflight'],'initial.json')
            return dict(selected,loaded_transfer_preflight='refined.json')
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper',piper_refine_precommit=True),planning_cancel=threading.Event(),
                configure_pad_refiner=Mock(),sync_world=Mock(),q=lambda:np.zeros(6),frame=lambda:np.eye(4),
                boxes=lambda:[],select=Mock(return_value=choice),cycle_dir=Path(directory))
            with patch('isaaclab_pipeline.grasp_piper_planning.refine_ready_choice',side_effect=refine):
                final=plan_next_snapshot(resources,task,pending,None,None)
        self.assertEqual(final['choice']['loaded_transfer_preflight'],'refined.json')
        self.assertEqual(initial.result()['choice']['loaded_transfer_preflight'],'initial.json')

    def test_default_source_path_never_launches_experimental_precommit_refinement(self):
        from isaaclab_pipeline.grasp_lookahead import plan_next_snapshot
        resources=Future();resources.set_result(SimpleNamespace(planner=SimpleNamespace(
            detach_object=Mock(),check_state=Mock(return_value=(True,None))),hand=object(),dynamics=object()))
        perception=Future();perception.set_result(dict(metadata=dict(distinct_instance_count=1)))
        choice=dict(candidate=7,pregrasp=SimpleNamespace(positions=np.zeros((2,6))),
            contact=SimpleNamespace(positions=np.zeros((2,6))))
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper'),planning_cancel=threading.Event(),
                configure_pad_refiner=Mock(),sync_world=Mock(),q=lambda:np.zeros(6),frame=lambda:np.eye(4),
                boxes=lambda:[],select=Mock(return_value=choice),cycle_dir=Path(directory))
            with patch('isaaclab_pipeline.grasp_piper_planning.refine_ready_choice',
                    side_effect=AssertionError('Piper disables this optional pass by default')) as refine:
                result=plan_next_snapshot(resources,task,dict(future=perception,
                    request=dict(workspace_bounds_robot_m={})),None,None)
            refine.assert_not_called()
            self.assertIs(result['choice'],choice)

    def test_closing_collisions_do_not_consume_top_five_admission_slots(self):
        contact=PlannedTrajectory(True,'checked',PIPER_ARM_JOINT_NAMES,
            positions=np.stack((np.zeros(6),np.full(6,.01))))
        task=SimpleNamespace(planner=SimpleNamespace(plan_cartesian_line_interpolated=Mock(return_value=contact),
            check_states=lambda names,rows:[True]*len(rows)),
            closing_sweep_clear=Mock(side_effect=[(False,[])]*5+[(True,[])]*5))
        expanded=[(i,np.eye(4)) for i in range(12)]
        pairs=[dict(success=True,pair_candidates=[dict(joint_positions=np.zeros(6))]) for _ in expanded]
        keep,checked=admit_closing_pairs(task,expanded,pairs,[],'parcel')
        self.assertEqual(keep,[5,6,7,8,9])
        self.assertEqual(task.closing_sweep_clear.call_count,10)
        self.assertTrue(all('_checked_contact_plan' in row['pair_candidates'][0] for row in checked))

    def test_shared_concatenation_retains_selected_endpoint_required_by_bent_route(self):
        first=PlannedTrajectory(True,'first',PIPER_ARM_JOINT_NAMES,
            positions=np.stack((np.zeros(6),np.full(6,.1))))
        second=PlannedTrajectory(True,'last',PIPER_ARM_JOINT_NAMES,
            positions=np.stack((np.full(6,.1),np.full(6,.2))))
        joined=concatenate('shared',first,second)
        np.testing.assert_array_equal(joined.selected_goal,second.positions[-1])
        self.assertEqual(joined.status,'shared')

    def test_each_release_rotation_retains_the_requested_payload_center(self):
        from isaaclab_pipeline.grasp_piper_planning import release_options
        from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
        task=SimpleNamespace(frame=lambda:np.eye(4),assets=[SimpleNamespace(dimensions_m=[.1,.12,.08])])
        local=np.eye(4);local[:3,3]=[.06,.02,.11]
        centers=[np.array([.34,0.,.4])]
        with patch('isaaclab_pipeline.grasp_piper_planning.release_centers_world',return_value=centers):
            options,_=release_options(task,np.eye(4),local,0)
        self.assertEqual(len(options),21)
        for option in options:
            actual=option['release_position']+quat_wxyz_to_matrix(option['drop_quaternion_wxyz'])@local[:3,3]
            np.testing.assert_allclose(actual,centers[0],atol=1e-12)

    def test_frozen_release_ik_reuse_recomputes_branch_ranking_for_the_new_start(self):
        query=Mock(return_value=[[dict(joint_positions=[1.],limit_penalty=0.),
            dict(joint_positions=[-1.],limit_penalty=0.)]])
        planner=SimpleNamespace(joint_limits={'j':(-2.,2.)},analytic_batch_goal_candidates=query)
        adapter=LoadedToolAdapter(planner,(),cache_release_ik=True)
        args=(['j'],np.array([.8]),[[0.,0.,0.]],[[1.,0.,0.,0.]])
        first=adapter.analytic_batch_goal_candidates(*args)
        last=adapter.analytic_batch_goal_candidates(args[0],np.array([-.8]),*args[2:])
        self.assertEqual(first[0][0]['joint_positions'],[1.])
        self.assertEqual(last[0][0]['joint_positions'],[-1.])
        query.assert_called_once();self.assertEqual(adapter.release_ik_stats['cache_hits'],1)
        # Another planning query has another frozen-world scope, never this cache.
        LoadedToolAdapter(planner,(),cache_release_ik=True).analytic_batch_goal_candidates(*args)
        self.assertEqual(query.call_count,2)

    def test_wide_periodic_joint_range_does_not_reuse_seed_dependent_equivalents(self):
        query=Mock(return_value=[[]])
        planner=SimpleNamespace(joint_limits={'j':(-4.,4.)},analytic_batch_goal_candidates=query)
        adapter=LoadedToolAdapter(planner,(),cache_release_ik=True)
        args=(['j'],np.array([0.]),[[0.,0.,0.]],[[1.,0.,0.,0.]])
        adapter.analytic_batch_goal_candidates(*args);adapter.analytic_batch_goal_candidates(*args)
        self.assertEqual(query.call_count,2)

    def test_committed_foreground_choice_cancels_old_search_without_waiting(self):
        from isaaclab_pipeline.grasp_piper_planning import cancel_superseded_planning
        with tempfile.TemporaryDirectory() as directory:
            future=Future();future.set_running_or_notify_cancel();cancel=threading.Event()
            task=SimpleNamespace(cycle_dir=Path(directory),ready_next_planning=dict(
                cycle=2,planning_future=future,planning_cancel=cancel))
            cancel_superseded_planning(task,2)
            self.assertTrue(cancel.is_set());self.assertIsNone(task.ready_next_planning)
            self.assertFalse(future.done())

    def test_foreground_commit_does_not_cancel_a_newer_cycle(self):
        from isaaclab_pipeline.grasp_piper_planning import cancel_superseded_planning
        cancel=threading.Event();pending=dict(cycle=3,planning_future=Future(),planning_cancel=cancel)
        task=SimpleNamespace(ready_next_planning=pending)
        cancel_superseded_planning(task,2)
        self.assertIs(task.ready_next_planning,pending);self.assertFalse(cancel.is_set())

    def test_actual_closed_hand_reuse_calls_shared_measured_start_repair_and_times_once(self):
        from isaaclab_pipeline.grasp_piper_planning import reuse_actual_preflight
        result=self.preparation();values=result['drop_plan_result']['optimized_loaded_chain'].positions
        measured=np.full(6,.003)
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(attached=0,cycle_dir=Path(directory),q=lambda:measured,
                planner=SimpleNamespace(tcp_pose=lambda *args:([.34,0.,.4],[1.,0.,0.,0.])),
                contact_links=('pad',),frame=lambda:np.eye(4),
                assets=[SimpleNamespace(dimensions_m=[.1,.1,.1])],
                carried_pose=lambda:(np.eye(4),np.eye(4),np.eye(4)),
                opening_sweep_at=Mock(return_value=dict(passed=True)),
                timing_parameters=lambda:dict(actual_payload=True),prepare_plan_timing=Mock(return_value=True))
            choice=dict(target=dict(name='parcel',index=0))
            with patch('isaaclab_pipeline.grasp_piper_planning.load_selected_route',return_value=(values,2,{})),patch(
                    'isaaclab_pipeline.grasp_piper_planning.reuse_loaded_preparation',
                    return_value=(result,dict(accepted=True))) as shared:
                chain,boundary=reuse_actual_preflight(task,choice)
            np.testing.assert_array_equal(shared.call_args.args[3],measured)
            self.assertTrue(shared.call_args.kwargs['defer_timing'])
            self.assertEqual(shared.call_args.kwargs['minimum_lift_m'],.10)
            self.assertIs(chain,result['drop_plan_result']['optimized_loaded_chain'])
            self.assertEqual(boundary,2);task.prepare_plan_timing.assert_called_once()
            self.assertEqual(task.prepare_plan_timing.call_args.kwargs['parameters'],dict(actual_payload=True))

    def test_ready_hint_can_interrupt_between_candidates_without_waiting_for_refinement(self):
        from isaaclab_pipeline.grasp_piper_planning import ready_background_choice
        initial=Future();final=Future();choice=dict(candidate=8)
        task=SimpleNamespace(ready_next_planning=dict(cycle=4,initial_plan_future=initial,planning_future=final))
        with patch.object(GraspSortingTask,'adopt_next_planning',return_value=choice) as adopt:
            self.assertIsNone(ready_background_choice(task));adopt.assert_not_called()
            initial.set_result(dict(choice=choice))
            self.assertIs(ready_background_choice(task),choice)
            adopt.assert_called_once_with(task,4,0)
        self.assertFalse(final.done())


if __name__=='__main__':unittest.main()
