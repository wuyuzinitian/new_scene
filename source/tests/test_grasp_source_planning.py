import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import tempfile

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_source_planning import (LearnedCandidate,JawCollisionAdapter,JawPiperSelection,
    jaw_approach_clearance,reachable_jaw_lift_ids)
from isaaclab_pipeline.piper_selection_runtime import PiperSelectionRuntime
from isaaclab_pipeline.piper_selection_runtime import SOURCE_ARGUMENT_DEFAULTS,SOURCE_METHOD_SHA256
from scripts.sync_piper_planning import export,SOURCE,TARGET,METHODS


class ExportedPolicyContract(unittest.TestCase):
    def test_audit_rejects_forced_precommit_even_when_all_source_hashes_match(self):
        from scripts.audit_grasp_piper_alignment import audit_planning_policy
        root=Path(__file__).resolve().parents[1]
        upstream=SOURCE.parents[1]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source_planning_policy.json'
            prediction=Path(directory)/'grasp_predictions.npz'
            values=dict(poses_camera_m=np.eye(4)[None],poses_robot_m=np.eye(4)[None],
                scores=np.array([.9]),candidate_mask_indices=np.array([0]))
            np.savez(prediction,**values,raw_candidate_indices=[0])
            np.savez(Path(directory)/'raw_grasp_predictions.npz',**values)
            (Path(directory)/'grasp_metadata.json').write_text(json.dumps(dict(
                all_instances_predicted=True,original_predictions_preserved=True,
                model_input_instances=1,distinct_instance_count=1)))
            world=dict(perception_predictions=str(prediction),all_instances_predicted=True)
            (Path(directory)/'planning_world.json').write_text(json.dumps(world))
            record=dict(implementation='PiperSelectionRuntime',source_methods=SOURCE_METHOD_SHA256,
                model_pose_or_score_modified=False,legacy_selector_used=False,
                source_argument_defaults=SOURCE_ARGUMENT_DEFAULTS,
                effective_planning_configuration=SOURCE_ARGUMENT_DEFAULTS.copy())
            path.write_text(json.dumps(record))
            self.assertFalse(audit_planning_policy(upstream,root,Path(directory))['passed'])
            cycle=Path(directory)/'cycle_0000';cycle.mkdir()
            (cycle/'selected_grasp.json').write_text(json.dumps(dict(candidate=0,
                pose=np.eye(4).tolist(),score=.9,perception_predictions=str(prediction),
                pregrasp_offset_m=.015,planning_implementation='PiperSelectionRuntime')))
            self.assertTrue(audit_planning_policy(upstream,root,Path(directory))['passed'])
            with patch('isaaclab_pipeline.grasp_source_planning.jaw_approach_clearance',return_value=.058):
                self.assertFalse(audit_planning_policy(upstream,root,Path(directory))['passed'])
            record['effective_planning_configuration']['piper_precommit_delivery']=True
            path.write_text(json.dumps(record))
            self.assertFalse(audit_planning_policy(upstream,root,Path(directory))['passed'])
            record['effective_planning_configuration']['piper_precommit_delivery']=False
            path.write_text(json.dumps(record))
            world['all_instances_predicted']=False
            (Path(directory)/'planning_world.json').write_text(json.dumps(world))
            self.assertFalse(audit_planning_policy(upstream,root,Path(directory))['passed'])

    def test_entire_planner_is_regenerated_from_protected_source(self):
        actual=TARGET.read_text();expected=export(SOURCE.read_text())
        same_ast=ast.dump(ast.parse(actual))==ast.dump(ast.parse(expected))
        self.assertEqual(actual,expected,msg=(
            'Export ASTs are identical, but ast.unparse text is interpreter-dependent. '
            'Verified: Python 3.10.12 reproduces this file exactly; Python 3.11.15 '
            'changes tuple-target parentheses and lambda whitespace. '
            'Recheck text with Python 3.10; do not regenerate the protected runtime '
            'merely to normalize formatting.' if same_ast else
            'Export ASTs differ: this is not merely ast.unparse formatting drift.'))
        self.assertEqual(set(METHODS),{name for name in vars(PiperSelectionRuntime) if not name.startswith('__')})

    def test_default_original_piper_selection_returns_the_exported_dispatch(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper',grasp_insertion_mode='original'))
        with patch('isaaclab_pipeline.grasp_source_planning.select_with_piper_source',return_value='source') as select:
            self.assertEqual(GraspSortingTask.select(task,{'input':'raw'}),'source')
        select.assert_called_once_with(task,{'input':'raw'})

    def test_no_staged_or_custom_graph_search_in_exported_policy(self):
        text=TARGET.read_text()
        self.assertNotIn('staged_grasp_approach',text)
        self.assertNotIn('graph_joint_path',text)
        tree=ast.parse(text)
        preflight=next(node for node in ast.walk(tree) if isinstance(node,ast.Call) and
            isinstance(node.func,ast.Name) and node.func.id=='preflight_loaded_route')
        keys={entry.arg for entry in preflight.keywords}
        self.assertNotIn('lift_pose_options',keys);self.assertNotIn('separated_tool_axis',keys)
        self.assertIn('preserve_release_poses',keys)

    def test_candidate_loops_and_solver_fallback_structure_match_source(self):
        source=ast.parse(SOURCE.read_text());actual=ast.parse(TARGET.read_text())
        for name in ('select_plan','_candidate_transit'):
            original=next(node for node in ast.walk(source) if isinstance(node,ast.FunctionDef) and node.name==name)
            generated=next(node for node in ast.walk(actual) if isinstance(node,ast.FunctionDef) and node.name==name)
            for kind in (ast.For,ast.While,ast.Try,ast.Break):
                self.assertEqual(sum(isinstance(node,kind) for node in ast.walk(original)),
                    sum(isinstance(node,kind) for node in ast.walk(generated)),(name,kind))

    def test_live_scheduler_decision_body_matches_protected_source(self):
        source=ast.parse(SOURCE.read_text());generated=ast.parse(TARGET.read_text())
        original=next(node for node in ast.walk(source) if isinstance(node,ast.FunctionDef) and
            node.name=='_submit_next_pick_if_ready')
        actual=next(node for node in ast.walk(generated) if isinstance(node,ast.FunctionDef) and
            node.name=='_submit_next_pick_if_ready')
        first=next(index for index,node in enumerate(original.body) if isinstance(node,ast.Assign) and
            isinstance(node.targets[0],ast.Name) and node.targets[0].id=='snapshot')
        self.assertEqual([ast.dump(node) for node in original.body[:first]],
            [ast.dump(node) for node in actual.body[:-1]])

    def test_calibrated_belt_region_changes_neither_learned_pose_nor_height(self):
        runner=JawPiperSelection.__new__(JawPiperSelection)
        frame=np.eye(4);frame[:3,3]=[.1,.2,.3]
        runner.task=SimpleNamespace(frame=lambda:frame)
        runner.args=SimpleNamespace(jaw_release_center_world_xy=(.30,-.12))
        option=dict(release_position=[0.,0.,.4],predrop_position=[0.,0.,.5])
        result=runner.tool_fixed_drop_option(option)
        np.testing.assert_allclose(result['release_position'],[.20,-.32,.4])
        np.testing.assert_allclose(result['predrop_position'],[.20,-.32,.5])
        self.assertEqual(option['release_position'],[0.,0.,.4])

    def candidate(self):
        return LearnedCandidate(7,.9,np.eye(4),'parcel',dict(name='visible'),dict(supported=True),{})

    def test_grasp_base_tcp_and_contact_point_are_distinct_without_pose_changes(self):
        candidate=self.candidate();before=candidate.pose.copy()
        np.testing.assert_array_equal(candidate.tcp_contact_m,[0,0,0])
        np.testing.assert_allclose(candidate.contact_m,[0,0,.195])
        np.testing.assert_allclose(candidate.pregrasp_m,[0,0,-.015])
        np.testing.assert_array_equal(candidate.pose,before)
        self.assertIsNone(candidate.normal_quality)

    def test_tool_lift_request_matches_actual_binding_without_changing_physical_threshold(self):
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.args=SimpleNamespace(lift_rise_m=.12)
        self.assertEqual(runner.tool_required_rigid_lift(.10),.10)
        self.assertEqual(runner.args.lift_rise_m,.12)
        self.assertEqual(runner.tool_required_rigid_lift(.15),.15)
        from isaaclab_pipeline.piper_selection_runtime import MIN_PHYSICAL_LIFT_M
        self.assertEqual(MIN_PHYSICAL_LIFT_M,.10)

    def test_jaw_standoff_matches_piper_without_changing_model_contact(self):
        task=SimpleNamespace(pad_half_extents=[.004,.015,.035],pad_z_centers=[.18,.203])
        clearance=jaw_approach_clearance(task)
        from isaaclab_pipeline.piper_selection_runtime import SCENE2_PREGRASP_OFFSET_M
        self.assertEqual(clearance,SCENE2_PREGRASP_OFFSET_M)
        self.assertAlmostEqual(clearance,.015)
        candidate=self.candidate();candidate.pregrasp_offset_m=clearance
        np.testing.assert_array_equal(candidate.tcp_contact_m,[0.,0.,0.])
        np.testing.assert_allclose(candidate.pregrasp_m,[0.,0.,-.015])
        np.testing.assert_array_equal(candidate.pose,np.eye(4))

    def test_every_source_lift_direction_honors_configured_vertical_clearance(self):
        from isaaclab_pipeline.grasp_source_planning import jaw_lift_displacement_candidates
        from isaaclab_pipeline.piper_selection_runtime import piper_short_lift_displacement_candidates
        normal=np.asarray([.6,0.,.8])
        source=piper_short_lift_displacement_candidates(normal,transport_direction=[.3,.1,0.])
        revised=jaw_lift_displacement_candidates(normal,.12,transport_direction=[.3,.1,0.])
        self.assertEqual([mode for mode,_ in revised],[mode for mode,_ in source])
        for (_,old),(_,new) in zip(source,revised):
            self.assertGreaterEqual(new[2],.12-1e-12)
            np.testing.assert_allclose(new/np.linalg.norm(new),old/np.linalg.norm(old))
            if old[2]>=.12:np.testing.assert_array_equal(new,old)
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.args=SimpleNamespace(lift_rise_m=.14)
        self.assertTrue(all(delta[2]>=.14-1e-12 for _,delta in
            runner.tool_lift_displacement_candidates(normal)))

    def test_finger_envelope_retreat_keeps_original_source_margin_and_raw_pose(self):
        task=SimpleNamespace(args=SimpleNamespace(jaw_pregrasp_mode='finger-envelope'),
            pad_half_extents=[.00375,.015,.035],pad_z_centers=[.176963,.200660])
        self.assertAlmostEqual(jaw_approach_clearance(task),.060)
        candidate=self.candidate();original=candidate.pose.copy()
        candidate.pregrasp_offset_m=jaw_approach_clearance(task)
        np.testing.assert_allclose(candidate.pregrasp_m,[0.,0.,-.06])
        np.testing.assert_array_equal(candidate.pose,original)
        task.pad_z_centers=[float('nan')]
        with self.assertRaises(ValueError):jaw_approach_clearance(task)

    def test_lift_clearance_rejects_invalid_values_without_lowering_physical_threshold(self):
        from isaaclab_pipeline.grasp_source_planning import jaw_lift_displacement_candidates
        from isaaclab_pipeline.piper_selection_runtime import MIN_PHYSICAL_LIFT_M
        for clearance in (0.,-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):jaw_lift_displacement_candidates([0,0,1],clearance)
        self.assertEqual(MIN_PHYSICAL_LIFT_M,.10)

    def test_lift_endpoint_screen_preserves_raw_poses_scores_and_batches_source_displacements(self):
        first=self.candidate();second=self.candidate();second.source_index=8
        second.pose=second.pose.copy();second.pose[0,3]=.2
        def query(positions,quaternions,reference,**kwargs):
            self.assertTrue(kwargs['return_reachability'])
            return positions[:,0]>.1
        solver=Mock(side_effect=query)
        ids=reachable_jaw_lift_ids([first,second],np.zeros(6),[.4,0.,0.],solver)
        self.assertEqual(ids,{8});solver.assert_called_once()
        self.assertEqual(first.score,.9)
        np.testing.assert_array_equal(first.pose,np.eye(4))
        self.assertEqual(reachable_jaw_lift_ids([],np.zeros(6),[0,0,0],solver),set())

    def test_lift_screen_is_not_allowed_to_drop_an_incomplete_solver_reply(self):
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            reachable_jaw_lift_ids([self.candidate()],np.zeros(6),[.4,0,0],
                Mock(return_value=[]))

    def test_jaw_does_not_globally_remove_target_for_unloaded_contact(self):
        raw=SimpleNamespace(_attached_payload_box=None,set_obstacle_states=Mock())
        task=SimpleNamespace(planner=raw,contact_links=('left','right'))
        adapter=JawCollisionAdapter(task,'parcel')
        adapter.set_obstacle_states([('parcel',False),('neighbor',True)])
        raw.set_obstacle_states.assert_called_with([('parcel',True),('neighbor',True)])
        raw._attached_payload_box={'name':'parcel'}
        adapter.set_obstacle_states([('parcel',False)])
        raw.set_obstacle_states.assert_called_with([('parcel',False)])

    def test_source_release_departure_assignments_reach_the_actual_planner(self):
        raw=SimpleNamespace();adapter=JawCollisionAdapter(
            SimpleNamespace(planner=raw,contact_links=()),'parcel')
        adapter.release_departure_obstacle='released'
        self.assertEqual(raw.release_departure_obstacle,'released')

    def test_open_jaw_clear_start_does_not_invent_a_vacuum_contact_exit_problem(self):
        raw=SimpleNamespace(check_state=Mock(return_value=(True,None)),set_obstacle_states=Mock())
        task=SimpleNamespace(planner=raw,contact_links=(),q=lambda:np.zeros(6))
        adapter=JawCollisionAdapter(task,'next')
        adapter.release_departure_obstacle='released'
        self.assertIsNone(raw.release_departure_obstacle)
        raw.set_obstacle_states.assert_not_called()
        adapter.release_departure_obstacle=None;adapter.release_departure_obstacle='released'
        raw.check_state.assert_called_once()

    def test_a_real_released_contact_still_requires_source_monotonic_exit_proof(self):
        raw=SimpleNamespace(check_state=Mock(return_value=(False,'contact')))
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=(),q=lambda:np.zeros(6)),'next')
        adapter.release_departure_obstacle='released'
        self.assertEqual(raw.release_departure_obstacle,'released')

    def test_tool_payload_static_overload_rejects_source_curve_without_raising_limits(self):
        raw=SimpleNamespace(check_attached_transfer=Mock(return_value=dict(passed=True)))
        client=SimpleNamespace(static_reports=Mock(return_value=[dict(passed=False,
            maximum_torque_utilization=17.4/16,static_torques_nm=[0.,17.4,0.,0.,0.,0.])]))
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=(),dynamics=client),'parcel')
        object.__setattr__(adapter,'gravity_parameters',dict(effort_limits_nm=[16.]*6))
        result=adapter.check_attached_transfer(['j']*6,np.zeros((1,6)),'parcel')
        self.assertFalse(result['passed'])
        self.assertEqual(result['reason'],'jaw_payload_static_torque_infeasible')
        self.assertEqual(result['effort_limits_nm'],[16.]*6)

    def test_endpoint_proof_caches_do_not_cross_loaded_compiler_queries(self):
        runner=JawPiperSelection.__new__(JawPiperSelection)
        previous={'previous':True}
        runner.planner=SimpleNamespace(release_ik_cache=previous)
        runner.current_candidate=None
        with runner.loaded_query_scope(dict(payload='a')):
            runner.release_goal_cache[b'goal']=True
            self.assertEqual(runner.planner.gravity_parameters,dict(payload='a'))
        self.assertIs(runner.planner.release_ik_cache,previous)
        self.assertIsNone(runner.planner.gravity_parameters)
        with runner.loaded_query_scope(dict(payload='b')):
            self.assertEqual(runner.release_goal_cache,{})

    def test_batch_does_not_admit_first_geometric_route_if_payload_overloads_it(self):
        raw=SimpleNamespace(check_attached_transfer_batch=Mock(return_value=[
            dict(passed=True),dict(passed=True)]))
        client=SimpleNamespace(static_reports=Mock(side_effect=[
            [dict(passed=False,maximum_torque_utilization=18.22/16,
                  static_torques_nm=[0.,18.22,0.,0.,0.,0.])],
            [dict(passed=True,maximum_torque_utilization=.8)]]))
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=(),dynamics=client),'parcel')
        object.__setattr__(adapter,'gravity_parameters',dict(effort_limits_nm=[16.]*6))
        paths=[np.zeros((1,6)),np.ones((1,6))]
        result=adapter.check_attached_transfer_batch(['j']*6,paths,'parcel',first_valid_only=True)
        self.assertEqual(len(result),2)
        self.assertEqual(result[0]['reason'],'jaw_payload_static_torque_infeasible')
        self.assertTrue(result[1]['passed'])
        self.assertFalse(raw.check_attached_transfer_batch.call_args.kwargs['first_valid_only'])

    def test_model_ranking_never_prefers_a_low_score_because_it_faces_up(self):
        high=self.candidate();low=self.candidate();low.source_index=8;low.score=.2
        low.pose=low.pose.copy();low.pose[:3,:3]=np.diag([1.,-1.,-1.])
        runner=JawPiperSelection.__new__(JawPiperSelection)
        result=runner.tool_rank_candidates([low,high],[dict(name='visible',height_q95_m=.5)],
            per_package_limit=5)
        self.assertEqual([row.source_index for row in result['ordered_candidates']],[7,8])

    def test_actual_fallback_constructor_has_release_goal_validation_state(self):
        task=SimpleNamespace(args=SimpleNamespace(),planner=SimpleNamespace(),contact_links=(),
            boxes=lambda:[],finished=set(),deferred=set(),q=lambda:np.zeros(6))
        runner=JawPiperSelection(task,[],dict(name='parcel'),np.empty((0,3)),{})
        self.assertEqual(runner.release_check_counts,dict(
            queries=0,region_rejected=0,opening_rejected=0,accepted=0))

    def test_closed_payload_checks_preserve_raw_grasp_and_cache_only_the_same_branch(self):
        for collision,holding in ((False,True),(True,False),(True,True)):
            with self.subTest(collision=collision,holding=holding):
                candidate=self.candidate();before=candidate.pose.copy()
                candidate.geometry.update(width_source='observed',contact_aperture_m=.08)
                task=SimpleNamespace(screen_predicted_payload=Mock(return_value=dict(passed=collision)),
                    predicted_grasp_timing=Mock(return_value=dict(effort_limits_nm=[16.]*6)),
                    dynamics=SimpleNamespace(static_reports=Mock(return_value=[dict(passed=holding)])))
                runner=SimpleNamespace(task=task,closed_payload_checks={},tool_records=[],
                    args=SimpleNamespace(strict_predicted_grip_preflight=True),
                    target_contexts={'parcel':dict(target=dict(name='parcel'))})
                q=np.zeros(6)
                proof=JawPiperSelection.closed_payload_eligibility(runner,candidate,q)
                self.assertEqual(proof['passed'],collision and holding)
                self.assertIs(JawPiperSelection.closed_payload_eligibility(runner,candidate,q),proof)
                task.screen_predicted_payload.assert_called_once()
                self.assertEqual(task.dynamics.static_reports.call_count,int(collision))
                q[0]=.001
                JawPiperSelection.closed_payload_eligibility(runner,candidate,q)
                self.assertEqual(task.screen_predicted_payload.call_count,2)
                np.testing.assert_array_equal(candidate.pose,before)
                self.assertEqual(candidate.score,.9)

    def test_nested_closed_tool_queries_restore_the_planned_not_physical_open_angle(self):
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.current_candidate=self.candidate();runner.current_candidate.geometry['contact_aperture_m']=.05
        runner.task=SimpleNamespace(jaw_angles=np.array([0.,.7]),jaw_gaps=np.array([.1,0.]),
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
            drive_ids=[0],hand=SimpleNamespace(set_angle=Mock()),args=SimpleNamespace(max_grasp_width=.128))
        runner.args=runner.task.args
        with runner.closed_tool():
            with runner.closed_tool():pass
            self.assertAlmostEqual(runner.task.hand.set_angle.call_args.args[0],.35)
        self.assertEqual(runner.task.hand.set_angle.call_args.args[0],0.)

    def test_actual_handoff_uses_shared_complete_curve_proof_and_keeps_nominal_timing(self):
        from tests.test_grasp_lookahead import DetachedLookaheadTests
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task,result=DetachedLookaheadTests().adoption_task(directory)
            task.args=SimpleNamespace(planning_backend='piper')
            choice=result['choice'];choice['planning_implementation']='PiperSelectionRuntime'
            choice['pose']=np.eye(4);task.failed_poses=[]
            choice['pregrasp'].prepared_dynamics={'prepared':'entire_joined_curve'}
            task.planner.checked_complete_approach=Mock(return_value=(choice['pregrasp'],dict(passed=True)))
            task.joint_path=Mock(side_effect=AssertionError('No independent handoff search'))
            with patch('isaaclab_pipeline.grasp_piper_planning.revalidate_preflight',return_value=(True,'reused')):
                selected=GraspSortingTask.adopt_next_planning(task,1,0)
            self.assertIsNotNone(selected)
            self.assertIs(selected['pregrasp'],choice['pregrasp'])
            np.testing.assert_array_equal(selected['pregrasp'].positions[0],np.zeros(6))
            task.planner.checked_complete_approach.assert_called_once()
            self.assertEqual(task.planner.checked_complete_approach.call_args.args[3],())
            task.preflight_loaded_transfer.assert_not_called()

    def test_actual_handoff_uses_one_authoritative_full_curve_check(self):
        from tests.test_grasp_lookahead import DetachedLookaheadTests
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task,result=DetachedLookaheadTests().adoption_task(directory)
            task.args=SimpleNamespace(planning_backend='piper')
            choice=result['choice'];choice['planning_implementation']='PiperSelectionRuntime'
            choice['pose']=np.eye(4);task.failed_poses=[]
            task.planner.check_execution_curve=Mock(return_value=dict(
                passed=False,reason='other_obstacle_or_self_collision'))
            task.planner.checked_complete_approach=Mock(return_value=(None,dict(passed=False)))
            self.assertIsNone(GraspSortingTask.adopt_next_planning(task,1,0))
            task.planner.checked_complete_approach.assert_called_once()
            task.planner.check_execution_curve.assert_not_called()
            task.closing_sweep_clear.assert_not_called()
            report=json.loads((Path(directory)/'next_planning_adoption.json').read_text())
            self.assertEqual(report['reason'],'source_complete_approach_rejected')

    def test_join_keeps_source_prepared_full_curve_for_executor_hash_validation(self):
        from isaaclab_pipeline.grasp_piper_runtime import join_checked_paths
        from isaaclab_pipeline.curobo_planner import PlannedTrajectory
        first=PlannedTrajectory(True,'approach',('j',),positions=np.array([[0.],[.1]]))
        last=PlannedTrajectory(True,'contact',('j',),positions=np.array([[.1],[.2]]))
        first.prepared_dynamics={'request_key':'full_curve_key'}
        first.command_start_reference={'checked':True}
        joined,_=join_checked_paths(first,last)
        self.assertIs(joined.prepared_dynamics,first.prepared_dynamics)
        self.assertIs(joined.command_start_reference,first.command_start_reference)

    def test_belt_rule_uses_robot_frame_height_and_jaw_not_vacuum_normal_gate(self):
        runner=JawPiperSelection.__new__(JawPiperSelection)
        frame=np.eye(4);frame[2,3]=.44;runner.task=SimpleNamespace(frame=lambda:frame)
        runner.payload_local=np.eye(4);runner.payload_local[:3,3]=[.1,.2,.3]
        option=dict(drop_quaternion_wxyz=[1.,0.,0.,0.],release_position=[0.,0.,0.],
            predrop_position=[0.,0.,0.])
        with patch('isaaclab_pipeline.grasp_source_planning.scene2_transport_rule_preflight') as rule:
            runner.tool_transport_rule_preflight(*[None]*6,option,None,None,.22,minimum_normal_z=.85)
        self.assertAlmostEqual(rule.call_args.args[9],-.22)
        self.assertEqual(rule.call_args.kwargs['minimum_normal_z'],-1.)
        np.testing.assert_array_equal(rule.call_args.args[6]['release_position'],[.1,.2,.3])
        self.assertEqual(option['release_position'],[0.,0.,0.])

    def test_upright_release_is_payload_not_gripper_base_orientation(self):
        from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
        runner=JawPiperSelection.__new__(JawPiperSelection)
        candidate=self.candidate();candidate.pose[:3,:3]=Rotation.from_euler('y',.8).as_matrix()
        runner.current_candidate=candidate
        local=np.eye(4);local[:3,:3]=Rotation.from_euler('x',.5).as_matrix()
        runner.payload_local=local;runner.task=SimpleNamespace(frame=lambda:np.eye(4))
        original=candidate.pose[:3,:3]@local[:3,:3]
        axis=int(np.argmax(abs(original[2])));sign=np.sign(original[2,axis])
        orientations=runner.tool_release_orientations([0,0,1],roll_count=16)
        np.testing.assert_allclose(quat_wxyz_to_matrix(orientations[0]),candidate.pose[:3,:3])
        for quaternion in orientations[13:]:
            payload=quat_wxyz_to_matrix(quaternion)@local[:3,:3]
            np.testing.assert_allclose(payload[:,axis]*sign,[0,0,1],atol=1.e-12)


class FixtureBackoffContract(unittest.TestCase):
    def setUp(self):
        from isaaclab_pipeline.grasp_source_planning import open_pad_points_tool
        self.pads=open_pad_points_tool()
        self.task=SimpleNamespace(jaw_angles=np.linspace(0.,.7,64),jaw_gaps=np.linspace(.128,0.,64),
            pad_z_centers=np.full(64,float(self.pads[:,2].mean())),
            pad_half_extents=[.01,.02,float(np.ptp(self.pads[:,2]))],args=SimpleNamespace(max_grasp_width=.128))

    def scene(self,penetration,points_per_side=7):
        pose=np.eye(4);pose[:3,:3]=np.diag([1.,-1.,-1.])
        bottom=float(-self.pads[:,2].max())
        slope=dict(name='feed_slope',center=[0.,0.,bottom+penetration-.05],
            quaternion_wxyz=[1.,0.,0.,0.],dimensions=[1.,1.,.1])
        x,z=np.meshgrid(np.linspace(-.03,.03,points_per_side),np.linspace(bottom,bottom+.2,41))
        points=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
        return pose,points,[slope]

    def test_clear_learned_pose_is_never_moved(self):
        from isaaclab_pipeline.grasp_source_planning import static_support_backoff
        pose,points,boxes=self.scene(-.002)
        backed,report=static_support_backoff(self.task,pose,points,boxes)
        self.assertIsNone(backed);self.assertGreater(report['initial_clearance_m'],0.)

    def test_penetrating_pads_retreat_along_approach_until_clear(self):
        from isaaclab_pipeline.grasp_source_planning import static_support_backoff
        pose,points,boxes=self.scene(.012)
        backed,report=static_support_backoff(self.task,pose,points,boxes)
        back,shifted,support=backed
        self.assertAlmostEqual(back,.02)
        np.testing.assert_allclose(shifted[:3,:3],pose[:3,:3])
        np.testing.assert_allclose(shifted[:3,3],pose[:3,3]-back*pose[:3,2])
        self.assertGreaterEqual(report['backed_clearance_m'],.005)
        self.assertEqual(support['pad_contact']['width_source'],'observed_partial_surface_quantiles')
        self.assertEqual(support['initial_blocking_box'],'feed_slope')

    def test_parcel_underneath_the_target_supports_a_shallower_seat_like_a_fixture(self):
        from isaaclab_pipeline.grasp_source_planning import static_support_backoff
        pose,points,(slope,)=self.scene(.012)
        below=dict(slope,name='parcel_03',dimensions=[.15,.15,.1])
        clear=dict(slope,name='feed_slope',center=[0.,0.,slope['center'][2]-.05])
        backed,_=static_support_backoff(self.task,pose,points,[clear,below])
        back,_,support=backed
        self.assertAlmostEqual(back,.02);self.assertEqual(support['initial_blocking_box'],'parcel_03')

    def test_backoff_without_observed_surface_at_pad_depth_is_not_offered(self):
        from isaaclab_pipeline.grasp_source_planning import static_support_backoff
        pose,points,boxes=self.scene(.012)
        backed,report=static_support_backoff(self.task,pose,points[::41*7//9][:9],boxes)
        self.assertIsNone(backed);self.assertEqual(report['reason'],'no_fixture_clear_supported_backoff')

    def test_no_backoff_beyond_pregrasp_offset(self):
        from isaaclab_pipeline.grasp_source_planning import static_support_backoff
        pose,points,boxes=self.scene(.012)
        backed,report=static_support_backoff(self.task,pose,points,boxes,maximum_backoff_m=.015)
        self.assertIsNone(backed);self.assertEqual(report['reason'],'no_fixture_clear_supported_backoff')


class FixtureBackoffRetryContract(unittest.TestCase):
    def test_source_profile_retains_tool_fixture_backoff(self):
        runner=self.runner(True);runner.task.args=SimpleNamespace(piper_profile='source')
        rejected,_,learned=self.candidates();pairs={(1,0):dict(success=False)}
        JawPiperSelection.retry_fixture_backoff_pairs(runner,[rejected],pairs,set())
        self.assertEqual(rejected.insertion_backoff_m,.02)
        np.testing.assert_array_equal(rejected.learned_pose,learned)
        np.testing.assert_array_equal(rejected.pose[:3,:3],learned[:3,:3])
        runner.task.planner.analytic_batch_continuous_goal_pairs.assert_called_once()

    def runner(self,success):
        planner=SimpleNamespace(enable_obstacle=Mock(),analytic_batch_continuous_goal_pairs=Mock(
            side_effect=lambda names,q,pre,qa,contacts,qb,**kw:[dict(success=success,pair_candidates=[1],
                continuation_solution_count=int(success)) for _ in contacts]))
        return SimpleNamespace(task=SimpleNamespace(planner=planner,q=lambda:np.zeros(6)),tool_records=[],
            contact_approach_obstacle_names=lambda:('feed_slope',))

    def candidates(self):
        learned=np.eye(4);learned[:3,:3]=np.diag([1.,-1.,-1.])
        shifted=learned.copy();shifted[:3,3]-=.02*learned[:3,2]
        rejected=LearnedCandidate(1,.9,learned.copy(),'parcel_07',{},{},{},pregrasp_offset_m=.06,
            fixture_backoff=(.02,shifted,dict(supported=True)))
        accepted=LearnedCandidate(2,.8,learned.copy(),'parcel_07',{},{},{},pregrasp_offset_m=.06,
            fixture_backoff=(.02,shifted,dict(supported=True)))
        return rejected,accepted,learned

    def test_only_planner_rejected_contacts_are_backed_off(self):
        runner=self.runner(True);rejected,accepted,learned=self.candidates()
        pregrasp=rejected.pregrasp_m.copy()
        pairs={(1,0):dict(success=False),(2,0):dict(success=True,pair_candidates=[0])};lift=set()
        JawPiperSelection.retry_fixture_backoff_pairs(runner,[rejected,accepted],pairs,lift)
        self.assertEqual(rejected.insertion_backoff_m,.02);self.assertTrue(pairs[(1,0)]['success'])
        np.testing.assert_allclose(rejected.pregrasp_m,pregrasp,atol=1e-12)
        np.testing.assert_allclose(rejected.learned_pose,learned)
        self.assertEqual(accepted.insertion_backoff_m,0.);np.testing.assert_allclose(accepted.pose,learned)
        self.assertEqual(lift,{1})
        self.assertEqual(runner.task.planner.enable_obstacle.call_args.args[1],True)

    def test_rescued_contacts_get_the_batch_complete_approach_proof(self):
        for proved in (True,False):
            runner=self.runner(True);rejected,_,learned=self.candidates()
            seen=[]
            def prepare(names,start,pre,quaternions,contacts,records,**extra):
                seen.append((len(records),extra));return [dict(r,success=proved) for r in records]
            runner.planner=SimpleNamespace(batch_context=object(),target='parcel_07',
                prepare_batch_approaches=prepare)
            pairs={(1,0):dict(success=False)};lift=set()
            JawPiperSelection.retry_fixture_backoff_pairs(runner,[rejected],pairs,lift)
            self.assertEqual(seen,[(1,dict(fixture_backoff=True))])
            self.assertEqual(pairs[(1,0)]['success'],proved)
            self.assertEqual(rejected.insertion_backoff_m,.02 if proved else 0.)
            if not proved:np.testing.assert_allclose(rejected.pose,learned)

    def test_failed_retry_and_strict_mode_leave_candidates_unchanged(self):
        for success,lift in ((False,set()),(True,None)):
            runner=self.runner(success);rejected,_,learned=self.candidates()
            pairs={(1,0):dict(success=False)}
            JawPiperSelection.retry_fixture_backoff_pairs(runner,[rejected],pairs,lift)
            self.assertEqual(rejected.insertion_backoff_m,0.);np.testing.assert_allclose(rejected.pose,learned)
            self.assertFalse(pairs[(1,0)]['success'])


class InsertionBackoffContract(unittest.TestCase):
    def test_source_profile_retains_tool_closing_backoff(self):
        runner,candidate=self.runner(sweep_clear_at=.02)
        runner.task.args.piper_profile='source';pose=candidate.pose.copy()
        result=JawPiperSelection.tool_insertion_backoff(runner,candidate,
            dict(joint_positions=np.zeros(6),contact_joint_positions=np.zeros(6)))
        self.assertIsNotNone(result['branch'])
        self.assertGreater(candidate.insertion_backoff_m,0.)
        np.testing.assert_array_equal(candidate.learned_pose,pose)
        np.testing.assert_array_equal(candidate.pose[:3,:3],pose[:3,:3])
        runner.task.planner.analytic_goal_candidates.assert_called()

    def runner(self,sweep_clear_at,sparse=False):
        pose=np.eye(4);pose[:3,:3]=np.diag([1.,-1.,-1.]);pose[:3,3]=[.3,0.,.1]
        candidate=LearnedCandidate(7,.9,pose,'parcel_06',dict(name='parcel_06'),dict(supported=True),{},
            pregrasp_offset_m=.06)
        def sweep(joints,target):
            return bool(joints[0]>=sweep_clear_at),[dict(angle_rad=.3)]
        planner=SimpleNamespace(enable_obstacle=Mock(),check_states=Mock(return_value=[True]),
            analytic_goal_candidates=Mock(side_effect=lambda names,seed,position,quaternion:[
                dict(joint_positions=np.r_[position[2]-.1,np.zeros(5)])]))
        task=SimpleNamespace(planner=planner,closing_sweep_clear=sweep,jaw_angles=np.linspace(0.,.7,64),
            jaw_gaps=np.linspace(.128,0.,64),pad_z_centers=np.zeros(64),pad_half_extents=[.005,.01,.02],
            args=SimpleNamespace(max_grasp_width=.128))
        if sparse:points=np.c_[np.full(5,.3),np.zeros(5),np.linspace(.08,.12,5)]
        else:
            x,z=np.meshgrid(np.linspace(.27,.33,7),np.linspace(.06,.14,17))
            points=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
        runner=SimpleNamespace(task=task,target_contexts=dict(parcel_06=dict(points=points)))
        return runner,candidate

    def test_backoff_keeps_orientation_and_pregrasp_and_records_learned_pose(self):
        runner,candidate=self.runner(sweep_clear_at=.02-1e-9)
        pregrasp=candidate.pregrasp_m.copy();learned=candidate.pose.copy()
        result=JawPiperSelection.tool_insertion_backoff(runner,candidate,
            dict(joint_positions=np.zeros(6),contact_joint_positions=np.zeros(6)))
        self.assertIsNotNone(result['branch'])
        self.assertAlmostEqual(candidate.insertion_backoff_m,.02)
        np.testing.assert_allclose(candidate.pregrasp_m,pregrasp,atol=1e-12)
        np.testing.assert_allclose(candidate.pose[:3,:3],learned[:3,:3])
        np.testing.assert_allclose(candidate.learned_pose,learned)
        self.assertAlmostEqual(result['branch']['contact_joint_positions'][0],.02)
        self.assertEqual([row['passed'] for row in result['attempts']],[False,True])
        self.assertEqual(candidate.geometry['width_source'],'observed_partial_surface_quantiles')

    def test_backoff_needs_observed_surface_at_pad_depth(self):
        runner,candidate=self.runner(sweep_clear_at=0.,sparse=True)
        learned=candidate.pose.copy()
        result=JawPiperSelection.tool_insertion_backoff(runner,candidate,
            dict(joint_positions=np.zeros(6),contact_joint_positions=np.zeros(6)))
        self.assertIsNone(result['branch']);np.testing.assert_allclose(candidate.pose,learned)
        self.assertFalse(any(row['passed'] for row in result['attempts']))
        self.assertIn('no_observed_pad_contact_at_shallower_depth',[row['reason'] for row in result['attempts']])

    def test_failed_backoff_leaves_candidate_unchanged(self):
        runner,candidate=self.runner(sweep_clear_at=1.)
        learned=candidate.pose.copy()
        result=JawPiperSelection.tool_insertion_backoff(runner,candidate,
            dict(joint_positions=np.zeros(6),contact_joint_positions=np.zeros(6)))
        self.assertIsNone(result['branch'])
        np.testing.assert_allclose(candidate.pose,learned)
        self.assertEqual(candidate.insertion_backoff_m,0.);self.assertIsNone(candidate.learned_pose)
        self.assertEqual(candidate.pregrasp_offset_m,.06)


class ShallowestSeatAdmissionContract(unittest.TestCase):
    def candidates(self,*backoffs):
        rows=[]
        for index,back in enumerate(backoffs):
            candidate=LearnedCandidate(index,1.-.1*index,np.eye(4),'parcel_04',{},{},{},pregrasp_offset_m=.06)
            candidate.insertion_backoff_m=back;rows.append(candidate)
        return rows

    def test_higher_score_deeper_backoff_is_not_admitted_over_a_shallower_seat(self):
        from isaaclab_pipeline.grasp_source_planning import shallowest_seat_ids
        rows=self.candidates(.04,.02,.04,.02)
        self.assertEqual(shallowest_seat_ids(rows,{0,1,2}),{1})
        self.assertEqual(shallowest_seat_ids(self.candidates(0.,.01),{0,1}),{0})

    def test_single_tier_and_empty_admission_are_unchanged(self):
        from isaaclab_pipeline.grasp_source_planning import shallowest_seat_ids
        rows=self.candidates(.04,.04)
        self.assertEqual(shallowest_seat_ids(rows,{0,1}),{0,1})
        self.assertEqual(shallowest_seat_ids(rows,set()),set())


if __name__=='__main__':unittest.main()
