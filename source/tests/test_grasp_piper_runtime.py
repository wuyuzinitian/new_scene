import ast
import builtins
import importlib.util
import json
from pathlib import Path
import symtable
import tempfile
from types import SimpleNamespace
import unittest
import threading
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_piper_runtime import GraspPiperRuntime, join_checked_paths, as_piper_capture, piper_execution_source
from isaaclab_pipeline.piper_task_runtime import PiperTaskRuntime
import isaaclab_pipeline.piper_task_runtime as runtime_module

ROOT=Path(__file__).resolve().parents[1]


class SharedRuntimeContract(unittest.TestCase):
    def test_graph_reposition_and_cached_sources_get_executor_velocity_rows_without_path_changes(self):
        source=PlannedTrajectory(True,'graph',('j1','j2'),np.array([[0.,0.],[.1,.2],[.2,.1]]))
        prepared={'same_timing_key':True};source.prepared_dynamics=prepared
        result=piper_execution_source(source)
        self.assertEqual(result.velocities.shape,result.positions.shape)
        np.testing.assert_array_equal(result.positions,source.positions)
        self.assertIsNone(source.velocities)
        self.assertIs(result.prepared_dynamics,prepared)
        self.assertIs(piper_execution_source(result),result)
        result.velocities=np.zeros((1,2))
        with self.assertRaisesRegex(ValueError,'velocity rows'):piper_execution_source(result)

    def test_encoder_closed_endpoint_aborts_empty_loaded_motion_without_force_gate(self):
        import torch
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        with tempfile.TemporaryDirectory() as directory:
            sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
            task=SimpleNamespace(attached=0,held_relative_reference=np.eye(4),
                physical_carried_relative=lambda:np.eye(4),drive_ids=[0],q=lambda:np.zeros(6),
                scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor},
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.7]]))),
                sim=SimpleNamespace(current_time_step_index=10),stop_arm=Mock(),cycle_dir=Path(directory))
            runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
            runtime.task=task;runtime.trajectories=[];runtime.active_stage='lift_planned'
            runtime.releasing=False
            runtime.execute_trajectory=Mock(side_effect=lambda *args,**kwargs:runtime._guard())
            plan=PlannedTrajectory(True,'checked',('j',),np.zeros((2,1)))
            with self.assertRaisesRegex(PhysicalGraspFailure,'empty closed endpoint') as raised:
                runtime.playback(plan,'lift_transport_continuous')
            self.assertTrue(raised.exception.extraction_failed)
            task.stop_arm.assert_called_once()
            self.assertTrue((Path(directory)/'lift_transport_continuous_encoder_contact_lost.json').exists())

    def test_unexpected_control_error_with_payload_safe_stops_without_another_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            choice=dict(target=dict(name='parcel',index=0),pose=np.eye(4))
            task=SimpleNamespace(attached=0, acquire_choice=Mock(return_value=choice),
                pick=Mock(side_effect=ValueError('invalid controller source')), stop_arm=Mock())
            runtime=SimpleNamespace(task=task,_choice_future=None,pick_rows=[])
            ok,reason=GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None)
            self.assertFalse(ok)
            self.assertEqual(reason,'payload_safe_stop')
            task.stop_arm.assert_called_once()
            report=json.loads((Path(directory)/'unexpected_execution_error.json').read_text())
            self.assertTrue(report['payload_held'])
            self.assertFalse(report['next_pick_started'])

    def test_slip_is_an_extraction_failure_only_before_the_lift_boundary(self):
        import torch
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        for stage in ('lift_planned','predrop'):
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as directory:
                relative=np.eye(4);relative[0,3]=.04
                sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.ones((1,1,1,3))))
                task=SimpleNamespace(attached=0,held_relative_reference=np.eye(4),
                    physical_carried_relative=lambda:relative,drive_ids=[0],q=lambda:np.zeros(6),
                    scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor},
                    robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.4]]))),
                    sim=SimpleNamespace(current_time_step_index=10),stop_arm=Mock(),cycle_dir=Path(directory))
                runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
                runtime.task=task;runtime.trajectories=[];runtime.active_stage=stage;runtime.releasing=False
                runtime.execute_trajectory=Mock(side_effect=lambda *args,**kwargs:runtime._guard())
                plan=PlannedTrajectory(True,'checked',('j',),np.zeros((2,1)))
                with self.assertRaisesRegex(PhysicalGraspFailure,'actual parcel slipped') as raised:
                    runtime.playback(plan,'lift_transport_continuous')
                self.assertEqual(raised.exception.extraction_failed,stage=='lift_planned')

    def test_encoder_lift_policy_does_not_label_passive_rotation_as_verified_grip_loss(self):
        import torch
        from scipy.spatial.transform import Rotation
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        for policy in ('rigid-relative','encoder-lift'):
            with self.subTest(policy=policy),tempfile.TemporaryDirectory() as directory:
                relative=np.eye(4);relative[:3,:3]=Rotation.from_euler('z',.4).as_matrix()
                sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.ones((1,1,1,3))))
                task=SimpleNamespace(attached=0,held_relative_reference=np.eye(4),
                    physical_carried_relative=lambda:relative,drive_ids=[0],q=lambda:np.zeros(6),
                    args=SimpleNamespace(grip_motion_policy=policy,headless=True),
                    scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor},
                    robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.4]]))),
                    sim=SimpleNamespace(current_time_step_index=10),stop_arm=Mock(),cycle_dir=Path(directory),
                    out=Path(directory),events=[])
                runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
                runtime.task=task;runtime.trajectories=[];runtime.active_stage='lift_planned';runtime.releasing=False
                def execute(*args,**kwargs):
                    runtime._guard();runtime._guard();return True
                runtime.execute_trajectory=Mock(side_effect=execute)
                plan=PlannedTrajectory(True,'checked',('j',),np.zeros((2,1)))
                if policy=='rigid-relative':
                    with self.assertRaises(PhysicalGraspFailure):runtime.playback(plan,'lift_transport_continuous')
                else:
                    runtime.playback(plan,'lift_transport_continuous')
                    task.stop_arm.assert_not_called()
                    report=json.loads((Path(directory)/'lift_transport_continuous_relative_motion_observed.json').read_text())
                    self.assertFalse(report['grip_loss_confirmed'])
                    summary=json.loads((Path(directory)/'lift_transport_continuous_grip_motion_summary.json').read_text())
                    self.assertTrue(summary['fixed_relative_threshold_crossed'])
                    self.assertAlmostEqual(summary['maximum_rotation_rad'],.4)
                    # Empty encoder still aborts under this policy, regardless
                    # of sensor force or allowed passive rotation.
                    task.robot.data.joint_pos[0,0]=.7
                    with self.assertRaisesRegex(PhysicalGraspFailure,'empty closed endpoint'):
                        runtime.playback(plan,'lift_transport_continuous')

    def test_export_matches_protected_piper_with_documented_tool_hooks(self):
        path=ROOT/'scripts/sync_piper_runtime.py'
        spec=importlib.util.spec_from_file_location('runtime_export',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        expected=module.export(module.SOURCE.read_text())
        self.assertEqual(expected,(ROOT/'isaaclab_pipeline/piper_task_runtime.py').read_text())

    def test_no_implicit_isaac_startup_or_missing_globals(self):
        path=ROOT/'isaaclab_pipeline/piper_task_runtime.py'
        source=path.read_text()
        self.assertNotIn('AppLauncher',source)
        tables=[symtable.symtable(source,str(path),'exec')]
        missing=set()
        while tables:
            table=tables.pop();tables.extend(table.get_children())
            missing.update(s.get_name() for s in table.get_symbols() if s.is_global() and
                s.is_referenced() and s.get_name() not in vars(runtime_module) and
                s.get_name() not in vars(builtins))
        self.assertEqual(missing,set())

    def test_no_independent_task_loop_or_executor_remains(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        import inspect
        self.assertIn('piper_runtime().run()',inspect.getsource(GraspSortingTask.run))
        self.assertIn('piper_runtime().playback(',inspect.getsource(GraspSortingTask.execute))
        self.assertFalse(hasattr(GraspSortingTask,'_run_legacy'))
        self.assertFalse(hasattr(GraspSortingTask,'_execute_legacy'))
        pick=inspect.getsource(GraspSortingTask.pick)
        self.assertNotIn("self.execute(lift_plan",pick)
        self.assertIn('lift_transport_continuous',pick)
        self.assertNotIn("command_hand(0.,.4",pick)

    def test_join_does_not_insert_a_route_or_reuse_segment_stop_timing(self):
        a=PlannedTrajectory(True,'ok',('j1','j2'),np.array([[0.,0.],[.1,.2]]))
        b=PlannedTrajectory(True,'ok',('j1','j2'),np.array([[.1,.2],[.3,.4]]))
        joined,boundary=join_checked_paths(a,b)
        self.assertEqual(boundary,1)
        np.testing.assert_array_equal(joined.positions,[[0,0],[.1,.2],[.3,.4]])
        self.assertIsNone(joined.prepared_dynamics)
        b.positions[0,0]+=.001
        with self.assertRaises(ValueError):join_checked_paths(a,b)

    def test_unfinished_next_pick_hint_never_holds_or_steps_the_released_arm(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            future=Future();future.set_running_or_notify_cancel()
            cancel=threading.Event()
            task=SimpleNamespace(ready_next_planning=dict(cycle=2,planning_future=future,
                planning_cancel=cancel),cycle_dir=Path(directory),
                hold_arm_target=Mock(side_effect=AssertionError('No planning hold')),
                step=Mock(side_effect=AssertionError('No planning wait steps')))
            self.assertIsNone(GraspSortingTask.adopt_next_planning(task,2,0))
            self.assertTrue(cancel.is_set())
            report=json.loads((Path(directory)/'next_planning_adoption.json').read_text())
            self.assertEqual(report['reason'],'background_not_ready_nonblocking')
            self.assertEqual(report['wait_physics_steps'],0)

    def test_physics_time_includes_steps_outside_the_trajectory_executor(self):
        runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
        runtime.task=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=57))
        self.assertEqual(runtime.frame_count,57)
        runtime.task.sim.current_time_step_index=102
        self.assertEqual(runtime.frame_count,102)

    def test_prefetched_and_fresh_capture_have_the_same_camera_frame_contract(self):
        request=dict(rgb='rgb.png',camera_to_robot=dict(translation_m=[.1,.2,.3]))
        capture=as_piper_capture(request)
        self.assertEqual(capture['camera_position_b'],[.1,.2,.3])
        self.assertNotIn('camera_position_b',request)

    def test_successful_release_handoff_preserves_capture_and_planning_futures(self):
        with tempfile.TemporaryDirectory() as directory:
            future=Future();future.set_result({'ok':True})
            request=dict(id='next',out_dir='next_perception',capture_wall_monotonic_s=1.,
                camera_to_robot=dict(translation_m=[.1,.2,.3]))
            planning=Future()
            pending=dict(valid=True,cycle=1,request=request,future=future,planning_future=planning)
            task=SimpleNamespace(cycle_dir=Path(directory),pending_perception=pending,
                acquire_choice=lambda *args:dict(target=dict(name='parcel'),pose=np.eye(4)),
                pick=lambda choice:dict(success=True,status='released_on_conveyor'))
            runtime=SimpleNamespace(task=task,_choice_future=None,pick_rows=[])
            ok,reason=GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None)
            self.assertTrue(ok)
            self.assertIs(runtime.prefetched_perception['response_future'],future)
            self.assertIs(task.ready_next_planning['planning_future'],planning)
            self.assertEqual(runtime.prefetched_perception['capture']['camera_position_b'],[.1,.2,.3])
            self.assertIsNone(task.pending_perception)

    def test_failed_contact_recovery_uses_source_safe_stop_not_next_pick_retry(self):
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        import torch
        with tempfile.TemporaryDirectory() as directory:
            choice=dict(target=dict(name='parcel',index=0),pose=np.eye(4))
            task=SimpleNamespace(cycle_dir=Path(directory),out=Path(directory),
                acquire_choice=Mock(return_value=choice),pick=Mock(side_effect=PhysicalGraspFailure('empty')),
                stop_arm=Mock(),failed_poses=[],deferred=set(),local_probe_retries={},pending_perception=None,
                planner=SimpleNamespace(detach_object=Mock()),q=lambda:np.zeros(6),hand_ids=list(range(6)),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),joint_vel=torch.zeros((1,6)))),
                recover_failed_contact=Mock(side_effect=RuntimeError('cannot open at checked endpoint')))
            runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[])
            ok,reason=GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None)
            self.assertFalse(ok);self.assertEqual(reason,'payload_safe_stop')
            report=json.loads((Path(directory)/'failed_contact_recovery_error.json').read_text())
            self.assertFalse(report['next_pick_started'])
            self.assertFalse(report['contact_checks_relaxed'])

    def test_source_task_cycle_recaptures_after_contact_failure_without_home(self):
        self.run_source_outcomes([(False,'surface_gripper_failed'),(True,'released_on_conveyor')])

    def test_actual_loaded_rejections_reach_source_failure_registry_without_string_matching(self):
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        import torch
        for extraction in (False,True):
            with self.subTest(extraction=extraction),tempfile.TemporaryDirectory() as directory:
                observed=dict(name='observed',center=[0.,0.,0.],dimensions=[.1]*3)
                choice=dict(target=dict(name='parcel',index=0),pose=np.eye(4),
                    planning_implementation='PiperSelectionRuntime',observed_target_box=observed)
                registry=SimpleNamespace(record=Mock())
                task=SimpleNamespace(cycle_dir=Path(directory),out=Path(directory),
                    args=SimpleNamespace(parcel_reposition=False),
                    acquire_choice=Mock(return_value=choice),pick=Mock(side_effect=PhysicalGraspFailure(
                        'localized backend reason',extraction_failed=extraction)),
                    stop_arm=Mock(),failed_poses=[],pending_perception=None,source_failed_extractions=registry,
                    planner=SimpleNamespace(detach_object=Mock()),q=lambda:np.zeros(6),hand_ids=list(range(6)),
                    robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),
                        joint_vel=torch.zeros((1,6)))),recover_failed_contact=Mock())
                runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[])
                self.assertEqual(GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None),
                    (False,'surface_gripper_failed'))
                self.assertEqual(registry.record.call_count,int(extraction))
                if extraction:registry.record.assert_called_with(observed)

    def test_verified_reposition_is_progress_not_success_or_three_execution_failures(self):
        events=self.run_source_outcomes([(False,'observed_reposition')]*4+[(True,'released_on_conveyor')])
        self.assertTrue(all(row.get('observed_reposition_progress') for row in events[:4]))
        self.assertFalse(any(row['ok'] for row in events[:4]))
        self.assertFalse(GraspPiperRuntime.tool_scene_progress(None,'surface_gripper_failed'))
        self.assertFalse(GraspPiperRuntime.tool_scene_progress(None,'no_feasible_suction'))

    def test_adapter_only_reports_verified_physical_reposition_as_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            for changed in (False,True):
                task=SimpleNamespace(acquire_choice=Mock(return_value=None),begin_deferred_retry=lambda:False,
                    args=SimpleNamespace(parcel_reposition=True),try_reposition=Mock(return_value=changed))
                runtime=SimpleNamespace(task=task,_choice_future=None)
                ok,reason=GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None)
                self.assertFalse(ok)
                self.assertEqual(reason,'observed_reposition' if changed else 'no_feasible_suction')

    def test_last_failed_contact_can_report_only_verified_opt_in_physical_reposition(self):
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        import torch
        for enabled,streak,changed in ((False,2,True),(True,1,True),(True,2,False),(True,2,True)):
            with self.subTest(enabled=enabled,streak=streak,changed=changed),tempfile.TemporaryDirectory() as directory:
                choice=dict(target=dict(name='parcel',index=0),pose=np.eye(4),
                    planning_implementation='PiperSelectionRuntime')
                task=SimpleNamespace(cycle_dir=Path(directory),out=Path(directory),
                    args=SimpleNamespace(parcel_reposition=enabled),
                    acquire_choice=Mock(return_value=choice),pick=Mock(side_effect=PhysicalGraspFailure('slip')),
                    stop_arm=Mock(),failed_poses=[],pending_perception=None,
                    planner=SimpleNamespace(detach_object=Mock()),q=lambda:np.zeros(6),hand_ids=list(range(6)),
                    robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),
                        joint_vel=torch.zeros((1,6)))),recover_failed_contact=Mock(),
                    try_reposition=Mock(return_value=changed))
                runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[],
                    execution_failure_streak=streak,args=SimpleNamespace(max_empty_cycles=3))
                attempted=enabled and streak==2
                with patch('isaaclab_pipeline.grasp_reposition.refresh_reposition_from_camera',return_value=True) as refresh:
                    self.assertEqual(GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None),
                        (False,'observed_reposition' if attempted and changed else 'surface_gripper_failed'))
                self.assertEqual(refresh.call_count,int(attempted))
                self.assertEqual(task.try_reposition.call_count,int(attempted))
                task.recover_failed_contact.assert_called_once_with(0)
                self.assertEqual(len(runtime.failures),1)

    def run_source_outcomes(self,outcomes):
        # Execute the real source loop on a sensor/tool harness. No fake
        # dynamics or grasp outcome is counted as a native closure result.
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory)
            import cv2
            cv2.imwrite(str(out/'rgb.png'),np.zeros((4,4,3),np.uint8))
            captures=[];calls=[]
            def capture(path):
                captures.append(path.name)
                return {'rgb':str(out/'rgb.png'),'camera_position_b':[0,0,0]}
            results=iter(outcomes)
            def attempt(*args):
                calls.append(args[0]);return next(results)
            task=SimpleNamespace(args=SimpleNamespace(skip_perception=False,record_dynamics=False,
                max_picks=1,max_cycles=len(outcomes)+1,max_empty_cycles=3,return_home_between_picks=False,
                disable_perception_transit=False,skip_curobo=False),
                out_dir=out,successful_picks=0,frame_count=0,dt=.002,
                empty_cycles=0,exception_cycles=0,execution_failure_streak=0,
                prefetched_perception=None,planner=SimpleNamespace(robot_family='piper'),
                same_frame_retry_limit=1,planning_retry_limit=1,active_stage='idle',
                active_tcp_trace=None,contact_diagnostics=None,blacklist=[],
                failed_extractions=SimpleNamespace(scene_progress=Mock()),
                _scene2_moving_links_clear_of_camera=lambda:(True,{}),
                _record_continuous_perception_start=Mock(),capture=capture,
                start_perception=lambda *args:args[2],finish_perception=lambda *args,**kwargs:([],{}),
                audit_scene2_parcel_states=lambda *args:{'escaped_without_robot_release':[]},
                tool_scene_progress=lambda reason:GraspPiperRuntime.tool_scene_progress(None,reason),
                attempt_one_pick=attempt,events=[],diagnostic_futures=[],
                diagnostic_executor=SimpleNamespace(submit=lambda *args:SimpleNamespace()),
                stage_timings=[],trajectories=[],_drain_conveyor_advance=Mock(),
                monitor_camera=None,_finalize_video=lambda:{'enabled':False},realtime_pacing=False,
                pacing_sleep_seconds=0,maximum_pacing_overrun_seconds=0,pacing_overrun_steps=0,
                pacing_catchup_steps=0,pacing_rebase_steps=0,pacing_dropped_lag_seconds=0,
                render_scheduler=SimpleNamespace(snapshot=lambda:{}),render_metrics={},
                conveyor_advance_records=[])
            with patch.object(runtime_module,'write_cycle_summary'),patch.object(runtime_module,'write_run_overview'):
                PiperTaskRuntime.run(task)
            self.assertEqual(calls,list(range(len(outcomes))))
            self.assertEqual(captures,[f'cycle_{index:04d}' for index in range(len(outcomes))]+['final'])
            self.assertEqual(task.successful_picks,1)
            self.assertEqual(task.events[0]['pick_attempts'][0]['requires_recapture'],True)
            self.assertEqual(json.loads((out/'run_summary.json').read_text())['stop_reason'],'max_picks')
            return task.events


if __name__=='__main__':unittest.main()
