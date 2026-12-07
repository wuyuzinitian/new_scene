from concurrent.futures import CancelledError,Future,ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_foreground import select_foreground,ForegroundSnapshotStale
from isaaclab_pipeline.piper_task_runtime import PiperTaskRuntime


class ForegroundAlignmentTests(unittest.TestCase):
    def fixture(self,directory,executor,answer=None):
        main=threading.get_ident();records=[];started=threading.Event();proceed=threading.Event()
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,12))),
            set_joint_position_target=Mock(),set_joint_velocity_target=Mock())
        runtime=SimpleNamespace(robot=robot,arm_joint_ids=list(range(6)),active_stage=None,
            stage_timings=[],dt=.002)
        def step(render=True):
            self.assertEqual(threading.get_ident(),main)
            started.wait(1.);proceed.set();time.sleep(.001)
        runtime._step=step
        runtime._await_planner_while_rendering=lambda *args,**kwargs:PiperTaskRuntime._await_planner_while_rendering(
            runtime,*args,**kwargs)
        task=SimpleNamespace(cycle_dir=Path(directory),robot=robot,hand_ids=list(range(6,12)),
            q=lambda:np.zeros(6),boxes=lambda:[],frame=lambda:np.eye(4),planner=object(),hand=object(),
            dynamics=object(),pad_refiner=object(),args=SimpleNamespace(parcel_reposition=False),
            active_cycle=2,ready_next_planning=None,foreground_executor=executor,
            reposition_observations={},contact_refinements={},piper_runtime=lambda:runtime)
        def sync():
            self.assertEqual(threading.get_ident(),main)
            self.assertIn('query_finished',records)
        task.sync_world=Mock(side_effect=sync)
        snapshot=SimpleNamespace(robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,12)))),
            args=SimpleNamespace(),reposition_observations={},contact_refinements={},
            boxes=lambda:[],frame=lambda:np.eye(4),q=lambda:np.zeros(6))
        def factory(task,q,boxes,frame,directory,cancel):
            snapshot.planning_cancel=cancel
            def select(response):
                self.assertNotEqual(threading.get_ident(),main)
                started.set();proceed.wait(1.)
                try:
                    if cancel.is_set():raise CancelledError()
                    return answer
                finally:records.append('query_finished')
            snapshot.select=select
            return snapshot
        return task,runtime,factory,records

    def test_solver_runs_off_simulation_thread_using_original_wait_loop(self):
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            task,runtime,factory,_=self.fixture(directory,executor)
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=factory):
                self.assertIsNone(select_foreground(task,{},dict(id='same_capture')))
            self.assertGreater(runtime.stage_timings[0]['steps'],0)
            self.assertEqual(runtime.stage_timings[0]['category'],'planner_wait_with_render')
            record=json.loads((Path(directory)/'foreground_planning.json').read_text())
            self.assertFalse(record['simulation_thread_used_for_solving'])
            task.sync_world.assert_called_once()

    def test_ready_hint_does_not_start_another_foreground_query(self):
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            task,runtime,factory,_=self.fixture(directory,executor)
            initial=Future();initial.set_result(dict(choice=dict(candidate=8)));final=Future();choice=dict(candidate=8)
            task.ready_next_planning=dict(cycle=2,initial_plan_future=initial,planning_future=final)
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=factory) as detached,patch(
                    'isaaclab_pipeline.grasp_foreground.ready_background_choice',return_value=choice):
                self.assertIs(select_foreground(task,{},{}),choice)
            self.assertFalse(final.done());task.sync_world.assert_not_called();detached.assert_not_called()

    def test_foreground_choice_uses_same_actual_world_adoption_and_preserves_request(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            choice=dict(candidate=9);request=dict(id='frame_rank_1',instance_rank=1)
            task,runtime,factory,_=self.fixture(directory,executor,choice)
            def adopt(task,index,attempt):
                result=task.ready_next_planning['planning_future'].result()
                self.assertEqual(result['request'],request)
                self.assertEqual(index,2);return result['choice']
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=factory),patch.object(
                    GraspSortingTask,'adopt_next_planning',side_effect=adopt) as shared:
                self.assertIs(select_foreground(task,{},request),choice)
            shared.assert_called_once();self.assertIsNone(task.ready_next_planning)

    def test_hint_completion_cancels_without_wait_loop_polling(self):
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            task,runtime,factory,records=self.fixture(directory,executor)
            initial=Future();final=Future();choice=dict(candidate=8);started=threading.Event()
            task.ready_next_planning=dict(cycle=2,initial_plan_future=initial,planning_future=final)
            def detached(*args):
                snapshot=factory(*args)
                def query(response):
                    started.set()
                    try:
                        self.assertTrue(snapshot.planning_cancel.wait(1.))
                        raise CancelledError()
                    finally:records.append('query_finished')
                snapshot.select=query
                return snapshot
            def wait(future,stage,**kwargs):
                self.assertTrue(started.wait(1.))
                initial.set_result(dict(choice=choice))
                # Deliberately never invoke step_hook: cancellation is event-driven.
                return future.result()
            runtime._await_planner_while_rendering=wait
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=detached),patch(
                    'isaaclab_pipeline.grasp_foreground.ready_background_choice',return_value=choice):
                self.assertIs(select_foreground(task,{},{}),choice)
            self.assertFalse(final.done());task.sync_world.assert_called_once()
            report=json.loads((Path(directory)/'foreground_planning.json').read_text())
            self.assertTrue(report['hint_ready_callback'])

    def test_stale_actual_state_requests_recapture_not_execution(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            task,runtime,factory,_=self.fixture(directory,executor,dict(candidate=9))
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=factory),patch.object(
                    GraspSortingTask,'adopt_next_planning',return_value=None):
                with self.assertRaises(ForegroundSnapshotStale):select_foreground(task,{},{})

    def test_empty_or_failed_background_does_not_cancel_a_valid_foreground_query(self):
        from isaaclab_pipeline.grasp_foreground import checked_hint_available
        initial=Future();final=Future();pending=dict(initial_plan_future=initial,planning_future=final)
        final.set_result(dict(choice=None));self.assertFalse(checked_hint_available(pending))
        initial.set_result(dict(choice=dict(candidate=9)));self.assertTrue(checked_hint_available(pending))
        failed=Future();failed.set_exception(RuntimeError('failed'))
        self.assertFalse(checked_hint_available(dict(planning_future=failed)))

    def test_actual_loaded_fallback_also_waits_with_physics_then_binds_actual_payload(self):
        from isaaclab_pipeline.grasp_foreground import plan_actual_loaded
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as executor:
            planned=SimpleNamespace(success=True,status='checked',prepared_loaded_route=dict(preparation={'checked':True}))
            task,runtime,factory,_=self.fixture(directory,executor,planned)
            task.drive_ids=[6];task.robot.data.joint_pos[0,6]=.3
            task.carried_pose=lambda:(np.eye(4),np.eye(4),np.eye(4))
            task.timing_parameters=lambda:dict(actual_payload=True)
            task.physical_carried_relative=lambda:np.eye(4);task.held_relative_reference=np.eye(4)
            task.refresh_carried_model=Mock();task.check_held_arm_drift=Mock(return_value=0.)
            def loaded_factory(*args):
                snapshot=factory(*args)
                snapshot.sync_world=Mock()
                def plan(*a,**k):
                    snapshot.sync_world.assert_called_once()
                    return snapshot.select({})
                snapshot.plan_loaded_transfer=plan
                return snapshot
            bound=(object(),3)
            with patch('isaaclab_pipeline.grasp_foreground.detached_snapshot',side_effect=loaded_factory),patch(
                    'isaaclab_pipeline.grasp_piper_planning.bind_actual_loaded_preparation',return_value=bound) as shared:
                self.assertIs(plan_actual_loaded(task,dict(name='parcel',index=0),.12),bound)
            self.assertEqual(runtime.stage_timings[0]['stage'],'actual_loaded_planning')
            self.assertGreater(runtime.stage_timings[0]['steps'],0)
            task.refresh_carried_model.assert_called_once();shared.assert_called_once()
            task.check_held_arm_drift.assert_called()

    def test_held_arm_drift_aborts_before_sweeping_neighbours(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask,PhysicalGraspFailure
        with tempfile.TemporaryDirectory() as directory:
            q=np.zeros(6)
            task=SimpleNamespace(q=lambda:q.copy(),sim=SimpleNamespace(current_time=1.),cycle_dir=Path(directory))
            check=lambda stage:GraspSortingTask.check_held_arm_drift(task,np.zeros(6),stage)
            self.assertEqual(check('post_adsorb_settle'),0.)
            q[2]=.49
            with self.assertRaises(PhysicalGraspFailure):check('actual_loaded_planning_wait')
            report=json.loads((Path(directory)/'held_arm_drift.json').read_text())
            self.assertEqual(report['stage'],'actual_loaded_planning_wait');self.assertEqual(len(report['trace']),2)


if __name__=='__main__':unittest.main()
