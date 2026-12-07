import copy
from concurrent.futures import Future,CancelledError,ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_lookahead import detached_snapshot,plan_next_snapshot,SourceLookaheadDispatch
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class EmptyLookaheadFrameTests(unittest.TestCase):
    def test_empty_early_frame_is_discarded_without_raising_into_transport(self):
        with tempfile.TemporaryDirectory() as directory:
            future=Future();future.set_exception(RuntimeError(
                "Grasp perception failed: {'error': 'SAM3 produced no valid parcel point cloud; no GT'}"))
            pending=dict(valid=True,future=future,request=dict(id='cycle_008_capture_16',
                out_dir=str(Path(directory)/'perception_capture_16')))
            task=SimpleNamespace(pending_perception=pending,args=SimpleNamespace())
            self.assertIsNone(SourceLookaheadDispatch(task).prefetched_perception)
            self.assertFalse(pending['valid']);self.assertTrue(pending['perception_empty'])
            self.assertTrue((Path(directory)/'lookahead_perception_empty.json').exists())

    def test_other_worker_errors_still_surface(self):
        future=Future();future.set_exception(RuntimeError('worker protocol broken'))
        pending=dict(valid=True,future=future,request=dict(id='x',out_dir='/nonexistent/x'))
        prefetched=SourceLookaheadDispatch(SimpleNamespace(pending_perception=pending,
            args=SimpleNamespace())).prefetched_perception
        self.assertIs(prefetched['response_future'],future)


class LookaheadPlanningErrorTests(unittest.TestCase):
    def test_background_planner_fault_becomes_a_failed_lookahead_not_a_transport_stop(self):
        from isaaclab_pipeline.grasp_lookahead import PreparedFutureView
        with tempfile.TemporaryDirectory() as directory:
            future=Future();future.set_exception(RuntimeError('Incomplete batch approach collision result'))
            boxes=[dict(name='parcel_00',index=0)];release=[.1]*6
            task=SimpleNamespace(pending_perception=dict(planning_directory=directory),
                next_release_context=dict(joints=release),boxes=lambda:boxes,q=lambda:[0.]*6,
                cycle_dir=Path(directory))
            prepared=PreparedFutureView(future,task).result()
            self.assertIsNone(prepared['selected'][0])
            self.assertEqual(prepared['actual_boxes'],boxes);self.assertEqual(prepared['release_joints'],release)
            report=json.loads((Path(directory)/'lookahead_planning_error.json').read_text())
            self.assertIn('Incomplete batch approach',report['error'])

    def test_cancellation_and_unbound_views_still_raise(self):
        from isaaclab_pipeline.grasp_lookahead import PreparedFutureView
        cancelled=Future();cancelled.cancel()
        with self.assertRaises(CancelledError):PreparedFutureView(cancelled,SimpleNamespace()).result()
        failed=Future();failed.set_exception(RuntimeError('boom'))
        with self.assertRaisesRegex(RuntimeError,'boom'):PreparedFutureView(failed).result()


class DetachedLookaheadTests(unittest.TestCase):
    def test_snapshot_does_not_retain_live_robot_scene_or_mutable_state(self):
        with tempfile.TemporaryDirectory() as directory:
            joints=np.arange(6,dtype=float)*.1;frame=np.eye(4)
            boxes=[dict(name='parcel',index=0,center=[0.,0.,0.])]
            original=SimpleNamespace(robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.ones((1,12)))),
                scene=object(),sim=object(),parcels=object(),worker=object(),planner=SimpleNamespace(model_provenance={'hash':'same'}),
                arm_ids=list(range(6)),hand_ids=list(range(6,12)),
                args=SimpleNamespace(parcel_reposition=True),parameters=dict(a=[1]),
                failed_poses=[np.eye(4)],finished=set(),deferred=set(),contact_refinements={})
            snapshot=detached_snapshot(original,joints,boxes,frame,directory,threading.Event())
            self.assertIsNone(snapshot.scene);self.assertIsNone(snapshot.sim)
            self.assertIsNone(snapshot.planner);self.assertIsNone(snapshot.parcels)
            self.assertIsNone(snapshot.conveyor)
            self.assertIsNone(snapshot._piper_runtime)
            with self.assertRaisesRegex(RuntimeError,'cannot capture'):
                snapshot.piper_runtime()
            with self.assertRaisesRegex(RuntimeError,'cannot capture'):
                snapshot.step(1)
            self.assertFalse(snapshot.robot.data.joint_pos[0,6:].any())
            original.robot.data.joint_pos.zero_();joints[:]=9.;frame[0,3]=9.;boxes[0]['center'][0]=9.
            self.assertTrue(np.array_equal(snapshot.q(),np.arange(6)*.1))
            self.assertEqual(snapshot.frame()[0,3],0.)
            self.assertEqual(snapshot.boxes()[0]['center'][0],0.)
            snapshot.finished.add(3);snapshot.parameters['a'][0]=9
            self.assertEqual(original.finished,set());self.assertEqual(original.parameters['a'],[1])

    def test_worker_checks_next_instance_using_serial_perception_queue(self):
        ready=Future();resources=SimpleNamespace(planner=SimpleNamespace(detach_object=Mock(),
            check_state=Mock(return_value=(True,None))),hand=object(),dynamics=object())
        ready.set_result(resources)
        primary=Future();primary.set_result(dict(metadata=dict(distinct_instance_count=2,selected_instance_rank=0)))
        snapshot=SimpleNamespace(planning_cancel=threading.Event(),configure_pad_refiner=Mock(),
            select=Mock(side_effect=[None,dict(candidate=7,pregrasp=SimpleNamespace(positions=np.zeros((2,6))),
                contact=SimpleNamespace(positions=np.zeros((2,6))))]),sync_world=Mock(),boxes=lambda:[],q=lambda:np.zeros(6),
            frame=lambda:np.eye(4),cycle_dir=Path('/unused'))
        pending=dict(future=primary,request=dict(out_dir='/tmp/input',workspace_bounds_robot_m={}))
        worker=SimpleNamespace(request=Mock(return_value=dict(metadata=dict(selected_instance_rank=1))))
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as io:
            snapshot.cycle_dir=Path(directory)
            result=plan_next_snapshot(ready,snapshot,pending,io,worker)
        self.assertEqual(result['choice']['candidate'],7)
        self.assertEqual(result['request']['instance_rank'],1)
        self.assertIs(snapshot.planner,resources.planner)
        resources.planner.detach_object.assert_called_once()
        snapshot.configure_pad_refiner.assert_called_once()

    def test_cancelled_snapshot_never_selects(self):
        ready=Future();ready.set_result(SimpleNamespace(planner=SimpleNamespace(detach_object=Mock(),
            check_state=Mock(return_value=(True,None))),hand=None,dynamics=None))
        primary=Future();primary.set_result(dict(metadata=dict(distinct_instance_count=1)))
        cancel=threading.Event();cancel.set()
        snapshot=SimpleNamespace(planning_cancel=cancel,configure_pad_refiner=Mock(),select=Mock(),sync_world=Mock(),q=lambda:np.zeros(6))
        with self.assertRaises(CancelledError):
            plan_next_snapshot(ready,snapshot,dict(future=primary,request={}),None,None)
        snapshot.select.assert_not_called()

    def test_invalid_forecast_start_never_scans_candidates(self):
        ready=Future();ready.set_result(SimpleNamespace(planner=SimpleNamespace(detach_object=Mock(),
            check_state=Mock(return_value=(False,'world_collision'))),hand=None,dynamics=None))
        primary=Future();primary.set_result(dict(metadata=dict(distinct_instance_count=8)))
        snapshot=SimpleNamespace(planning_cancel=threading.Event(),configure_pad_refiner=Mock(),select=Mock(),sync_world=Mock(),
            q=lambda:np.zeros(6),frame=lambda:np.eye(4),boxes=lambda:[],cycle_dir=Path('/unused'))
        with tempfile.TemporaryDirectory() as directory:
            snapshot.cycle_dir=Path(directory)
            result=plan_next_snapshot(ready,snapshot,dict(future=primary,request={}),None,None)
            self.assertTrue((Path(directory)/'forecast_start_contact_exit.json').exists())
        self.assertIsNone(result['choice']);snapshot.select.assert_not_called()
        self.assertEqual(result['records'][0]['stage'],'forecast_start')

    def test_release_only_contact_allows_search_without_certifying_an_unchecked_route(self):
        planner=SimpleNamespace(detach_object=Mock(),release_departure_obstacle='released',
            check_state=Mock(return_value=(False,'world_collision')),
            check_release_departure_start=Mock(return_value=dict(search_allowed=True,
                execution_certified=False,full_curve_contact_exit_proof_required=True)))
        ready=Future();ready.set_result(SimpleNamespace(planner=planner,hand=None,dynamics=None))
        primary=Future();primary.set_result(dict(metadata=dict(distinct_instance_count=1)))
        with tempfile.TemporaryDirectory() as directory:
            snapshot=SimpleNamespace(planning_cancel=threading.Event(),configure_pad_refiner=Mock(),
                sync_world=Mock(),q=lambda:np.zeros(6),boxes=lambda:[],frame=lambda:np.eye(4),
                cycle_dir=Path(directory),drive_ids=[0],attached=None,
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                select=Mock(return_value=None))
            result=plan_next_snapshot(ready,snapshot,dict(future=primary,
                request=dict(workspace_bounds_robot_m={})),None,None)
        snapshot.select.assert_called_once()
        self.assertIsNone(result['choice'])
        self.assertTrue(result['records'][0]['search_allowed'])
        self.assertFalse(result['records'][0]['execution_certified'])

    def adoption_task(self,directory):
        box=dict(name='parcel',index=1,center=[0.,0.,0.],dimensions=[.1]*3,quaternion_wxyz=[1.,0.,0.,0.])
        positions=np.stack((np.zeros(6),np.full(6,.1)))
        choice=dict(target=box,width=.08,pregrasp=SimpleNamespace(positions=positions),
            contact=SimpleNamespace(positions=np.stack((positions[-1],positions[-1]+.01))))
        result=dict(wall_s=.2,records=[],choice=choice,boxes=[copy.deepcopy(box)],frame=np.eye(4),release_joints=np.zeros(6),
            response={},request={},directory=directory)
        future=Future();future.set_result(result)
        task=SimpleNamespace(ready_next_planning=dict(cycle=1,planning_future=future),
            cycle_dir=Path(directory),hold_arm_target=Mock(),boxes=lambda:[box],finished=set(),frame=lambda:np.eye(4),
            observation_current=Mock(return_value=True),prepare_pick_start=Mock(return_value=True),
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),drive_ids=[0],
            q=lambda:np.full(6,.001),planner=SimpleNamespace(check_states=lambda n,q:[True]*len(q),
                check_source_joint_limits=lambda *args:dict(passed=True)),
            closing_sweep_clear=Mock(return_value=(True,[])),preflight_loaded_transfer=Mock(return_value=(True,'clear')))
        return task,result

    def test_actual_start_is_reanchored_and_rechecked_before_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            task,result=self.adoption_task(directory)
            choice=GraspSortingTask.adopt_next_planning(task,1,0)
            self.assertTrue(np.array_equal(choice['pregrasp'].positions[0],task.q()))
            self.assertFalse(result['choice']['pregrasp'].positions[0].any())
            task.closing_sweep_clear.assert_called_once();task.preflight_loaded_transfer.assert_called_once()
            self.assertTrue(json.loads((Path(directory)/'next_planning_adoption.json').read_text())['adopted'])

    def test_changed_pickup_geometry_discards_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            task,result=self.adoption_task(directory)
            result['boxes'][0]['center'][0]=.02
            self.assertIsNone(GraspSortingTask.adopt_next_planning(task,1,0))
            task.observation_current.assert_not_called();task.preflight_loaded_transfer.assert_not_called()

    def test_changed_release_repairs_only_departure_not_the_selected_grasp(self):
        with tempfile.TemporaryDirectory() as directory:
            task,result=self.adoption_task(directory)
            checks=iter((True,False,True))
            task.planner.check_states=lambda names,values:[next(checks)]*len(values)
            route=np.stack((task.q(),result['choice']['pregrasp'].positions[-1]))
            task.joint_path=Mock(return_value=SimpleNamespace(success=True,status='repair_clear',positions=route))
            choice=GraspSortingTask.adopt_next_planning(task,1,0)
            self.assertIsNotNone(choice)
            task.joint_path.assert_called_once()
            self.assertIs(choice['contact'],result['choice']['contact'])
            report=json.loads((Path(directory)/'next_planning_adoption.json').read_text())
            self.assertEqual(report['actual_departure_repair_status'],'repair_clear')

    def test_confirmed_lift_refresh_cancels_occluded_snapshot_with_unique_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            early=Future();early.set_result(dict(ok=True))
            cancel=threading.Event();planning=Future();replacement=Future()
            request=dict(id='confirmed_capture_11',out_dir=str(Path(directory)/'perception_capture_11'))
            pending=dict(cycle=1,valid=True,request=dict(id='early_capture_10'),future=early,
                planning_future=planning,planning_cancel=cancel)
            task=SimpleNamespace(pending_perception=pending,prefetch_revision=11,
                capture=Mock(return_value=request),worker=SimpleNamespace(request=Mock()),
                executor=SimpleNamespace(submit=Mock(return_value=replacement)),sim=SimpleNamespace(current_time=3.),
                boxes=lambda:[])
            GraspSortingTask.refresh_confirmed_lift_perception(task)
            self.assertTrue(cancel.is_set());self.assertFalse(pending['valid'])
            task.capture.assert_called_once_with(1,revision=11)
            self.assertIs(task.pending_perception['future'],replacement)
            self.assertTrue(task.pending_perception['valid'])

    def source_scheduler(self,directory,choice):
        box=dict(name='remaining',index=1,center=[0.,0.,0.],dimensions=[.1]*3,
            quaternion_wxyz=[1.,0.,0.,0.])
        response=Future();response.set_result(dict(ok=True))
        planned=Future();planned.set_result(dict(choice=choice,boxes=[copy.deepcopy(box)],
            release_joints=np.zeros(6),records=[]))
        pending=dict(valid=True,cycle=1,future=response,planning_future=planned,
            request=dict(id='cycle_001',out_dir=str(Path(directory)/'perception')),
            capture_collision_snapshot=[copy.deepcopy(box)])
        task=SimpleNamespace(args=SimpleNamespace(physics_dt=.002),active_cycle=0,attached=0,
            parcels=SimpleNamespace(object_names=['held']),finished=set(),sim=SimpleNamespace(current_time=1.),
            boxes=lambda:[box],pending_perception=pending,
            next_release_context=dict(joints=np.zeros(6),object_pose=np.eye(4)),
            submit_next_planning_snapshot=Mock())
        return task,pending

    def test_source_scheduler_refreshes_completed_failure_while_still_carrying(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None)
            SourceLookaheadDispatch(task)._submit_next_pick_if_ready(0)
            self.assertFalse(pending['valid'])
            self.assertNotIn('planning_future',pending)
            self.assertEqual(task.next_release_context['refresh_count'],1)
            task.submit_next_planning_snapshot.assert_not_called()

    def test_pending_sensor_queues_without_waiting_or_duplicate_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None)
            pending.pop('planning_future');pending['future']=Future()
            dispatch=SourceLookaheadDispatch(task)
            self.assertTrue(dispatch.submit_sensor_pending_snapshot(0))
            task.submit_next_planning_snapshot.assert_called_once()
            self.assertFalse(pending['future'].done())
            pending['planning_future']=Future()
            self.assertFalse(dispatch.submit_sensor_pending_snapshot(0))
            task.submit_next_planning_snapshot.assert_called_once()

    def test_pending_sensor_does_not_queue_changed_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None)
            pending.pop('planning_future');pending['future']=Future()
            pending['capture_collision_snapshot'][0]['center'][0]=.02
            self.assertFalse(SourceLookaheadDispatch(task).submit_sensor_pending_snapshot(0))
            task.submit_next_planning_snapshot.assert_not_called()

    def test_source_scheduler_keeps_ready_plan_without_resubmission(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,dict(candidate=7))
            SourceLookaheadDispatch(task)._submit_next_pick_if_ready(0)
            self.assertTrue(pending['valid']);self.assertIn('planning_future',pending)
            task.submit_next_planning_snapshot.assert_not_called()

    def test_source_scheduler_rejects_stale_capture_before_launching_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None);pending.pop('planning_future')
            pending['capture_collision_snapshot'][0]['center'][0]=.02
            SourceLookaheadDispatch(task)._submit_next_pick_if_ready(0)
            self.assertFalse(pending['valid'])
            task.submit_next_planning_snapshot.assert_not_called()

    def test_source_scheduler_submits_the_existing_fresh_sensor_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None);pending.pop('planning_future')
            SourceLookaheadDispatch(task)._submit_next_pick_if_ready(0)
            self.assertTrue(pending['valid'])
            task.submit_next_planning_snapshot.assert_called_once()

    def test_source_snapshot_boundary_submits_only_frozen_private_state(self):
        with tempfile.TemporaryDirectory() as directory:
            task,pending=self.source_scheduler(directory,None);pending.pop('planning_future')
            task.frame=lambda:np.eye(4);task.lookahead_requests=[]
            task.executor=object();task.worker=object();task.planning_resources_future=object()
            task.planning_executor=SimpleNamespace(submit=Mock(return_value=Future()))
            snapshot=SimpleNamespace(finished=set())
            (Path(directory)/'next_plan_cycle_001').mkdir()
            with patch('isaaclab_pipeline.grasp_lookahead.detached_snapshot',return_value=snapshot) as freeze:
                GraspSortingTask.submit_next_planning_snapshot(task,task.next_release_context,{},task.boxes())
            freeze.assert_called_once()
            self.assertEqual(snapshot.finished,{0})
            self.assertIsNotNone(pending['initial_plan_future'])
            task.planning_executor.submit.assert_called_once()
