"""Immutable foreground queries using Piper's original physics/render wait loop."""
import copy
from concurrent.futures import CancelledError,Future
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_lookahead import detached_snapshot
from .grasp_piper_planning import cancel_superseded_planning,ready_background_choice
from .grasp_runtime_io import write_json
from .grasp_runtime_signals import raise_pending_interrupt


class ForegroundSnapshotStale(RuntimeError):
    pass


def checked_hint_available(pending):
    if pending is None:return False
    initial=pending.get('initial_plan_future');final=pending['planning_future']
    for future in (initial,final):
        if future is None or not future.done() or future.cancelled():continue
        if future.exception() is None and future.result().get('choice') is not None:return True
    return False


def solver_snapshot(task,directory,cancel):
    from .grasp_progress import TaskProgress
    snapshot=detached_snapshot(task,task.q(),task.boxes(),task.frame(),directory,cancel)
    snapshot.robot.data.joint_pos[0,task.hand_ids]=task.robot.data.joint_pos[0,task.hand_ids].detach().cpu()
    snapshot.planner=task.planner;snapshot.hand=task.hand;snapshot.dynamics=task.dynamics
    snapshot.pad_refiner=task.pad_refiner
    snapshot.args.parcel_reposition=getattr(task.args,'parcel_reposition',False)
    snapshot.progress=TaskProgress(directory)
    return snapshot


def select_foreground(task,response,request):
    """Solvers use a frozen copy; only the simulation thread reads live Isaac data."""
    from .grasp_execution import GraspSortingTask
    began=time.perf_counter();cancel=threading.Event()
    directory=task.cycle_dir
    if checked_hint_available(getattr(task,'ready_next_planning',None)):
        hint=ready_background_choice(task)
        if hint is not None:
            write_json(directory/'foreground_planning.json',dict(
                reused_ready_hint=True,query_started=False,wait_s=0.,
                wall_s=time.perf_counter()-began))
            return hint
    # The main solver is exclusively borrowed until the future completes;
    # its source-hull cache has no live Isaac dependencies.
    snapshot=solver_snapshot(task,directory,cancel)
    task.active_foreground_cancel=cancel
    listening=threading.Event();listening.set();notified=threading.Event()
    def notify_checked_hint(done):
        if listening.is_set() and checked_hint_available(pending):
            notified.set();cancel.set()
    pending=getattr(task,'ready_next_planning',None)
    if pending is not None:
        for name in ('initial_plan_future','planning_future'):
            source=pending.get(name)
            if source is not None:source.add_done_callback(notify_checked_hint)
    def query():
        if cancel.is_set():raise CancelledError('Checked hint ready before actual-state query started')
        return snapshot.select(response)
    def poll_ready_hint():
        raise_pending_interrupt()
        pending=getattr(task,'ready_next_planning',None)
        if checked_hint_available(pending):cancel.set()
    future=task.foreground_executor.submit(query)
    interrupted_by_hint=False
    try:
        try:
            choice,wait_s,steps=task.piper_runtime()._await_planner_while_rendering(
                future,'foreground_grasp_planning',step_hook=poll_ready_hint)
        except CancelledError:
            interrupted_by_hint=True;choice=None;wait_s=time.perf_counter()-began;steps=None
    except BaseException:
        cancel.set()
        # Never restore solver buffers while their query is still running.
        try:future.result()
        except BaseException:pass
        raise
    finally:
        listening.clear()
        task.active_foreground_cancel=None
        task.sync_world()
    from .grasp_reposition import cache_reposition_observation
    for index,observation in snapshot.reposition_observations.items():
        cache_reposition_observation(task.reposition_observations,index,copy.deepcopy(observation))
    task.contact_refinements=copy.deepcopy(snapshot.contact_refinements)
    write_json(directory/'foreground_planning.json',dict(
        backend='PiperTaskRuntime._await_planner_while_rendering',
        immutable_snapshot=True,simulation_thread_used_for_solving=False,
        wall_s=time.perf_counter()-began,wait_s=wait_s,steps=steps,
        hint_ready_callback=notified.is_set(),
        superseded_by_ready_hint=interrupted_by_hint))
    hint=ready_background_choice(task)
    if hint is not None:return hint
    if interrupted_by_hint:
        raise ForegroundSnapshotStale('Ready hint was rejected; refresh the actual-state query')
    if choice is None:return None
    result=dict(choice=choice,response=response,request=copy.deepcopy(request),
        boxes=snapshot.boxes(),frame=snapshot.frame(),release_joints=snapshot.q(),
        records=[],directory=str(directory),wall_s=time.perf_counter()-began)
    ready=Future();ready.set_result(result)
    pending=getattr(task,'ready_next_planning',None)
    task.ready_next_planning=dict(cycle=task.active_cycle,planning_future=ready,
        planning_cancel=threading.Event())
    path=directory/'next_planning_adoption.json'
    if path.exists():path.replace(directory/'rejected_lookahead_adoption.json')
    try:
        adopted=GraspSortingTask.adopt_next_planning(task,task.active_cycle,0)
    finally:
        task.ready_next_planning=pending
        if path.exists():path.replace(directory/'foreground_plan_adoption.json')
    if adopted is None:
        raise ForegroundSnapshotStale('Physical scene changed during foreground planning')
    cancel_superseded_planning(task,task.active_cycle)
    return adopted


def plan_actual_loaded(task,target,rise_m=None,choice=None):
    """The rare post-close fallback uses the same responsive Piper wait loop."""
    from .grasp_execution import PhysicalGraspFailure
    from .grasp_encoder_closure import hand_closed_empty
    from .grasp_piper_planning import bind_actual_loaded_preparation
    began=time.perf_counter();cancel=threading.Event();directory=task.cycle_dir
    snapshot=solver_snapshot(task,directory/'actual_loaded_fallback',cancel)
    tool,obj,_=task.carried_pose();start=task.q();parameters=task.timing_parameters()
    angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    task.active_foreground_cancel=cancel
    def held_state():
        raise_pending_interrupt()
        relative=task.physical_carried_relative()
        shift=np.linalg.norm(relative[:3,3]-task.held_relative_reference[:3,3])
        turn=Rotation.from_matrix(relative[:3,:3].T@task.held_relative_reference[:3,:3]).magnitude()
        empty=hand_closed_empty(float(task.robot.data.joint_pos[0,task.drive_ids[0]]))
        if empty or shift>.035 or turn>.35:
            raise PhysicalGraspFailure('Grip lost during actual loaded planning')
        reference=getattr(task,'held_arm_reference_q',None)
        task.check_held_arm_drift(start if reference is None else reference,'actual_loaded_planning_wait')
    def query():
        # Rebind the exclusively borrowed solver to this immutable CLOSED
        # snapshot, not the world/source hulls preceding finger closure.
        snapshot.sync_world()
        return snapshot.plan_loaded_transfer(target,
            start=start,tool=tool,obj=obj,parameters=parameters,hand_angle=angle,rise_m=rise_m,
            **({'lift_choice':copy.deepcopy(choice)} if choice is not None else {}))
    future=task.foreground_executor.submit(query)
    report=dict(passed=False,backend='PiperTaskRuntime._await_planner_while_rendering',
        immutable_snapshot=True,physical_attachment=False,closed_collision_snapshot_rebound=True)
    try:
        plan,wait_s,steps=task.piper_runtime()._await_planner_while_rendering(
            future,'actual_loaded_planning',step_hook=held_state)
        report.update(wait_s=wait_s,steps=steps,planner_status=plan.status)
        if not plan.success:raise PhysicalGraspFailure(f'Actual closed-grip lift has no checked path: {plan.status}',
            extraction_failed=True)
        task.refresh_carried_model(target,'actual_loaded_fallback_model')
        result=bind_actual_loaded_preparation(task,
            dict(target=target['name'],preparation=plan.prepared_loaded_route['preparation']),target,report)
        if result is None:raise PhysicalGraspFailure(f'Actual loaded fallback changed: {report.get("reason")}',
            extraction_failed=True)
        from .grasp_loaded_hint import retire_loaded_hint_after_actual_route
        retire_loaded_hint_after_actual_route(task,target)
        return result
    except BaseException:
        cancel.set()
        try:future.result()
        except BaseException:pass
        raise
    finally:
        task.active_foreground_cancel=None
        report['wall_s']=time.perf_counter()-began
        trace=getattr(task,'held_arm_drift_trace',None) or []
        report['maximum_held_arm_drift_rad']=max((row['max_drift_rad'] for row in trace),default=None)
        write_json(directory/'actual_loaded_fallback.json',report)
