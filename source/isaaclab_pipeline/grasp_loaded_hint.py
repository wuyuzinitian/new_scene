"""Jaw sensor schemas around Piper's original asynchronous loaded-route hints."""
import copy
import os
from pathlib import Path
from concurrent.futures import Future
import threading
import time
from types import SimpleNamespace

import numpy as np

from .grasp_lookahead import detached_snapshot,bind_planning_resources
from .grasp_runtime_io import write_json
from .lookahead import ProgressiveLoadedHint,completed_loaded_route,loaded_hint_completion_summary
from .piper_asset import PIPER_ARM_JOINT_NAMES


def loaded_hint_query(resources,snapshot,choice,initial,consumed):
    if os.environ.get('GRASP_PROFILE_LOADED','0')!='1':
        return prepare_hint(resources,snapshot,choice,initial,consumed)
    import cProfile
    import pstats
    profiler=cProfile.Profile()
    try:
        return profiler.runcall(prepare_hint,resources,snapshot,choice,initial,consumed)
    finally:
        stats=pstats.Stats(profiler)
        rows=[]
        for (path,line,name),(primitive,calls,own,cumulative,_) in stats.stats.items():
            rows.append(dict(file=path,line=line,function=name,calls=calls,
                own_s=own,cumulative_s=cumulative))
        write_json(snapshot.cycle_dir/'cpu_profile.json',dict(total_s=stats.total_tt,
            functions=sorted(rows,key=lambda row:-row['cumulative_s'])[:60]))


def forecast_loaded_release_boxes(boxes,finished,frame,start,contact):
    """Source-style belt forecast, for speculative collision geometry only."""
    from .motion_profiles import joint_travel_time_hint
    from .piper_asset import PIPER_JOINT_SPEED_LIMITS_RAD_S
    from .scene2_conveyor import SCENE2_CONVEYOR_ADVANCE_SPEED_M_S
    horizon=float(joint_travel_time_hint(np.asarray(start),np.asarray(contact),
        PIPER_JOINT_SPEED_LIMITS_RAD_S,np.full(6,5.)))
    velocity=np.asarray(frame)[:3,:3].T@np.array([SCENE2_CONVEYOR_ADVANCE_SPEED_M_S,0.,0.])
    if not np.isfinite(horizon) or horizon<0. or not np.isfinite(velocity).all():
        raise ValueError('Invalid released-parcel motion forecast')
    projected=copy.deepcopy(boxes);names=[]
    for box in projected:
        if box['index'] in finished:
            box['center']=(np.asarray(box['center'])+velocity*horizon).tolist()
            names.append(box['name'])
    return projected,dict(obstacle_names=names,velocity_m_s=velocity.tolist(),horizon_s=horizon,
        scope='speculative belt forecast only; actual world and loaded path rechecked after contact',
        collision_checks_disabled=False,uses_future_measurements=False)


def prepare_hint(resources_future,snapshot,choice,initial,consumed):
    from .grasp_source_planning import JawPiperSelection,LearnedCandidate
    resources=resources_future.result()
    if resources.planner.model_provenance!=snapshot.expected_model_provenance:
        raise RuntimeError('Loaded hint model differs from execution model')
    bind_planning_resources(snapshot,resources)
    snapshot.sync_world()
    target=choice['target'];contact=np.asarray(choice['contact'].positions[-1])
    # Resource reuse clears this binding. Loaded source-hull checks need the
    # same selected target identity as the measured post-close planner.
    if snapshot.pad_refiner is not None:snapshot.pad_refiner.set_target(target)
    candidate=LearnedCandidate(choice['candidate'],choice['score'],np.asarray(choice['pose']).copy(),
        target['name'],choice['observed_target_box'],dict(supported=True),copy.deepcopy(choice['predicted_pad_contact']))
    runner=JawPiperSelection(snapshot,[],target,np.empty((0,3)),choice['observed_target_box'])
    runner.current_candidate=candidate
    from types import SimpleNamespace
    runner.current_contact=SimpleNamespace(selected_goal=contact)
    runner.lookahead_planner=runner.planner
    world=runner.planner_world()
    def publish(result):
        if not initial.done():initial.set_result(copy.deepcopy(result))
        write_json(snapshot.cycle_dir/'initial_completion.json',loaded_hint_completion_summary(result))
    with runner.loaded_query_scope(),runner.closed_tool():
        result=runner.prepare_scene2_loaded_route_hint(world,PIPER_ARM_JOINT_NAMES,contact,
            target['name'],target,candidate.normal,np.asarray(choice['planned_lift_delta_m']),
            initial_hint_callback=publish,refinement_stop_requested=consumed.is_set)
    write_json(snapshot.cycle_dir/'final_completion.json',loaded_hint_completion_summary(result))
    return result


def start_loaded_hint(task,choice):
    """Submit before approach; neither submission nor hint consumption waits."""
    previous=getattr(task,'source_loaded_hint',None)
    if previous is not None:
        previous.mark_consumed()
        # The single loaded-plan worker must not stay busy with a stale parcel.
        cancel=getattr(previous,'planning_cancel',None)
        if cancel is not None:cancel.set()
    task.source_loaded_hint=None
    if (choice.get('planning_implementation')!='PiperSelectionRuntime' or
            getattr(task.args,'piper_precommit_delivery',False) or
            not getattr(task.args,'piper_loaded_route_hints',True) or task.planning_executor is None):
        return None
    prepared=getattr(task,'prestarted_loaded_hint',None)
    task.prestarted_loaded_hint=None
    if prepared is not None:
        if prepared['key']==loaded_hint_key(choice):
            task.source_loaded_hint=prepared['hint']
            write_json(task.cycle_dir/'loaded_hint_prestart_adoption.json',dict(
                adopted=True,target=choice['target']['name'],fresh_query_started=False,
                actual_state_validation_still_required=True))
            return prepared['hint']
        prepared['hint'].mark_consumed()
        prepared['hint'].planning_cancel.set()
    hint=submit_loaded_hint(task,choice,task.boxes(),task.frame(),task.cycle_dir/'loaded_hint')
    task.source_loaded_hint=hint
    return hint


def loaded_hint_key(choice):
    return (choice['target']['name'],int(choice.get('candidate',-1)),
        str(choice.get('perception_predictions','')),
        np.asarray(choice['pose'],dtype='<f8').tobytes(),
        np.asarray(choice['contact'].positions[-1],dtype='<f8').tobytes())


def prestart_loaded_hint(task,result):
    """Main-thread submission from an immutable next-pick result; never execute it."""
    # Concurrent next-transfer search regressed native end-to-end waits; opt in
    # only for controlled experiments, not normal execution.
    if os.environ.get('GRASP_PRESTART_NEXT_LOADED_HINT','0')!='1':return
    choice=result.get('choice')
    if (choice is None or choice.get('planning_implementation')!='PiperSelectionRuntime'
            or not getattr(task.args,'piper_loaded_route_hints',True)
            or getattr(task.args,'piper_precommit_delivery',False)
            or getattr(task,'loaded_hint_executor',None) is None):
        return
    key=loaded_hint_key(choice);previous=getattr(task,'prestarted_loaded_hint',None)
    active=getattr(task,'source_loaded_hint',None)
    if (active is not None and getattr(active,'query_key',None)==key and
            not active.consumed.is_set()):
        return
    if previous is not None:
        if previous['key']==key:return
        previous['hint'].mark_consumed();previous['hint'].planning_cancel.set()
    hint=submit_loaded_hint(task,choice,result['boxes'],result['frame'],
        Path(result['directory'])/'next_loaded_hint')
    task.prestarted_loaded_hint=dict(key=key,hint=hint)


def maybe_prestart_loaded_hint(task):
    if os.environ.get('GRASP_PRESTART_NEXT_LOADED_HINT','0')!='1':return
    pending=getattr(task,'pending_perception',None)
    if pending is None or not pending.get('valid'):return
    # The adopted frame can remain in pending_perception during its approach.
    # It is not another next-pick request after its hint has been consumed.
    if pending.get('cycle',-1)<=getattr(task,'active_cycle',-1):return
    for name in ('initial_plan_future','planning_future'):
        future=pending.get(name)
        if future is not None and future.done() and not future.cancelled() and future.exception() is None:
            result=future.result()
            if result.get('choice') is not None:
                prestart_loaded_hint(task,result)
                return


def submit_loaded_hint(task,choice,boxes,frame,directory):
    initial=Future();consumed=threading.Event();cancel=threading.Event()
    refinement_stop=threading.Event()
    stop_signal=SimpleNamespace(is_set=lambda:consumed.is_set() or refinement_stop.is_set())
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    forecast=None
    if (os.environ.get('GRASP_LOADED_RELEASE_FORECAST','1')=='1' and
            getattr(task,'finished',None)):
        boxes,forecast=forecast_loaded_release_boxes(boxes,task.finished,frame,task.q(),
            choice['contact'].positions[-1])
    snapshot=detached_snapshot(task,choice['contact'].positions[-1],boxes,frame,directory,cancel)
    snapshot.source_loaded_hint=None
    carrying=getattr(task,'attached',None)
    if carrying is not None and carrying!=choice['target'].get('index'):
        snapshot.finished.add(carrying)
    executor=getattr(task,'loaded_hint_executor',None) or task.planning_executor
    resources=(task.loaded_hint_resources_future if getattr(task,'loaded_hint_executor',None) is not None
        else task.planning_resources_future)
    final=executor.submit(loaded_hint_query,resources,snapshot,
        copy.deepcopy(choice),initial,stop_signal)
    hint=ProgressiveLoadedHint(final,initial,consumed)
    hint.query_key=loaded_hint_key(choice)
    hint.refinement_stop=refinement_stop
    hint.target_name=choice['target']['name']
    hint.submitted_monotonic=time.perf_counter()
    hint.planning_cancel=cancel
    task.loaded_hint_requests.append(hint)
    write_json(directory/'submission.json',dict(target=choice['target']['name'],
        submitted_before_approach=True,execution_started=False,
        submitted_while_carrying=getattr(task,'attached',None) is not None,
        implementation='PiperSelectionRuntime.prepare_scene2_loaded_route_hint',
        initial_result_never_waits=True,private_solver=True,
        released_motion_prediction=forecast,source_hulls_bound_to_forecast=forecast is not None,
        isolated_from_next_pick_queue=getattr(task,'loaded_hint_executor',None) is not None))
    return hint


def cancel_pending_loaded_hint(task,target):
    """Never hold a real grip waiting for speculative geometry to finish."""
    hint=getattr(task,'source_loaded_hint',None)
    if hint is None or getattr(hint,'target_name',None)!=target['name']:
        return
    cached,_=completed_loaded_route(hint,target['name'])
    if cached is not None or hint.final_future.done():
        return
    began=time.perf_counter()
    hint.mark_consumed()
    cancel=getattr(hint,'planning_cancel',None)
    if cancel is not None:cancel.set()
    cancelled_before_start=hint.final_future.cancel()
    task.source_loaded_hint=None
    write_json(task.cycle_dir/'pending_loaded_hint_cancelled.json',dict(
        target=target['name'],wait_s=0.,cancelled_before_start=cancelled_before_start,
        cancellation_requested=True,inflight_gpu_kernel_may_finish=True,
        actual_state_validation_still_required=True,wall_s=time.perf_counter()-began))


def retain_pending_loaded_hint(task,target):
    """Match Piper: a late result can still win during actual loaded search."""
    if os.environ.get('GRASP_RETAIN_PENDING_LOADED_HINT','0')!='1':
        cancel_pending_loaded_hint(task,target)
        return
    hint=getattr(task,'source_loaded_hint',None)
    if hint is None or getattr(hint,'target_name',None)!=target['name']:
        return
    cached,readiness=completed_loaded_route(hint,target['name'])
    write_json(task.cycle_dir/'pending_loaded_hint_retained.json',dict(
        target=target['name'],readiness=readiness,ready=cached is not None,
        cancelled=False,wait_s=0.,late_completion_available_to_actual_compiler=True,
        actual_state_validation_still_required=True))


def retire_loaded_hint_after_actual_route(task,target):
    """Cancel the losing prediction only AFTER an actual route is accepted."""
    hint=getattr(task,'source_loaded_hint',None)
    if hint is None or getattr(hint,'target_name',None)!=target['name']:
        return
    hint.mark_consumed()
    cancel=getattr(hint,'planning_cancel',None)
    if cancel is not None:cancel.set()
    hint.final_future.cancel()
    write_json(task.cycle_dir/'loaded_hint_retired_after_actual_route.json',dict(
        target=target['name'],actual_route_accepted=True,wait_s=0.,
        cancellation_requested=True,execution_checks_preserved=True))


def reuse_loaded_hint(task,target):
    from .grasp_piper_planning import bind_actual_loaded_preparation
    hint=getattr(task,'source_loaded_hint',None)
    cached,readiness=completed_loaded_route(hint,target['name'])
    report=dict(backend='piper_reuse_loaded_preparation',hint_readiness=readiness,
        fresh_search_started=False,waited_for_hint=False)
    if cached is None:
        write_json(task.cycle_dir/'loaded_hint_adoption.json',report)
        return None
    # Freeze this completed result before actual-state validation. Continuing
    # speculative refinement now only competes with the measured-state binder;
    # a rejected result already requires fresh actual-state planning below.
    stop=getattr(hint,'refinement_stop',None)
    if stop is not None:stop.set()
    report['refinement_stopped_before_actual_validation']=stop is not None
    result=bind_actual_loaded_preparation(task,cached,target,report)
    if result is not None:hint.mark_consumed()
    else:
        # A measured-state rejection must not re-enter the actual-state
        # compiler through its speculative handoff on the next fallback.
        task.source_loaded_hint=None
        cancel=getattr(hint,'planning_cancel',None)
        if cancel is not None:cancel.set()
        report['rejected_hint_removed_from_actual_fallback']=True
    write_json(task.cycle_dir/'loaded_hint_adoption.json',report)
    return result
