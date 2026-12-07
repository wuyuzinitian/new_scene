"""Tool adapters for Piper's original loaded-route compiler and reuse policy."""
from types import SimpleNamespace
import hashlib
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .candidate_reachability import reachable_candidate_ids
from .curobo_planner import PlannedTrajectory
from .dynamics_client import source_cubic_collision_samples
from .extraction_routes import (preflight_loaded_route,reuse_loaded_preparation,
    optimize_loaded_extraction,workspace_lift_displacements)
from .geometry import invert_transform,pose_matrix,matrix_to_quat_wxyz
from .grasp_release import release_centers_world,release_center_is_safe
from .grasp_route_reuse import load_selected_route
from .grasp_runtime_io import write_json
from .piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_JOINT_SPEED_LIMITS_RAD_S
from .scene2_conveyor import SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M


def enabled(task):
    return getattr(getattr(task,'args',None),'planning_backend','legacy')=='piper'


def configure_planner(planner):
    from .grasp_release_refinement import install
    install(planner)
    # Fresh isolated planners have not called attach/detach yet. The shared
    # proof signature requires an explicit empty payload even before that.
    if not hasattr(planner,'_attached_payload_box'):
        planner._attached_payload_box=None
    planner.reuse_loaded_collision_proofs=True
    planner.reuse_unloaded_collision_proofs=True
    planner.motion_reference_speed_limits=np.asarray(PIPER_JOINT_SPEED_LIMITS_RAD_S,dtype=float)
    planner.motion_reference_acceleration_limits=np.full(6,5.)
    if os.environ.get('GRASP_PROGRESSIVE_RELEASE_COLLISION','0')=='1':
        from .grasp_batch_approach import check_paths
        planner.release_path_feasibility_checker=check_paths
    else:planner.release_path_feasibility_checker=None


def cancel_superseded_planning(task,cycle):
    """A committed foreground choice supersedes this cycle's private search."""
    pending=getattr(task,'ready_next_planning',None)
    if pending is None or pending['cycle']>cycle:return
    cancel=pending.get('planning_cancel')
    if cancel is not None:cancel.set()
    future=pending.get('planning_future')
    if future is not None:future.cancel()
    task.ready_next_planning=None
    write_json(task.cycle_dir/'superseded_background_planning.json',dict(
        cycle=cycle,superseded_cycle=pending['cycle'],reason='foreground_choice_committed',
        cancellation_requested=True,waited_for_worker=False))


def ready_background_choice(task):
    pending=getattr(task,'ready_next_planning',None)
    if pending is None:return None
    initial=pending.get('initial_plan_future');final=pending['planning_future']
    future=initial if initial is not None and initial.done() else final
    if not future.done():return None
    from .grasp_execution import GraspSortingTask
    return GraspSortingTask.adopt_next_planning(task,pending['cycle'],0)


def reachable_original_ids(poses,reference):
    candidates=[SimpleNamespace(source_index=i,pregrasp_m=p[:3,3]-.015*p[:3,2],
        tcp_contact_m=p[:3,3],orientations_wxyz=[matrix_to_quat_wxyz(p[:3,:3])]) for i,p in enumerate(poses)]
    return reachable_candidate_ids(candidates,reference)


class PackagePlanningBudget:
    """Piper select_plan's per-package soft budget, checked between queries."""
    def __init__(self,seconds=3.,clock=time.perf_counter):
        if not np.isfinite(seconds) or seconds<=0.:raise ValueError('Positive planning budget required')
        self.clock=clock;self.started=clock();self.seconds=min(3.,float(seconds));self.recorded=False

    def exhausted(self,records,target):
        elapsed=self.clock()-self.started
        if elapsed<self.seconds:return False
        if not self.recorded:
            records.append(dict(stage='package_planning_budget_exhausted',target=target,
                budget_s=self.seconds,elapsed_s=elapsed,
                source_policy='piper_select_plan_soft_package_budget'))
            self.recorded=True
        return True

    def exclude_model_wait(self,seconds):
        if not np.isfinite(seconds) or seconds<0.:raise ValueError('Nonnegative model wait required')
        self.started+=float(seconds)


class PlanningPassBudget(PackagePlanningBudget):
    """The source's ten-second total search budget, not a motion deadline."""
    def __init__(self,clock=time.perf_counter):
        super().__init__(clock=clock);self.seconds=10.

    def exhausted(self,records,target=None):
        exhausted=super().exhausted(records,target)
        if exhausted and not records:
            records.append(dict(stage='planning_pass_budget_exhausted',target=target,
                budget_s=self.seconds,elapsed_s=self.clock()-self.started))
        if exhausted and records and records[-1].get('stage')=='package_planning_budget_exhausted':
            records[-1].update(stage='planning_pass_budget_exhausted',
                source_policy='piper_select_plan_soft_total_budget')
        return exhausted


def admit_closing_pairs(task,expanded,pairs,records,target_name):
    """The jaw equivalent of suction's collision-valid contact endpoint screen."""
    from .grasp_progress import report_progress
    from .grasp_runtime_signals import raise_pending_interrupt
    from .candidate_reachability import admitted_candidate_ids
    checked={};eligible=0;began=time.perf_counter()
    for item,pair in zip(expanded,pairs):
        raise_pending_interrupt()
        if getattr(task,'planning_cancel',None) is not None and task.planning_cancel.is_set():
            from concurrent.futures import CancelledError
            raise CancelledError('Jaw admission superseded')
        budget=getattr(task,'package_planning_budget',None)
        if budget is not None and budget.exhausted(records,target_name):break
        pass_budget=getattr(task,'planning_pass_budget',None)
        if pass_budget is not None and pass_budget.exhausted(records,target_name):break
        if not pair['success']:continue
        branches=[]
        report_progress(task,'jaw_contact_admission',candidate=int(item[0]))
        for branch in pair.get('pair_candidates',[])[:3]:
            contact=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                branch['joint_positions'],item[1][:3,3],matrix_to_quat_wxyz(item[1][:3,:3]),
                minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
            row=dict(stage='jaw_admission_contact',candidate=item[0],status=contact.status)
            records.append(row)
            if not contact.success:continue
            samples=source_cubic_collision_samples(contact.positions,interpolation='natural')
            if not all(task.planner.check_states(PIPER_ARM_JOINT_NAMES,samples)):
                row['reason']='contact_cubic_collision';continue
            safe,sweep=task.closing_sweep_clear(contact.positions[-1],target_name)
            row.update(closing_sweep_passed=safe)
            if safe:
                branches.append(dict(branch,_checked_contact_plan=contact,_checked_closing_sweep=sweep,
                    _checked_contact_cubic_samples=len(samples)))
        checked[item[0]]=dict(success=bool(branches),pair_candidates=branches)
        if branches:
            eligible+=1
            if eligible>=5:break
    ordered=[SimpleNamespace(source_index=item[0],orientations_wxyz=[None]) for item in expanded]
    admitted=admitted_candidate_ids(ordered,{(index,0):pair for index,pair in checked.items()})
    keep=[i for i,item in enumerate(expanded) if item[0] in admitted]
    records.append(dict(stage='jaw_contact_admission',wall_s=time.perf_counter()-began,
        admitted_candidate_ids=sorted(admitted),screened_candidates=len(checked),
        source_policy='piper_top_five_after_tool_contact_collision_screen'))
    return keep,[checked[expanded[i][0]] for i in keep]


def prepare_candidate_approach(task,start,branches,records,candidate,*,allow_trajopt=True):
    """Select an approach branch before authorizing any loaded-route search."""
    if not branches:return None
    began=time.perf_counter()
    plan=task.planner.plan_joint_goal_candidates_interpolated(
        PIPER_ARM_JOINT_NAMES,start,[row['joint_positions'] for row in branches],
        minimum_duration_s=1.1,maximum_joint_speed_rad_s=5.)
    records.append(dict(candidate=candidate,stage='pregrasp_branch_batch',
        branch_count=len(branches),status=plan.status,wall_s=time.perf_counter()-began,
        source_policy='piper_select_plan_batch_approach_before_contact_and_loaded_route'))
    if plan.success:
        index=next((int(row['selected_candidate_index']) for row in (plan.ik_candidates or [])
            if 'selected_candidate_index' in row),None)
        if index is None:
            index=next((i for i,row in enumerate(branches) if np.allclose(
                plan.positions[-1],row['joint_positions'],atol=1.e-6,rtol=0.)),None)
        if index is None or not 0<=index<len(branches):
            raise RuntimeError('Batch approach lost its paired contact branch')
    else:
        if not allow_trajopt:return None
        # One source-style native fallback, not a second custom staged search.
        # Keep the paired endpoint so a different IK branch cannot silently
        # inherit the previous branch's contact/closing proof.
        index=0;goal=np.asarray(branches[index]['joint_positions'])
        began=time.perf_counter()
        budget=getattr(task,'package_planning_budget',None)
        if budget is not None and budget.exhausted(records,None):return None
        pass_budget=getattr(task,'planning_pass_budget',None)
        if pass_budget is not None and pass_budget.exhausted(records):return None
        plan=task.joint_path(start,goal)
        records.append(dict(candidate=candidate,stage='pregrasp_trajopt_fallback',
            status=plan.status,wall_s=time.perf_counter()-began))
        if not plan.success:return None
    branch=branches[index]
    if (tuple(plan.joint_names)!=tuple(PIPER_ARM_JOINT_NAMES) or
            not np.allclose(plan.positions[0],start,atol=1.e-6,rtol=0.) or
            not np.allclose(plan.positions[-1],branch['joint_positions'],atol=1.e-6,rtol=0.)):
        raise RuntimeError('Approach changed its measured start or paired contact endpoint')
    return dict(branch,_checked_pregrasp_plan=plan)


def await_existing_next_plan(task,index,attempt):
    """Reuse the isolated next-pick queue; GPU search racing is opt-in."""
    pending=getattr(task,'ready_next_planning',None)
    if not enabled(task) or pending is None or pending['cycle']!=index or attempt:return
    import os
    race=getattr(task.args,'race_next_plan',os.environ.get('GRASP_RACE_NEXT_PLAN','0')=='1')
    submitted=pending.get('planning_submitted_monotonic')
    budget=min(3.,float(getattr(task.args,'suction_plan_total_timeout',10.)))
    bounded_wait=bool(race and submitted is not None and time.perf_counter()-submitted<budget)
    if not race or bounded_wait:
        from concurrent.futures import Future,InvalidStateError
        final=pending['planning_future'];initial=pending.get('initial_plan_future');ready=Future()
        def publish(done):
            if ready.done():return
            try:result=done.result()
            except BaseException as error:
                if done is not final:return
                try:ready.set_exception(error)
                except InvalidStateError:pass
            else:
                if done is not final and result.get('choice') is None:return
                try:ready.set_result(result)
                except InvalidStateError:pass
        if initial is not None:initial.add_done_callback(publish)
        final.add_done_callback(publish)
        began=time.perf_counter()
        origin=pending.get('perception_submitted_monotonic')
        def relative(name):
            value=pending.get(name)
            return None if origin is None or value is None else value-origin
        def publish_actual_race():
            if bounded_wait and not ready.done() and time.perf_counter()-submitted>=budget:
                try:ready.set_result(dict(actual_state_race=True))
                except InvalidStateError:pass
        try:
            value,wait_s,steps=task.piper_runtime()._await_planner_while_rendering(ready,'lookahead_endpoint_wait',
                **({'step_hook':publish_actual_race} if bounded_wait else {}))
            outcome=('background_pending_actual_state_race' if value.get('actual_state_race')
                else 'existing_result_ready')
        except Exception as error:
            if not ready.done():raise
            wait_s=time.perf_counter()-began;steps=None;outcome=type(error).__name__
        write_json(task.cycle_dir/'existing_planning_wait.json',dict(cycle=index,wall_s=wait_s,
            steps=steps,outcome=outcome,duplicate_foreground_search_started=False,isolated_queue=True,
            race_enabled=bool(race),existing_package_budget_s=budget,
            timeline_from_perception_submit_s=dict(perception_done=relative('perception_done_monotonic'),
                planning_submitted=relative('planning_submitted_monotonic'),
                endpoint_wait_began=None if origin is None else began-origin,
                planning_ready=relative('planning_ready_monotonic'))))
        return
    from .grasp_foreground import checked_hint_available
    ready=checked_hint_available(pending)
    write_json(task.cycle_dir/'existing_planning_wait.json',dict(
        cycle=index,wall_s=0.,steps=0,
        outcome='checked_hint_ready' if ready else 'background_pending_actual_state_race',
        speculative_work_preserved=True,actual_state_fallback_allowed=not ready))


def concatenate(label,first,second):
    from .grasp_piper_runtime import join_checked_paths
    chain,_=join_checked_paths(first,second)
    chain.status=label
    chain.selected_goal=np.asarray(chain.positions[-1]).copy()
    return chain


class LoadedToolAdapter:
    """Keep the shared planning algorithm; map only intentional tool contacts."""
    def __init__(self,planner,contact_links,cancel=None,cache_release_ik=False):
        self.planner=planner;self.contact_links=tuple(contact_links);self.cancel=cancel
        self.release_ik_cache={} if cache_release_ik else None
        self.release_ik_stats=dict(queries=0,cache_hits=0)

    def check_cancel(self):
        from .grasp_runtime_signals import raise_pending_interrupt
        raise_pending_interrupt()
        if self.cancel is not None and self.cancel.is_set():
            from concurrent.futures import CancelledError
            raise CancelledError('Private Piper planning superseded')

    def __getattr__(self,name):
        value=getattr(self.planner,name)
        if callable(value) and name.startswith(('plan_','check_','analytic_')):
            def query(*args,**kwargs):
                self.check_cancel()
                return value(*args,**kwargs)
            return query
        return value

    def plan_contact_escape_interpolated(self,*args,**kwargs):
        self.check_cancel()
        kwargs.setdefault('contact_link_names',self.contact_links)
        return self.planner.plan_contact_escape_interpolated(*args,**kwargs)

    def check_attached_transfer(self,*args,**kwargs):
        self.check_cancel()
        kwargs.setdefault('contact_link_names',self.contact_links)
        return self.planner.check_attached_transfer(*args,**kwargs)

    def analytic_batch_goal_candidates(self,names,start,positions,quaternions):
        self.check_cancel()
        cache=self.release_ik_cache
        # A fixed sub-2pi range has one admissible equivalent of each analytic
        # solution. Only ranking, not endpoint feasibility, depends on start.
        fixed_branches=(cache is not None and all(
            self.planner.joint_limits[name][1]-self.planner.joint_limits[name][0]<2*np.pi
            for name in names))
        if not fixed_branches:
            return self.planner.analytic_batch_goal_candidates(names,start,positions,quaternions)
        key=(tuple(names),np.ascontiguousarray(positions,dtype='<f8').tobytes(),
            np.ascontiguousarray(quaternions,dtype='<f8').tobytes())
        self.release_ik_stats['queries']+=1
        if key not in cache:
            cache[key]=self.planner.analytic_batch_goal_candidates(names,start,positions,quaternions)
        else:self.release_ik_stats['cache_hits']+=1
        result=[]
        for group in cache[key]:
            rows=[]
            for original in group:
                row=dict(original)
                cost=float(np.sum((np.asarray(row['joint_positions'])-start)**2))
                row.update(continuity_cost=cost,score=cost+row.get('limit_penalty',0.))
                rows.append(row)
            result.append(sorted(rows,key=lambda row:row['score']))
        return result


def release_options(task,tool,local,index):
    # GraspGen's tool approach is +Z; suction's +X orientation generator
    # must not be applied to the jaw TCP. Keep the current attitude first.
    rotations=[tool[:3,:3]]
    for axis in ('x','y'):
        for angle in (.35,-.35,.7,-.7,1.05,-1.05):
            rotations.append(tool[:3,:3]@Rotation.from_euler(axis,angle).as_matrix())
    rotations.extend(Rotation.from_euler('z',yaw).as_matrix()@np.diag([1.,-1.,-1.])
        for yaw in np.linspace(0.,2*np.pi,8,endpoint=False))
    inverse=invert_transform(task.frame())
    dimensions=np.asarray(task.assets[index].dimensions_m)
    options=[]
    for index,rotation in enumerate(rotations):
        extent=abs(task.frame()[:3,:3]@rotation@local[:3,:3])@dimensions/2
        centers=release_centers_world(dimensions,extent,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M)
        if centers and getattr(getattr(task,'args',None),'jaw_release_search','fixed')=='fixed':
            # One low-precision belt location, like Piper; heights remain
            # payload-aware. The old XY grid is diagnostic-only.
            xy=min(centers,key=lambda center:np.linalg.norm(center[:2]-[.42,-.16]))[:2]
            centers=[center for center in centers if np.array_equal(center[:2],xy)]
        for center in centers:
            point=(inverse@np.r_[center,1.])[:3]-rotation@local[:3,3]
            options.append(dict(release_position=point,predrop_position=point,
                drop_quaternion_wxyz=matrix_to_quat_wxyz(rotation),drop_roll_index=index))
    return options,[matrix_to_quat_wxyz(r) for r in rotations]


def split_preparation(result):
    chain=result['drop_plan_result']['optimized_loaded_chain']
    boundary=len(result['trajectory'].positions)-1
    values=np.asarray(chain.positions)
    if not 1<=boundary<len(values)-1:raise ValueError('Invalid shared loaded-route checkpoint')
    def segment(q):
        return PlannedTrajectory(True,'PIPER_SHARED_CHECKED_SOURCE',tuple(chain.joint_names),
            positions=q.copy(),velocities=np.gradient(q,chain.interpolation_dt,axis=0),
            selected_goal=q[-1].copy(),interpolation_dt=chain.interpolation_dt)
    first,last=segment(values[:boundary+1]),segment(values[boundary:])
    first.prepared_loaded_route=dict(transport=last,continuous=chain,lift_boundary=boundary,
        timing_deferred=True,attempts=result.get('extraction_attempts',[]),preparation=result)
    return first


def compile_loaded_route(task,target,*,start=None,tool=None,obj=None,parameters=None,
                         hand_angle=None,rise_m=None,label_prefix='',first_lift_only=False,lift_choice=None):
    if getattr(task.args,'grasp_insertion_mode','backoff')=='original':
        from .grasp_source_planning import compile_actual_loaded_source
        return compile_actual_loaded_source(task,target,start=start,tool=tool,obj=obj,parameters=parameters,
            hand_angle=hand_angle,rise_m=rise_m,label_prefix=label_prefix,first_lift_only=first_lift_only,
            lift_choice=lift_choice)
    began=time.perf_counter()
    if start is None:start=task.q();tool,obj,_=task.carried_pose()
    local=invert_transform(tool)@obj
    rise=float(getattr(task.args,'lift_rise_m',.12) if rise_m is None else rise_m)
    if not np.isfinite(rise) or rise<=0.:raise ValueError('Finite positive lift required')
    options,orientations=release_options(task,tool,local,target['index'])
    lift_options=[]
    center=(tool@local)[:3,3]+[0.,0.,rise]
    for axis in ('x','y'):
        for angle in (.35,-.35,.7,-.7,1.05,-1.05):
            rotation=tool[:3,:3]@Rotation.from_euler(axis,angle).as_matrix()
            lift_options.append(dict(position=center-rotation@local[:3,3],
                quaternion=matrix_to_quat_wxyz(rotation)))
    release_cache={}
    def releases_for_lift(q):
        from .extraction_routes import payload_release_options
        lifted=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,q))
        key=tuple(np.round(lifted[:3,:3].ravel(),5))
        if key not in release_cache:
            fixtures=[box for name,box in task.planner._collision_cuboids.items() if name in (
                'feed_slope','conveyor_section_a','conveyor_section_b','slope_stop',
                'robot_platform','robot_platform_pedestal','ground')]
            release_cache[key]=payload_release_options(
                release_options(task,lifted,local,target['index'])[0],
                task.planner._attached_payload_box,fixtures,require_supported_center=True)
        return release_cache[key]
    checker=task.planner.motion_gen.world_collision
    flags=checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
    original_flags=[(name,bool(flags[i])) for i,name in enumerate(checker._env_obbs_names[0]) if name]
    closed=(float(task.robot.data.joint_pos[0,task.drive_ids[0]]) if hand_angle is None else float(hand_angle))
    opening_cache={};opening_stats=dict(queries=0,cache_hits=0)
    def goal_clear(q):
        key=np.ascontiguousarray(q,dtype='<f8').tobytes()
        opening_stats['queries']+=1
        if key in opening_cache:
            opening_stats['cache_hits']+=1
            return opening_cache[key]
        end=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,q))
        object_pose=task.frame()@end@local
        extent=abs(object_pose[:3,:3])@np.asarray(task.assets[target['index']].dimensions_m)/2
        if not release_center_is_safe(object_pose[:3,3],task.assets[target['index']].dimensions_m,
                extent,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M):
            opening_cache[key]=False;return False
        try:
            for angle in np.linspace(closed,0.,max(2,int(np.ceil(abs(closed)/.05))+1)):
                task.hand.set_angle(float(angle))
                if not all(task.planner.check_states(PIPER_ARM_JOINT_NAMES,[q])):
                    opening_cache[key]=False;return False
            opening_cache[key]=True;return True
        finally:task.hand.set_angle(closed)
    result=None
    try:
        adapter=LoadedToolAdapter(task.planner,task.contact_links,getattr(task,'planning_cancel',None),
            cache_release_ik=True)
        result=preflight_loaded_route(adapter,PIPER_ARM_JOINT_NAMES,start,target['name'],
            [np.asarray(tool[:3,3])+[0.,0.,rise]],options,(),concatenate,
            PIPER_JOINT_SPEED_LIMITS_RAD_S,np.full(6,5.),.10,
            maximum_efficiency=2.25,interpolation='natural',defer_timing=True,
            release_orientations=orientations,allow_repair=not first_lift_only,goal_clear=goal_clear,
            separated_tool_axis=2,preserve_release_poses=True,
            lift_pose_options=lift_options,prepared_release_option_factory=releases_for_lift)
        if not result['success']:
            status=('DEFERRED_ALTERNATE_LIFT_SEARCH' if first_lift_only else result['status'])
            return PlannedTrajectory(False,status,tuple(PIPER_ARM_JOINT_NAMES))
        return split_preparation(result)
    finally:
        task.planner.set_obstacle_states(original_flags)
        write_json(task.cycle_dir/f'{label_prefix}loaded_pair_search.json',dict(
            target=target['name'],backend='piper_shared_preflight_loaded_route',
            passed=bool(result and result['success']),first_lift_only=first_lift_only,
            start_joints_rad=np.asarray(start),planned_lift_rise_m=rise,
            attempts=[] if result is None else result.get('extraction_attempts',[]),
            joint_space_queries=0 if result is None else result.get('joint_space_queries',0),
            lift_endpoint_screen=None if result is None else result.get('lift_endpoint_screen'),
            release_opening_cache=opening_stats,
            release_ik_cache=adapter.release_ik_stats,
            wall_s=time.perf_counter()-began))


def store_preflight(task,target,joints,local,angle,plan,report):
    pair=plan.prepared_loaded_route;transport=pair['transport']
    source=task.cycle_dir/'loaded_transfer_preflight.npz'
    np.savez(source,lift_positions=plan.positions,transport_positions=transport.positions,
        predicted_object_from_tool=local,hand_angle_rad=angle,joint_names=np.asarray(PIPER_ARM_JOINT_NAMES))
    report.update(passed=True,checked_before_physical_grip=True,lift_checked=True,transport_checked=True,
        target=target['name'],start_joints_rad=np.asarray(joints),source_paths=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        lift_end_joints_rad=plan.positions[-1],predicted_hand_angle_rad=angle,
        reason='PIPER_SHARED_COMPLETE_ROUTE_CHECKED',timing_deferred_to_actual_payload=True)
    return True,report['reason']


def revalidate_preflight(task,choice,target):
    """Reuse the ready shared route; never rerun candidate/lift/transport search."""
    began=time.perf_counter();report=dict(passed=False,prediction_only=True,search_started=False,
        backend='piper_reuse_loaded_preparation')
    original=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    try:
        values,boundary,_=load_selected_route(choice,PIPER_ARM_JOINT_NAMES)
        start=np.asarray(choice['contact'].positions[-1]);width=choice['width']
        angle=float(np.interp(width,task.jaw_gaps[::-1],task.jaw_angles[::-1]))
        task.hand.set_angle(angle)
        if not task.planner.attach_object(PIPER_ARM_JOINT_NAMES,start,target['name']):
            return False,'PREDICTED_PAYLOAD_ATTACH_FAILED'
        chain=PlannedTrajectory(True,'CACHED_PIPER_COMPLETE_ROUTE',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values,selected_goal=values[-1])
        lift=PlannedTrajectory(True,'CACHED_PIPER_LIFT_CHECKPOINT',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values[:boundary+1],selected_goal=values[boundary])
        cached=dict(target=target['name'],preparation=dict(success=True,trajectory=lift,
            drop_plan_result=dict(optimized_loaded_chain=chain)))
        result,proof=reuse_loaded_preparation(LoadedToolAdapter(task.planner,task.contact_links),cached,
            PIPER_ARM_JOINT_NAMES,start,target['name'],PIPER_JOINT_SPEED_LIMITS_RAD_S,np.full(6,5.),
            minimum_lift_m=.10,collision_positions=lambda q:source_cubic_collision_samples(q,interpolation='natural'),
            defer_timing=True,interpolation='natural')
        report['reuse_proof']=proof
        if result is None:return False,proof.get('reason','PREDICTED_CACHE_REJECTED')
        tool=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,start))
        local=invert_transform(tool)@pose_matrix(target['center'],target['quaternion_wxyz'])
        return store_preflight(task,target,start,local,angle,split_preparation(result),report)
    finally:
        task.planner.detach_object();task.hand.set_angle(original)
        task.planner.enable_obstacle(target['name'],True)
        report['wall_s']=time.perf_counter()-began
        write_json(task.cycle_dir/'loaded_transfer_preflight.json',report)


def bind_actual_loaded_preparation(task,cached,target,report):
    """One actual-state binding for a cached route or a freshly computed fallback."""
    report['source_lift_corner_blend']=((cached.get('preparation',{}).get('drop_plan_result') or {})
        .get('extraction_route_comparison') or {}).get('blend')
    if task.attached!=target['index']:
        report['reason']='wrong_actual_payload';return None
    result,proof=reuse_loaded_preparation(LoadedToolAdapter(task.planner,task.contact_links),cached,
        PIPER_ARM_JOINT_NAMES,task.q(),target['name'],PIPER_JOINT_SPEED_LIMITS_RAD_S,np.full(6,5.),
        minimum_lift_m=.10,collision_positions=lambda q:source_cubic_collision_samples(q,interpolation='natural'),
        defer_timing=True,interpolation='natural')
    report['minimum_actual_rigid_lift_m']=.10
    report['actual_loaded_reuse']=proof
    if result is None:
        report['reason']=proof.get('reason','actual_source_rejected');return None
    chain=result['drop_plan_result']['optimized_loaded_chain']
    boundary=len(result['trajectory'].positions)-1
    end=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,chain.positions[-1]))
    _,_,local=task.carried_pose();released=task.frame()@end@local
    dimensions=np.asarray(task.assets[target['index']].dimensions_m)
    extent=abs(released[:3,:3])@dimensions/2
    report['actual_release_center_world_m']=released[:3,3]
    if not release_center_is_safe(released[:3,3],dimensions,extent,
            SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M):
        report['reason']='actual_payload_outside_release_region';return None
    opening=task.opening_sweep_at(chain.positions[-1]);report['opening_sweep']=opening
    if not opening['passed']:
        report['reason']='actual_release_opening_collision';return None
    if not task.prepare_plan_timing(chain,'reused_loaded_chain',parameters=task.timing_parameters()):
        report['reason']='actual_dynamics_infeasible';return None
    report.update(passed=True,reason='shared_actual_source_retimed',lift_boundary=boundary)
    return chain,boundary


def reuse_actual_preflight(task,choice):
    """Piper's measured-start repair with the actual closed hand and held payload."""
    began=time.perf_counter();target=choice['target']
    report=dict(passed=False,backend='piper_reuse_loaded_preparation',fresh_search_started=False,
        target=target['name'],payload_source='measured_closed_hand_and_actual_object_transform')
    try:
        values,boundary,provenance=load_selected_route(choice,PIPER_ARM_JOINT_NAMES)
        report.update(provenance)
        chain=PlannedTrajectory(True,'CHECKED_PRE_CLOSE_CHAIN',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values,selected_goal=values[-1])
        lift=PlannedTrajectory(True,'CHECKED_PRE_CLOSE_LIFT',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values[:boundary+1],selected_goal=values[boundary])
        cached=dict(target=target['name'],preparation=dict(success=True,trajectory=lift,
            drop_plan_result=dict(optimized_loaded_chain=chain)))
        return bind_actual_loaded_preparation(task,cached,target,report)
    finally:
        report['wall_s']=time.perf_counter()-began
        write_json(task.cycle_dir/'preflight_route_reuse.json',report)


def refine_ready_choice(task,choice):
    """Piper's optional route improvement after the initial checked hint is ready."""
    import copy
    if task.planning_cancel.is_set():return None
    values,boundary,_=load_selected_route(choice,PIPER_ARM_JOINT_NAMES)
    target=choice['target'];start=np.asarray(choice['contact'].positions[-1])
    angle=float(np.interp(choice['width'],task.jaw_gaps[::-1],task.jaw_angles[::-1]))
    original=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    directory=task.cycle_dir;began=time.perf_counter()
    try:
        task.hand.set_angle(angle)
        if not task.planner.attach_object(PIPER_ARM_JOINT_NAMES,start,target['name']):return None
        lift=PlannedTrajectory(True,'INITIAL_CHECKED_LIFT',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values[:boundary+1],selected_goal=values[boundary])
        delivery=PlannedTrajectory(True,'INITIAL_CHECKED_DELIVERY',tuple(PIPER_ARM_JOINT_NAMES),
            positions=values[boundary:],selected_goal=values[-1])
        parameters=task.predicted_grasp_timing(start,target,choice['width'])
        def rank(q,names):
            _,report=task.dynamics.compute(q,names,parameters)
            return report
        adapter=LoadedToolAdapter(task.planner,task.contact_links,task.planning_cancel)
        tcp,_=task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,start)
        route=optimize_loaded_extraction(adapter,lift,delivery,target['name'],(),
            [np.asarray(tcp)+delta for delta in workspace_lift_displacements(tcp,.12)],
            concatenate,PIPER_JOINT_SPEED_LIMITS_RAD_S,np.full(6,5.),2.25,
            minimum_lift_m=.10,candidate_count=6,blend_half_window=24,
            collision_positions=lambda q:source_cubic_collision_samples(q,interpolation='natural'),
            interpolation='natural',timing_evaluator=rank,
            refinement_stop_requested=task.planning_cancel.is_set,allow_delivery_roll=False)
        if task.planning_cancel.is_set() or not route['changed']:return None
        result=dict(success=True,trajectory=route['lift'],
            drop_plan_result=dict(optimized_loaded_chain=route['chain']))
        task.cycle_dir=directory/'refined';task.cycle_dir.mkdir(parents=True,exist_ok=True)
        if not task.prepare_plan_timing(route['chain'],'refined_complete_preflight',parameters=parameters):return None
        tool=pose_matrix(*task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,start))
        local=invert_transform(tool)@pose_matrix(target['center'],target['quaternion_wxyz'])
        report=dict(backend='piper_optimize_loaded_extraction',comparison=route['report'],
            wall_s=time.perf_counter()-began,combined_predicted_timing_checked=True)
        store_preflight(task,target,start,local,angle,split_preparation(result),report)
        write_json(task.cycle_dir/'loaded_transfer_preflight.json',report)
        result=copy.copy(choice)
        result['loaded_transfer_preflight']=str(task.cycle_dir/'loaded_transfer_preflight.json')
        result['prepared_route_stage']='refined'
        return result
    finally:
        task.planner.detach_object();task.hand.set_angle(original);task.cycle_dir=directory

