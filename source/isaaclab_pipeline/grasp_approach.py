"""Coarse-clear staging followed by an independently checked precise insertion."""
from concurrent.futures import CancelledError
import time

import numpy as np

from .curobo_planner import PlannedTrajectory
from .dynamics_client import source_cubic_collision_samples
from .geometry import quat_wxyz_to_matrix
from .grasp_runtime_signals import raise_pending_interrupt
from .piper_asset import PIPER_ARM_JOINT_NAMES


def coarse_clear_states(planner,joint_names,positions):
    """Query the raw planner model without changing any obstacle activation."""
    with planner._motion_gen_lock:
        previous=getattr(planner,'grasp_pad_refiner',None)
        try:
            planner.grasp_pad_refiner=None
            return np.asarray(planner.check_states(joint_names,positions),dtype=bool)
        finally:
            planner.grasp_pad_refiner=previous


def anchor_joint_polyline(positions,maximum_joint_step_rad=.001):
    """Add linear anchors; the new cubic still needs independent checking."""
    values=np.asarray(positions,dtype=float)
    if (values.ndim!=2 or len(values)<2 or not np.isfinite(values).all() or
            not np.isfinite(maximum_joint_step_rad) or maximum_joint_step_rad<=0.):
        raise ValueError('Finite joint polyline and positive anchor spacing required')
    blocks=[]
    for first,last in zip(values[:-1],values[1:]):
        count=max(1,int(np.ceil(np.max(abs(last-first))/maximum_joint_step_rad)))
        blocks.append(np.linspace(first,last,count+1)[:-1])
    result=np.vstack((*blocks,values[-1:]))
    return result[np.r_[True,np.linalg.norm(np.diff(result,axis=0),axis=1)>1.e-9]]


def staged_grasp_approach(task,start,goal,*,allow_trajopt=True):
    from .grasp_execution import write_json
    names=tuple(PIPER_ARM_JOINT_NAMES);planner=task.planner
    failed=PlannedTrajectory(False,'NO_CHECKED_STAGED_APPROACH',names)
    report=dict(passed=False,attempts=[],source_start_joints_rad=np.asarray(start),
        source_goal_joints_rad=np.asarray(goal),coarse_far_check_uses_full_world=True)
    began=time.perf_counter()
    try:
        refiner=getattr(task,'pad_refiner',None)
        if refiner is None or refiner.target is None or getattr(task,'attached',None) is not None:
            report['reason']='Requires active precise target and unloaded hand'
            return failed,report
        position,quaternion=planner.tcp_pose(names,goal)
        position=np.asarray(position,dtype=float)
        axis=quat_wxyz_to_matrix(quaternion)[:,2]
        for distance in (.03,.06,.10):
            raise_pending_interrupt()
            if getattr(task,'planning_cancel',None) is not None and task.planning_cancel.is_set():
                raise CancelledError('Staged approach superseded')
            # Solve outward from the selected near IK so reversing the line
            # preserves its exact branch at the contact-path junction.
            outward=planner.plan_cartesian_line_interpolated(names,goal,position-distance*axis,
                quaternion,minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.002)
            row=dict(standoff_m=distance,line_status=outward.status)
            report['attempts'].append(row)
            if not outward.success:continue
            if tuple(outward.joint_names)!=names:
                row['reason']='Unexpected insertion joint order';continue
            insertion=np.asarray(outward.positions,dtype=float)[::-1].copy()
            if not np.allclose(insertion[-1],goal,atol=1.e-6,rtol=0.):
                row['reason']='Line does not preserve selected near IK branch';continue
            row['coarse_far_clear']=bool(np.all(coarse_clear_states(planner,names,insertion[:1])))
            if not row['coarse_far_clear']:continue
            approach=task.joint_path(start,insertion[0],allow_trajopt=allow_trajopt)
            row['far_approach_status']=approach.status
            if not approach.success:continue
            if tuple(approach.joint_names)!=names:
                row['reason']='Unexpected far approach joint order';continue
            values=np.asarray(approach.positions,dtype=float)
            if (not np.allclose(values[0],start,atol=1.e-6,rtol=0.) or
                    not np.allclose(values[-1],insertion[0],atol=1.e-6,rtol=0.)):
                row['reason']='Far path does not join measured start and exact insertion';continue
            combined=np.vstack((values,insertion[1:]))
            strategy='native_join'
            samples=source_cubic_collision_samples(combined,maximum_joint_step_rad=.005,
                interpolation='natural')
            checked=np.asarray(planner.check_states(names,samples),dtype=bool)
            row.update(cubic_samples=len(samples),cubic_clear=bool(np.all(checked)),
                failed_sample_indices=np.flatnonzero(~checked))
            if not np.all(checked):
                # A join is a NEW source curve. Do not accept two clear legs
                # as proof that their natural-cubic join is also clear.
                combined=anchor_joint_polyline(combined)
                strategy='polyline_anchored_join'
                samples=source_cubic_collision_samples(combined,maximum_joint_step_rad=.005,
                    interpolation='natural')
                checked=np.asarray(planner.check_states(names,samples),dtype=bool)
                row['anchored_join']=dict(maximum_joint_step_rad=.001,source_points=len(combined),
                    cubic_samples=len(samples),cubic_clear=bool(np.all(checked)),
                    failed_sample_indices=np.flatnonzero(~checked))
                if not np.all(checked):continue
            plan=PlannedTrajectory(True,'COARSE_STAGED_PRECISE_INSERTION',names,
                positions=combined,selected_goal=combined[-1])
            row['timing_passed']=task.prepare_plan_timing(plan,'staged_unloaded_approach')
            if not row['timing_passed']:continue
            report.update(passed=True,selected_standoff_m=distance,
                selected_source_strategy=strategy,
                fixed_orientation_cartesian_waypoints=True,exact_near_branch_preserved=True)
            return plan,report
        return failed,report
    finally:
        report['wall_s']=time.perf_counter()-began
        write_json(task.cycle_dir/'staged_pregrasp.json',report)
