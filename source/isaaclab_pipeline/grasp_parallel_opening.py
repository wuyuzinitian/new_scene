"""Checked opening during unloaded departure, gated before the contact leg."""
import hashlib
import os
import time

import numpy as np
import torch

from .dynamics_client import source_cubic_path,cubic_collision_samples,DynamicsCurve
from .grasp_runtime_io import write_json
from .piper_asset import PIPER_ARM_JOINT_NAMES


def opening_sweep_enabled(task):
    return getattr(getattr(task,'args',None),'check_jaw_opening_sweep',True)


def disabled_opening_report(joints):
    rows=np.asarray(joints,dtype=float)
    if rows.shape!=(6,) or not np.isfinite(rows).all():
        raise ValueError('Finite Piper arm configuration required for opening request')
    return dict(passed=True,skipped=True,collision_sweep_checked=False,
        reason='simulation_opening_sweep_disabled',simulation_only=True,
        hardware_validated=False,arm_path_checks_unchanged=True,
        open_encoder_feedback_required=True)


def source_key(first,second):
    rows=np.ascontiguousarray(np.vstack([first.positions,second.positions[1:]]),dtype='<f8')
    return hashlib.sha256(rows.tobytes()).hexdigest()


def may_defer_opening(task,choice):
    if (os.environ.get('GRASP_PARALLEL_OPENING','0')!='1' or
            choice.get('planning_implementation')!='PiperSelectionRuntime' or
            getattr(task,'attached',None) is not None or
            getattr(task,'released_departure_target',None) is None):return False
    angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    target=float(task.robot.data.joint_pos_target[0,task.drive_ids[0]])
    return bool(np.isfinite([angle,target]).all() and .005<angle<=.7 and abs(target)<=1e-6)


def approach_prefix(first,second):
    """Slice coefficients of the JOINED cubic; never refit the first leg."""
    rows=np.vstack([first.positions,second.positions[1:]])
    knots,points,spline=source_cubic_path(rows,'natural')
    distance=np.max(abs(points-np.asarray(first.positions[-1])),axis=1)
    boundary=int(np.argmin(distance))
    if distance[boundary]>1e-6:raise ValueError('Precontact boundary missing from joined source')
    # Include one extra source interval to cover event-to-playback resampling.
    end=min(boundary+1,len(points)-1)
    return cubic_collision_samples(knots[:end+1],points[:end+1],spline.c[:,:end]),boundary


def timed_prefix(curve,elapsed):
    """Trim the existing timed cubic exactly, without extending to a later knot."""
    t=float(np.clip(elapsed,0.,curve.times[-1]))
    if t<=0.:return curve.positions[:1].copy()
    if t>=curve.times[-1]:return curve.collision_samples()
    i=int(np.clip(np.searchsorted(curve.times,t,side='right')-1,0,len(curve.grid)-2))
    dt=t-curve.times[i]
    s=float(np.clip(curve.grid[i]+curve.speeds[i]*dt+.5*curve.acceleration[i]*dt**2,0.,1.))
    if s<=0.:return curve.positions[:1].copy()
    end=int(np.searchsorted(curve.knots,s,side='left'))
    knots=np.r_[curve.knots[:end],s]
    rows=np.vstack([curve.positions[:end],curve.sample(t)[0]])
    return cubic_collision_samples(knots,rows,
        None if curve.spline_coefficients is None else curve.spline_coefficients[:,:end])


def prove_opening_departure(task,choice):
    began=time.perf_counter();angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    report=dict(passed=False,source_sha256=source_key(choice['pregrasp'],choice['contact']),
        initial_angle_rad=angle,contact_gate_required=True,angular_spacing_rad=.025,
        thresholds_changed=False)
    from .grasp_motor_control import aperture_motor_speed_limit
    from .piper_control_profiles import control_parameters
    from .grasp_piper_runtime import join_checked_paths
    if not opening_sweep_enabled(task):
        # Explicit simulation opt-out, not a geometric clearance certificate.
        report.update(disabled_opening_report(task.q()))
        # Closing-contact queries restore the measured (partly closed) angle.
        # The arm route and contact leg still use the full-open planning model.
        task.hand.set_angle(0.)
        report.update(opening_speed_rad_s=aperture_motor_speed_limit(task.robot._grasp_aperture_speed_m_s),
            runtime_opening_policy='encoder_feedback_only',wall_s=time.perf_counter()-began)
        report['passed']=bool(np.isfinite(angle) and .005<angle<=.7)
        if not report['passed']:report['reason']='opening_interval_changed'
        write_json(task.cycle_dir/'parallel_opening_proof.json',report)
        return report
    slack=.05
    step=report['angular_spacing_rad']
    low=-.005;high=min(.725,angle+slack)
    angles=np.linspace(low,high,max(2,int(np.ceil((high-low)/step))+1))
    try:
        if not np.isfinite(angle) or not .005<angle<=.7:
            report['reason']='opening_interval_changed';return report
        measured=np.asarray(task.q())
        reference_ok=source_reference_matches(task,choice,measured)
        report['checked_command_reference_preserved']=reference_ok
        if np.max(abs(measured-choice['pregrasp'].positions[0]))>.005 and not reference_ok:
            report['reason']='moving_hand_source_requires_no_start_bridge';return report
        joined,_=join_checked_paths(choice['pregrasp'],choice['contact'])
        parameters=control_parameters(task.timing_parameters(),getattr(task.args,'piper_control_mode','acceleration'))
        parameters['path_interpolation']='natural'
        if not task.prepare_plan_timing(joined,'parallel_opening_arm',parameters=parameters):
            report['reason']='arm_timing_rejected';return report
        curve=DynamicsCurve(joined.prepared_dynamics['values'])
        boundary=int(np.argmin(np.max(abs(curve.positions-choice['pregrasp'].positions[-1]),axis=1)))
        if np.max(abs(curve.positions[boundary]-choice['pregrasp'].positions[-1]))>1e-6:
            report['reason']='missing_timed_precontact_boundary';return report
        times=curve.waypoint_times(curve.positions)
        speed=aperture_motor_speed_limit(task.robot._grasp_aperture_speed_m_s)
        report.update(source_boundary=boundary,opening_speed_rad_s=speed,angle_slack_rad=slack,
            timed_arm_source=True,source_bridge_allowed=False,
            minimum_angle_rad=low,maximum_angle_rad=high,angles_rad=angles.tolist(),checks=[])
        limit=min(boundary+1,len(curve.positions)-1)
        for value in angles:
            # Each angular cell covers only the time-prefix where the fingers
            # may still occupy it. Opening ahead of schedule remains covered.
            cutoff=(angle+slack-max(0.,value-step))/speed
            end_time=float(times[limit] if value<=slack+step else min(times[limit],max(0.,cutoff)))
            prefix=timed_prefix(curve,end_time)
            prefix=np.vstack([measured,.5*(measured+prefix[0]),prefix])
            task.hand.set_angle(float(value))
            proof=check_opening_curve(task,prefix)
            report['checks'].append(dict(angle_rad=float(value),prefix_samples=len(prefix),
                prefix_end_time_s=end_time,proof=proof))
            if not proof['passed']:
                report['reason']='changing_hand_curve_rejected';return report
        choice['pregrasp'].prepared_dynamics=joined.prepared_dynamics
        report['prepared_timing_request_key']=joined.prepared_dynamics.get('request_key')
        report.update(passed=True,reason='timed_opening_corridor_checked')
        return report
    finally:
        task.hand.set_angle(0.)
        report['wall_s']=time.perf_counter()-began
        write_json(task.cycle_dir/'parallel_opening_proof.json',report)


def source_reference_matches(task,choice,measured):
    """Use exactly the shared executor's no-bridge certificate, not a new tolerance."""
    reference=getattr(choice['pregrasp'],'command_start_reference',None)
    if reference is None:return False
    from .command_continuity import checked_reference_matches
    positions=np.vstack([choice['pregrasp'].positions,choice['contact'].positions[1:]])
    data=task.robot.data;ids=task.arm_ids
    return checked_reference_matches(reference,PIPER_ARM_JOINT_NAMES,positions,measured,
        data.joint_pos_target[0,ids].cpu().numpy(),data.joint_vel_target[0,ids].cpu().numpy())


def check_opening_curve(task,prefix):
    """Refine only a released-parcel proxy rejection using the existing hull proof."""
    proof=task.planner.check_execution_curve(PIPER_ARM_JOINT_NAMES,prefix,())
    refiner=getattr(task.planner,'grasp_pad_refiner',None)
    checker=getattr(task.planner,'check_recovery_curve',None)
    if (proof.get('passed') or proof.get('reason')!='contact_penetration_increased' or
            proof.get('obstacle')!=getattr(task,'released_departure_target',None) or
            not getattr(refiner,'refine_neighbors',False) or not callable(checker)):
        return proof
    refined=checker(PIPER_ARM_JOINT_NAMES,prefix,getattr(task,'contact_links',()))
    return dict(refined,native_release_proxy_rejection=proof,
        exact_hull_recheck=True,thresholds_changed=False)


def playback_controls(task,choice):
    certificate=choice.get('parallel_opening_certificate')
    if certificate is None:return None,None
    if certificate.get('passed') is not True or certificate['source_sha256']!=source_key(
            choice['pregrasp'],choice['contact']):
        raise RuntimeError('Parallel opening proof does not match execution source')
    unchecked=certificate.get('collision_sweep_checked') is False
    if unchecked and opening_sweep_enabled(task):
        raise RuntimeError('Unchecked opening requires explicit simulation opt-out')
    active=[True]
    started=[None]
    def command(angle,velocity):
        values=task.robot.data.joint_pos.new_tensor
        task.robot.set_joint_position_target(values([[angle]]),joint_ids=task.drive_ids)
        task.robot.set_joint_velocity_target(values([[velocity]]),joint_ids=task.drive_ids)
    def guard():
        if not active[0]:return
        now=float(task.sim.current_time)
        if started[0] is None:started[0]=now
        elapsed=max(0.,now-started[0])
        desired=max(0.,certificate['initial_angle_rad']-certificate['opening_speed_rad_s']*elapsed)
        angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
        outside=(not unchecked and (angle<certificate['minimum_angle_rad'] or
            angle>min(certificate['maximum_angle_rad'],desired+certificate['angle_slack_rad'])))
        if not np.isfinite(angle) or outside:
            command(0.,0.)
            task.stop_arm()
            raise RuntimeError('Measured opening left the checked hand interval')
        future=elapsed+float(getattr(getattr(task,'_piper_runtime',None),'dt',getattr(task.args,'physics_dt',.01)))
        target=max(0.,certificate['initial_angle_rad']-certificate['opening_speed_rad_s']*future)
        command(target,-certificate['opening_speed_rad_s'] if target>0. else 0.)
    def gate():
        angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
        passed=bool(np.isfinite(angle) and abs(angle)<=.005)
        write_json(task.cycle_dir/'parallel_opening_contact_gate.json',dict(passed=passed,
            measured_angle_rad=angle,feedback_tolerance_rad=.005,fixed_dwell_s=0.))
        if not passed:
            command(0.,0.)
            task.stop_arm()
            raise RuntimeError('Hand did not open before the checked contact leg')
        active[0]=False
        command(0.,0.)
        task.hand.set_angle(angle)
        return dict(ok=True)
    return guard,gate
