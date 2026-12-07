"""Physical parallel-jaw tool adapter for the preserved Piper task runtime."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import copy
import os
import threading
import time

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .curobo_planner import PlannedTrajectory
from .geometry import invert_transform
from .grasp_asset import GRIPPER_JOINTS
from .grasp_runtime_io import write_json
from .grasp_runtime_signals import raise_pending_interrupt
from .piper_asset import PIPER_ARM_JOINT_NAMES
from .piper_task_runtime import (PiperTaskRuntime,UPSTREAM_SHA256,UPSTREAM_METHOD_SHA256,PIPER_RETRY_LIMITS,
    PIPER_EXECUTION_CALL_PROFILES,apply_piper_runtime_arguments)
from .render_scheduler import AdaptiveRenderScheduler


def as_piper_capture(request):
    """Keep identical camera-frame metadata for fresh and prefetched frames."""
    return dict(request,camera_position_b=request['camera_to_robot']['translation_m'])


def join_checked_paths(first, second):
    """Join already checked paths; never insert an unchecked connecting move."""
    if not first.success or not second.success or first.joint_names != second.joint_names:
        raise ValueError('Cannot merge failed or differently ordered paths')
    a, b = np.asarray(first.positions), np.asarray(second.positions)
    if (a.ndim != 2 or b.ndim != 2 or len(a) < 2 or len(b) < 2 or
            not np.isfinite(a).all() or not np.isfinite(b).all() or
            not np.allclose(a[-1], b[0], atol=1e-6, rtol=0)):
        raise ValueError('Checked path endpoints do not coincide')
    dt = first.interpolation_dt
    positions = np.concatenate((a, b[1:]))
    # The shared executor retimes the entire chain, including this boundary.
    plan = PlannedTrajectory(True, 'checked_continuous_chain', first.joint_names,
        positions=positions, velocities=np.gradient(positions, dt, axis=0), interpolation_dt=dt)
    if hasattr(first,'prepared_dynamics'):
        # Source _prepare_next_pick stores timing for the JOINED curve on the
        # first leg. The executor still validates its complete request hash.
        plan.prepared_dynamics=first.prepared_dynamics
    if hasattr(first,'command_start_reference'):
        plan.command_start_reference=first.command_start_reference
    return plan, len(a)-1


def piper_execution_source(plan):
    """Normalize optional planner velocity fields to the shared executor contract."""
    positions = np.asarray(plan.positions)
    if (positions.ndim != 2 or len(positions) < 2 or
            positions.shape[1] != len(plan.joint_names) or not np.isfinite(positions).all()):
        raise ValueError('Invalid execution source positions')
    if plan.velocities is not None:
        if np.asarray(plan.velocities).shape != positions.shape or not np.isfinite(plan.velocities).all():
            raise ValueError('Invalid execution source velocity rows')
        return plan
    if not np.isfinite(plan.interpolation_dt) or plan.interpolation_dt <= 0.:
        raise ValueError('Invalid execution source interpolation interval')
    normalized = copy.copy(plan)
    normalized.velocities = np.gradient(positions, plan.interpolation_dt, axis=0)
    return normalized


class _CollisionAdapter:
    def __init__(self, task):
        self.task = task

    def __getattr__(self, name):
        return getattr(self.task.planner, name)

    def check_execution_curve(self, names, positions, contact_obstacles=()):
        task = self.task
        if task.attached is not None:
            return task.planner.check_attached_transfer(names, positions,
                task.parcels.object_names[task.attached], contact_link_names=task.contact_links)
        return task.planner.check_execution_curve(names, positions, contact_obstacles)


class GraspPiperRuntime(PiperTaskRuntime):
    """Use Piper's actual run/playback methods, not a second task controller."""
    def __init__(self, task):
        self.task = task
        self.args = SimpleNamespace(**vars(task.args))
        apply_piper_runtime_arguments(self.args)
        self.args.max_picks = min(self.args.max_picks, len(task.assets))
        self.out_dir = task.out
        self.robot = task.robot
        self.arm_joint_ids = task.arm_ids
        self.arm_joint_names = PIPER_ARM_JOINT_NAMES
        self.ee_body_id = task.flange_id
        self.tool_tcp_offset_local_m = task.flange_to_tool[:3,3].copy()
        self.dt = task.args.physics_dt
        self.planner = _CollisionAdapter(task)
        self.dynamics_client = task.dynamics
        self.stage_timings = []
        self.trajectories = []
        self.events = []
        self.active_stage = 'idle'
        self.active_tcp_trace = None
        self.pending_release_motion = None
        self.diagnostic_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='piper-runtime-io')
        self.diagnostic_futures = []
        self.successful_picks = self.empty_cycles = self.exception_cycles = self.execution_failure_streak = 0
        self.same_frame_retry_limit = PIPER_RETRY_LIMITS['same_frame_retry_limit']
        self.planning_retry_limit = PIPER_RETRY_LIMITS['planning_retry_limit']
        self.blacklist = task.failed_poses
        self.failed_extractions = _FailureProgress(task)
        self.prefetched_perception = None
        self.contact_diagnostics = None
        self.monitor_camera = None
        self.conveyor_advance_records = task.conveyor.records
        self.render_scheduler = AdaptiveRenderScheduler(self.dt, target_hz=50., minimum_hz=50., adaptive=False)
        self.render_metrics = {'adapter': 'existing_gripper_scene_step', 'render_interval_s': .02}
        self.realtime_pacing = False
        self.pacing_sleep_seconds = self.maximum_pacing_overrun_seconds = self.pacing_dropped_lag_seconds = 0.
        self.pacing_overrun_steps = self.pacing_catchup_steps = self.pacing_rebase_steps = 0
        self.gc_pause_profile = None
        self.pick_rows = []
        self.failures = []
        self._guard = None
        write_json(task.out/'piper_runtime_provenance.json', dict(
            upstream_sha256=UPSTREAM_SHA256, methods=UPSTREAM_METHOD_SHA256,
            state_machine='PiperTaskRuntime.run', executor='PiperTaskRuntime.execute_trajectory',
            execution_call_profiles=PIPER_EXECUTION_CALL_PROFILES,
            tool_hooks=['execution_dynamics_parameters','tool_tcp_offset_local_m','tool_scene_progress'],
            physical_attachment=False, fixed_release_sleep=False))

    def execution_dynamics_parameters(self, cycle_dir):
        # Includes the measured closed jaw angles and measured payload transform.
        parameters=self.task.timing_parameters()
        self._execution_timing_parameters=copy.deepcopy(parameters)
        return parameters

    @property
    def frame_count(self):
        # Perception and recovery also advance physics through the scene step.
        # Counting only playback calls would underreport task simulation time.
        return int(self.task.sim.current_time_step_index)

    def _step(self, render=True):
        started = time.perf_counter()
        self.task.update_hand_force_limit()
        self.task.step(self.dt/.01)
        audit=getattr(self,'_acceleration_audit',None)
        if audit is not None:
            data=self.task.robot.data;ids=self.task.arm_ids
            audit.sample(self.frame_count*self.dt,
                data.joint_vel_target[0,ids].detach().cpu().numpy(),
                data.joint_vel[0,ids].detach().cpu().numpy(),
                motion=not getattr(self,'_audit_in_callback',False))
        if self._guard is not None:
            self._guard()
        self.record_stall('physics_step', started)

    def record_stall(self, kind, started, threshold_s=.12):
        """Main-thread frames long enough to look like a pause in the GUI."""
        wall = time.perf_counter()-started
        if wall < threshold_s:
            return
        stalls = self.__dict__.setdefault('main_thread_stalls', [])
        stalls.append(dict(kind=kind, wall_s=wall, stage=self.active_stage, frame=self.frame_count,
            cycle_dir=str(getattr(self.task, 'cycle_dir', '')),
            attached=getattr(self.task, 'attached', None) is not None))
        if getattr(self.task, 'out', None) is not None:
            write_json(self.task.out/'main_thread_stalls.json', stalls)

    def playback(self, plan, name, *, hook=None, recovery=False, phases=None, events=None):
        from .grasp_execution import PhysicalGraspFailure
        task = self.task
        plan = piper_execution_source(plan)
        started = time.perf_counter()
        hold_trace = []
        policy=getattr(getattr(task,'args',None),'grip_motion_policy','rigid-relative')
        if policy not in ('rigid-relative','encoder-lift'):
            raise ValueError('Unknown physical grip-motion policy')
        adsorbed=bool(getattr(task,'payload_adsorbed',False))
        relative_motion=dict(policy=policy,maximum_displacement_m=0.,maximum_rotation_rad=0.,
            fixed_relative_threshold_crossed=False,physical_attachment=adsorbed,
            kinematic_payload_adsorbed=False,adsorb_mode='physx_fixed_joint' if adsorbed else None,
            force_feedback_used_for_control=False,rigid_payload_collision_assumption=True)
        def guard():
            if (task.attached is not None and task.held_relative_reference is not None
                    and not getattr(self,'releasing',False)):
                # Even a physical latch can drift or fail; measure rather than
                # skipping the existing relative-motion guard.
                relative = task.physical_carried_relative()
                shift = np.linalg.norm(relative[:3,3]-task.held_relative_reference[:3,3])
                angle = Rotation.from_matrix(relative[:3,:3].T@task.held_relative_reference[:3,:3]).magnitude()
                relative_motion['maximum_displacement_m']=max(relative_motion['maximum_displacement_m'],float(shift))
                relative_motion['maximum_rotation_rad']=max(relative_motion['maximum_rotation_rad'],float(angle))
                forces = np.asarray([task.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                    0,0,task.attached].cpu().numpy() for side in ('left','right')])
                hold_trace.append(forces)
                from .grasp_encoder_closure import hand_closed_empty
                if hand_closed_empty(float(task.robot.data.joint_pos[0, task.drive_ids[0]])):
                    write_json(task.cycle_dir/f'{name}_encoder_contact_lost.json', dict(
                        stage=self.active_stage, frame=self.frame_count,
                        source='closed_endpoint_after_provisional_obstruction',
                        stable_grip_confirmed=False, physical_attachment=False))
                    task.stop_arm()
                    raise PhysicalGraspFailure('Encoder reached empty closed endpoint during loaded motion',
                        extraction_failed=self.active_stage=='lift_planned')
                if shift>.035 or angle>.35:
                    if not relative_motion['fixed_relative_threshold_crossed']:
                        relative_motion['fixed_relative_threshold_crossed']=True
                        suffix='physical_slip' if policy=='rigid-relative' else 'relative_motion_observed'
                        write_json(task.cycle_dir/f'{name}_{suffix}.json',dict(
                            displacement_m=shift,rotation_rad=angle,relative=relative,
                            force_history_w=hold_trace[-5:],measured_arm_joints_rad=task.q(),
                            stage=self.active_stage,frame=self.frame_count,physical_attachment=False,
                            policy=policy,grip_loss_confirmed=False,
                            action='abort' if policy=='rigid-relative' else 'continue_to_physical_lift_and_release_checks'))
                    if policy=='rigid-relative':
                        task.stop_arm()
                        raise PhysicalGraspFailure(f'{name}: actual parcel slipped ({shift:.3f} m, {angle:.3f} rad)',
                            extraction_failed=self.active_stage=='lift_planned')
        self._guard = guard
        def timed(event):
            callback = event['callback']
            def run(*args, **kwargs):
                began = time.perf_counter()
                previous=getattr(self,'_audit_in_callback',False)
                self._audit_in_callback=True
                try:
                    return callback(*args, **kwargs)
                finally:
                    self._audit_in_callback=previous
                    self.record_stall(f"event:{event.get('name')}", began)
            return dict(event, callback=run)
        events = None if events is None else [timed(event) if callable(event.get('callback')) else event
            for event in events]
        before_trajectories=len(self.trajectories)
        self._execution_timing_parameters=None
        self._acceleration_audit=None
        if hasattr(task,'robot') and hasattr(task,'arm_ids'):
            from .grasp_acceleration_audit import AccelerationAudit
            limits=task.parameters['joint_acceleration_limits_rad_s2']
            audit=AccelerationAudit(limits)
            data=task.robot.data;ids=task.arm_ids
            audit.sample(self.frame_count*self.dt,
                data.joint_vel_target[0,ids].detach().cpu().numpy(),
                data.joint_vel[0,ids].detach().cpu().numpy())
            self._acceleration_audit=audit
        call_profile=dict(PIPER_EXECUTION_CALL_PROFILES.get(name,{}))
        def step_hook():
            started = time.perf_counter()
            if hook is not None:
                hook()
            if task.attached is not None and self.frame_count % max(1,round(.05/self.dt)) == 0:
                task.maybe_prefetch_perception()
            self.record_stall('step_hook', started)
        try:
            ok = self.execute_trajectory(name, plan, task.cycle_dir,
                **call_profile,
                step_hook=step_hook, motion_phases=phases, waypoint_events=events,
                dynamics_recovery_link_names=task.contact_links if recovery else ())
        except RuntimeError as error:
            from .dynamics_client import DynamicsRetimingError
            failed_request = getattr(getattr(task, 'dynamics', None), 'last_failed_request', None)
            if failed_request is not None:
                write_json(task.cycle_dir/f'{name}_dynamics_failure_request.json', failed_request)
            if isinstance(error.__cause__,DynamicsRetimingError):
                raise error.__cause__ from None
            raise
        finally:
            audit=self._acceleration_audit
            self._acceleration_audit=None
            self._guard = None
            self.releasing = False
            if len(self.trajectories)>before_trajectories:
                self.trajectories[-1]['adapter_execution_call_profile']=call_profile.copy()
                if audit is not None:
                    self.trajectories[-1]['acceleration_duty_audit']=audit.report()
                    trace_path=task.cycle_dir/f'motion_audit_{before_trajectories:02d}_{name}.npz'
                    np.savez(trace_path,joint_names=np.asarray(plan.joint_names),**audit.arrays())
                    self.trajectories[-1]['acceleration_duty_trace']=str(trace_path)
                record=self.trajectories[-1]
                if self._execution_timing_parameters is not None:
                    record['execution_timing_parameters']=self._execution_timing_parameters
                    record['execution_dynamics_model_signature']=self.task.dynamics.model_signature
                timing=record.get('dynamics_timing_report',{})
                if timing.get('joint_acceleration_limits_rad_s2') is not None:
                    limits=np.asarray(timing['joint_acceleration_limits_rad_s2'])
                    speed=np.asarray(timing['joint_speed_limits_rad_s'])
                    active=[]
                    if np.max(np.asarray(record['maximum_commanded_joint_acceleration_rad_s2'])/limits)>=.99:
                        active.append('command_acceleration')
                    if np.max(np.asarray(record['maximum_commanded_joint_speed_rad_s'])/speed)>=.99:
                        active.append('command_speed')
                    if timing.get('maximum_torque_utilization',0.)>=.99:
                        active.append('modeled_torque')
                    record['observed_peak_active_bounds']=active
                    record['source_reported_limiting_constraint']=record.get('limiting_constraint')
            if getattr(task,'out',None) is not None:
                write_json(task.out/'piper_execution_metrics.json',self.trajectories)
            if hold_trace:
                task.last_hold_force_history = np.asarray(hold_trace[-5:])
                write_json(task.cycle_dir/f'{name}_grip_motion_summary.json',relative_motion)
        if not ok:
            task.stop_arm()
            raise RuntimeError(f'{name}: Piper trajectory execution failed')
        event = dict(stage=name, wall_s=time.perf_counter()-started,
            execution_sim_s=(self.trajectories[-1]['command_duration_s']
                if len(self.trajectories)>before_trajectories else 0.),
            executor='PiperTaskRuntime.execute_trajectory',
            endpoint_tracking_error_rad=float(np.max(abs(task.q()-np.asarray(plan.positions[-1])))))
        if len(self.trajectories)>before_trajectories:
            event['timing']=self.trajectories[-1]['dynamics_timing_report']
            record=self.trajectories[-1]
            event['execution']={key:record.get(key) for key in (
                'command_duration_s','simulation_duration_s','maximum_commanded_joint_speed_rad_s',
                'maximum_commanded_joint_acceleration_rad_s2','maximum_actual_joint_speed_rad_s',
                'maximum_actual_joint_acceleration_rad_s2','maximum_measured_tcp_speed_m_s',
                'execution_tcp_speed_limit_m_s','applied_velocity_feedforward',
                'adaptive_settle_steps','tracking_recovery_hold_steps','tcp_speed_limited_steps')}
        task.events.append(event)
        write_json(task.out/'motion_events.json', task.events)
        print('GRASP_STAGE:'+__import__('json').dumps({k:v for k,v in event.items() if k!='timing'}), flush=True)

    def capture(self, cycle_dir):
        if cycle_dir.name == 'final':
            index = self.successful_picks
        else:
            index = int(cycle_dir.name.split('_')[1])
            self.task.active_cycle = index
        self.task.cycle_dir = cycle_dir
        request = self.task.capture(index, cycle_dir=cycle_dir)
        return as_piper_capture(request)

    def start_perception(self, index, cycle_dir, capture):
        future = self.task.executor.submit(self.task.worker.request, capture)
        self._perception_future = future
        return capture

    def finish_perception(self, request, cycle_dir, capture, response_future=None, submitted_at=None):
        task = self.task
        task.cycle_dir = cycle_dir
        task.active_cycle = int(cycle_dir.name.split('_')[1])
        write_json(cycle_dir/'request.json', request)
        # Preserve the early next-pick future; acquire_choice validates its
        # actual departure state instead of starting a duplicate solver.
        future = response_future if response_future is not None else self._perception_future
        self._choice_future = future
        raise_pending_interrupt()
        return request, dict(id=request['id'], prefetched=response_future is not None)

    def attempt_one_pick(self, index, cycle_dir, predictions, camera_position_b):
        from .grasp_execution import PhysicalGraspFailure
        from .dynamics_client import DynamicsRetimingError
        task = self.task
        task.cycle_dir = cycle_dir
        choice = task.acquire_choice(index, 0, self._choice_future)
        if choice is None and task.begin_deferred_retry():
            choice = task.acquire_choice(index, 0)
        if choice is None:
            if getattr(task.args, 'parcel_reposition', False) and task.try_reposition():
                return False, 'observed_reposition'
            return False, 'no_feasible_suction'
        write_json(cycle_dir/'selected_grasp.json', {k:v for k,v in choice.items() if k not in ('pregrasp','contact')})
        try:
            result = task.pick(choice)
        except (PhysicalGraspFailure, DynamicsRetimingError) as error:
            task.stop_arm()
            task.failed_poses.append(choice['pose'].copy())
            target_index=choice['target']['index']
            source_policy=choice.get('planning_implementation')=='PiperSelectionRuntime'
            local_retry=bool(not source_policy and getattr(error,'local_probe_retry',False) and
                task.local_probe_retries.get(target_index,0)<1)
            if local_retry:
                task.local_probe_retries[target_index]=1
            elif not source_policy:
                task.deferred.add(target_index)
            if source_policy and (isinstance(error,DynamicsRetimingError) or
                    getattr(error,'extraction_failed',False)):
                registry=getattr(task,'source_failed_extractions',None)
                if registry is not None:registry.record(choice.get('observed_target_box'))
            if task.pending_perception is not None:
                task.pending_perception['valid'] = False
                if 'planning_cancel' in task.pending_perception:
                    task.pending_perception['planning_cancel'].set()
            write_json(cycle_dir/'physical_failure_state.json',dict(reason=str(error),
                measured_arm_joints_rad=task.q(),
                measured_hand_joints_rad=task.robot.data.joint_pos[0,task.hand_ids].cpu().numpy(),
                measured_hand_joint_velocity_rad_s=task.robot.data.joint_vel[0,task.hand_ids].cpu().numpy(),
                runtime_actor_override=False,used_for_diagnostics_only=True))
            self.failures.append(dict(cycle=index, target=choice['target']['name'], reason=str(error),
                failure_type=type(error).__name__,local_probe_retry=local_retry,
                extraction_failed=getattr(error,'extraction_failed',False)))
            write_json(task.out/'grasp_failures.json', self.failures)
            if hasattr(task, 'end_payload_adsorb'):
                task.end_payload_adsorb()
            task.attached = None
            task.held_relative_reference = None
            if hasattr(task, 'end_held_grip'):
                task.end_held_grip()
            task.planner.detach_object()
            try:
                task.recover_failed_contact(choice['target']['index'])
            except RuntimeError as recovery_error:
                task.stop_arm()
                write_json(cycle_dir/'failed_contact_recovery_error.json',dict(
                    error=str(recovery_error),measured_arm_joints_rad=task.q(),
                    measured_hand_joints_rad=task.robot.data.joint_pos[0,task.hand_ids].cpu().numpy(),
                    transition='payload_safe_stop',next_pick_started=False,
                    contact_checks_relaxed=False))
                return False,'payload_safe_stop'
            if (source_policy and getattr(task.args,'parcel_reposition',False) and
                    getattr(self,'execution_failure_streak',0)+1>=self.args.max_empty_cycles):
                from .grasp_reposition import refresh_reposition_from_camera
                if refresh_reposition_from_camera(task) and task.try_reposition():
                    return False,'observed_reposition'
            return False, 'surface_gripper_failed'  # Source runtime's tool-contact failure category.
        except Exception as error:
            import traceback
            task.stop_arm()
            if hasattr(task, 'end_payload_adsorb'):
                task.end_payload_adsorb()
            write_json(cycle_dir/'unexpected_execution_error.json', dict(
                error=str(error), error_type=type(error).__name__,
                traceback=traceback.format_exc(),
                payload_held=task.attached is not None,
                next_pick_started=False, contact_checks_relaxed=False))
            if task.attached is not None:
                return False,'payload_safe_stop'
            raise
        self.pick_rows.append(dict(cycle=index, **result))
        pending = task.pending_perception
        if result['success'] and pending is not None and pending['valid']:
            if 'planning_future' in pending:
                task.ready_next_planning = pending
            self.prefetched_perception = dict(cycle=index+1, capture=as_piper_capture(pending['request']),
                request=pending['request'], response_future=pending['future'],
                submitted_at=pending['request']['capture_wall_monotonic_s'], source='carrying_camera_clear')
            task.pending_perception = None
        return result['success'], result['status']

    def tool_scene_progress(self, reason):
        return reason == 'observed_reposition'

    def _record_continuous_perception_start(self, cycle_dir):
        write_json(cycle_dir/'continuous_perception_start.json', dict(
            measured_joints=self.task.q(), return_home=False, source='piper_task_runtime'))

    def _scene2_moving_links_clear_of_camera(self):
        # The RGB-D request already excludes the measured robot and held-tool
        # envelope using calibrated URDF geometry, without GT segmentation.
        # This replaces the suction-only link-point gate, not the self filter.
        return self.task.attached is None, {'robot_self_filter': 'measured_urdf',
            'held_payload': self.task.attached is not None}

    def recover_piper_camera_clearance(self, cycle_dir):
        raise RuntimeError('Cannot capture with an unresolved held parcel')

    def audit_scene2_parcel_states(self, cycle_dir):
        positions = self.task.parcels.data.object_link_pos_w[0].cpu().numpy()
        escaped = [int(i) for i,p in enumerate(positions)
                   if i not in self.task.finished and (not np.isfinite(p).all() or p[2]<.02)]
        report = dict(escaped_without_robot_release=escaped, evaluation_only=True)
        write_json(cycle_dir/'parcel_state_audit.json', report)
        return report

    def _drain_conveyor_advance(self):
        while self.task.conveyor.tasks:
            self._step()

    def _finalize_video(self):
        return {'enabled': False}

    def run(self):
        try:
            startup={}
            for label,attribute in [('next_pick','planning_resources_future'),
                                    ('loaded_route','loaded_hint_resources_future')]:
                future=getattr(self.task,attribute,None)
                if future is None:continue
                _,wall_s,steps=self._await_planner_while_rendering(future,'startup_'+label+'_planner')
                startup[label]=dict(wall_s=wall_s,steps=steps,ready=True)
                if os.environ.get('GRASP_WARM_PLANNING_GEOMETRY','1')=='1':
                    from .grasp_lookahead import detached_snapshot,warm_planning_geometry
                    task=self.task
                    snapshot=detached_snapshot(task,task.q(),task.boxes(),task.frame(),
                        self.out_dir/('startup_'+label+'_geometry'),threading.Event())
                    executor=(task.planning_executor if label=='next_pick' else task.loaded_hint_executor)
                    warm=executor.submit(warm_planning_geometry,future,snapshot)
                    report,warm_wall,warm_steps=self._await_planner_while_rendering(
                        warm,'startup_'+label+'_geometry')
                    startup[label]['geometry_warmup']=dict(report,wait_wall_s=warm_wall,steps=warm_steps)
            write_json(self.out_dir/'planning_startup.json',dict(planners=startup,
                before_first_perception=True,excluded_from_robot_cycle_time=True))
            super().run()
            path = self.out_dir/'run_summary.json'
            import json
            summary = json.loads(path.read_text())
            complete = (self.successful_picks == self.args.max_picks and
                len(self.task.finished) == self.args.max_picks and not self.task.conveyor.failures and
                len(self.task.conveyor.records) == self.args.max_picks)
            summary.update(task_closed_loop=complete, picks=self.pick_rows, failures=self.failures,
                physical_grip_only=False, physical_attachment_model='contact_gated_physx_fixed_joint',
                ideal_latch=True, friction_grasp_certified=False, runtime_payload_pose_writes=False,
                suction_used=False, h5_used=False,
                task_runtime='PiperTaskRuntime', conveyor_failures=self.task.conveyor.failures)
            write_json(path, summary)
            if not complete:
                raise RuntimeError('Gripper task did not complete; inspect run_summary.json')
        except BaseException as error:
            import json
            path=self.out_dir/'run_summary.json'
            summary=json.loads(path.read_text()) if path.exists() else {}
            summary.update(task_closed_loop=False,picks=self.pick_rows,failures=self.failures,
                error=str(error),error_type=type(error).__name__,
                interrupted=isinstance(error,KeyboardInterrupt),physical_grip_only=False,
                physical_attachment_model='contact_gated_physx_fixed_joint',ideal_latch=True,
                friction_grasp_certified=False,runtime_payload_pose_writes=False,suction_used=False,
                conveyor_advance_records=self.task.conveyor.records,
                conveyor_failures=self.task.conveyor.failures)
            write_json(path,summary)
            raise
        finally:
            if getattr(self, 'gc_pause_profile', None) is not None:
                self.gc_pause_profile.close()
            if getattr(self, 'task_gc_state', None) is not None:
                self.task_gc_state.close()
            self.task.stop_arm()
            self.diagnostic_executor.shutdown(wait=True)
            for future in self.diagnostic_futures:
                future.result()


class _FailureProgress:
    def __init__(self, task):
        self.task = task

    def scene_progress(self):
        self.task.failed_poses.clear()
        registry=getattr(self.task,'source_failed_extractions',None)
        if registry is not None:registry.scene_progress()
