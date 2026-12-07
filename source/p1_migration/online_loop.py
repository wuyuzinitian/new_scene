"""Contiguous P1 delivery trials in one IsaacLab process."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import partial
import json
from threading import Event
import time

import numpy as np

from .contact_probe import run as execute_delivery
from .effort_client import EffortWorker
from .online_probe import prepare, world_box, write_report
from .return_route import LANDED_BOX_MARGIN_M, REGRASP_TARGET_PADDING_M
from .rgbd import capture, export_capture, read_capture, same_pick_depth
from .row_feed import FeedMotionWindow, RowFeed

GRIP_RECOVERY_RESULTS = frozenset((
    'low_lift_slip_recovered', 'empty_grip_recovered', 'approach_displacement_recovered',
    'closing_tracking_recovered', 'unstable_grip_recovered', 'closing_displacement_recovered',
))


def can_retry_grip(result, attempts):
    if not attempts:
        return result in GRIP_RECOVERY_RESULTS
    return (len(attempts) == 1 and result == 'low_lift_slip_recovered'
            and attempts[0]['trigger'] == result)


def replace_stale_prefetch(pending, stop, capture_latest):
    began = time.perf_counter()
    stop.set()
    cancelled_before_start = pending.cancel()
    capture_latest()
    wait_start = time.perf_counter()
    if not cancelled_before_start:
        pending.result()
    return dict(stale_prefetch_replacement_wall_s=time.perf_counter() - began,
                stale_prefetch_join_wall_s=time.perf_counter() - wait_start)


def hits_feed_roller(timing):
    return any('/roller_head/' in pair
               for attempt in timing.get('instance_attempts', [])
               for approach in attempt.get('approach_attempts', [])
               for pair in approach['rejected_pairs'])


def rejected_before_pregrasp_motion(report):
    return (report['result'] == 'pregrasp_rejected'
            and bool(report['stages'])
            and report['stages'][-1].get('stage') == 'to_pregrasp'
            and 'rejected' in report['stages'][-1]
            and not any('interrupted_at_sim_s' in stage or 'commanded_motion_s' in stage
                        for stage in report['stages']))


def feed_motion_boundary(feed, normal, workspace_upper):
    axes = np.asarray(feed['robot_axes_world'])
    center = axes @ (np.asarray(feed['feed_center_m']) - feed['robot_base_m'])
    directions = axes @ np.asarray(feed['feed_axes_world']).T
    extent = np.abs(normal @ directions) @ (np.asarray(feed['feed_dimensions_m']) * .5)
    return max(float(normal @ center + extent), workspace_upper) + .025


def run(args, sim, camera, robot, feed, samples, worker_future, *, feeder=None):
    started = time.perf_counter()
    with EffortWorker(args.cache.resolve() / 'er7_910_robotiq_sim.urdf') as effort:
        effort_startup = time.perf_counter() - started
        with ThreadPoolExecutor(max_workers=1) as pool:
            return run_cycles(args, sim, camera, robot, feed, samples, worker_future, pool,
                              feeder=feeder, effort_screen=effort.screen, effort_startup=effort_startup)


def run_cycles(args, sim, camera, robot, feed, samples, worker_future, pool, *,
               feeder=None, effort_screen=None, effort_startup=None):
    root = args.capture_rgbd.resolve()
    base = np.asarray(feed['robot_base_m'])
    axes = np.asarray(feed['robot_axes_world'])
    waiting = time.perf_counter()
    worker, startup = worker_future.result()
    startup_wait = time.perf_counter() - waiting
    completed = []
    results = []
    available = list(samples)
    previous_release_wall = None
    pending = None
    pending_stop = None
    dt = sim.get_physics_dt()
    release_clearance = .065 if len(samples) > 1 else .030
    feed_events = []
    feed_jog_credit = 0.
    # The rubber-belt fixture advances close to the surface-speed integral.
    row_compensation_s = .03 if getattr(args, 'feed_rubber_belt', False) else .13
    smooth_feed_brake = getattr(args, 'smooth_feed_brake', False)
    staged_row = None
    recovery_self_geometry = None
    task_start = time.perf_counter()
    prepare_plan = partial(prepare, effort_screen=effort_screen)
    if feeder is not None:
        import torch
        from .preview import ARM_JOINTS

        arm_ids, _ = robot.find_joints(list(ARM_JOINTS), preserve_order=True)

    def measured_return(*, regrasp=False):
        if feeder is None or (not completed and not regrasp):
            return None
        joints = robot.data.joint_pos[0, arm_ids].cpu().numpy().copy()
        return joints, args.overlap_row_feed

    def prepare_ahead(out, boxes, frame, release_joints, stop):
        began = time.perf_counter()
        def check_cancelled():
            if stop.is_set():
                raise CancelledError()

        try:
            check_cancelled()
            export_capture(out, frame, background=True)
            result = prepare_plan(args.cache.resolve(), out, dt, worker, startup, 0., boxes, release_clearance,
                                  centered_contact=args.centered_contact, extended_release=feeder is not None,
                                  return_forecast=(release_joints, args.overlap_row_feed),
                                  check_cancelled=check_cancelled)
        except CancelledError:
            result = None
        return result, began, time.perf_counter()

    def sample_positions():
        for p, _, _ in available:
            p.update(dt)
        return {item['path']: (p.data.root_pos_w[0].cpu().numpy() @ feed['feed_axes_world'][0])
                for p, item, _ in available}

    def stationary_feed(exclude=None):
        measured = [p for p, _, _ in available if p is not exclude]
        for p in measured:
            p.update(dt)
        return all(float(torch.linalg.norm(p.data.root_lin_vel_w[0])) < .003 for p in measured)

    def new_row_feed(distance):
        return RowFeed(dt, distance, feeder, event_settle=True, ramp_s=.20,
                       forward_compensation_s=row_compensation_s,
                       smooth_brake=smooth_feed_brake)

    def hold_arm_step(hold):
        view = robot.root_physx_view
        mass = view.get_generalized_mass_matrices()[:, arm_ids][:, :, arm_ids]
        correction = 196. * (hold - robot.data.joint_pos[:, arm_ids])
        correction -= 28. * robot.data.joint_vel[:, arm_ids]
        force = (mass @ correction[..., None]).squeeze(-1)
        force += view.get_gravity_compensation_forces()[:, arm_ids]
        force += view.get_coriolis_and_centrifugal_compensation_forces()[:, arm_ids]
        limit = robot.data.joint_effort_limits[:, arm_ids]
        robot.set_joint_effort_target(torch.clamp(force, -limit, limit), joint_ids=arm_ids)
        robot.write_data_to_sim()
        sim.step(render=not args.headless)
        robot.update(dt)

    def settle_selected(parcel):
        speed = lambda: float(torch.linalg.norm(parcel.data.root_lin_vel_w[0]))
        if speed() < .003:
            return None
        motion = FeedMotionWindow(dt, [.5 * np.linalg.norm(item['dimensions_m'])
                                      for _, item, _ in available], window_s=.25)
        hold = robot.data.joint_pos[:, arm_ids].clone()
        consecutive = 0
        started = time.perf_counter()

        def observe():
            motion.observe([p.data.root_pos_w[0].cpu().numpy().copy() for p, _, _ in available],
                           [p.data.root_quat_w[0].cpu().numpy().copy() for p, _, _ in available])

        observe()
        for ticks in range(1, max(1, round(.25 / dt)) + 1):
            hold_arm_step(hold)
            for sample, _, _ in available:
                sample.update(dt)
            observe()
            consecutive = consecutive + 1 if speed() < .003 else 0
            if consecutive >= 5:
                break
        bound = motion.bound_m(require_full=False)
        return dict(ready=consecutive >= 5, refresh=bound is None or bool(np.any(bound > .004)),
                    max_motion_m=None if bound is None else float(bound.max()),
                    sim_s=ticks * dt, wall_s=time.perf_counter() - started)

    def index_feed(advance, reason, staged=None):
        feed_start = time.perf_counter()
        before = sample_positions()
        overlapping = 0 if staged is None else staged.ticks
        overlap_status = None if staged is None else dict(
            drive_remaining_sim_s=max(0, staged.drive_ticks - staged.ticks) * dt,
            stationary_ticks=staged.still_ticks, settled=staged.settled, capture_submitted=pending is not None)
        if reason == 'next_row' and staged is None:
            staged = new_row_feed(advance)
        hold = robot.data.joint_pos[:, arm_ids].clone()
        count = 0

        def hold_step():
            hold_arm_step(hold)

        magnitude = .16 if advance >= 0. else .10
        speed = magnitude if advance >= 0. else -magnitude
        # The positive startup compensation was measured for uphill indexing.
        drive_s = abs(advance) / abs(speed) + (.13 if advance >= 0. else 0.)
        phases = [(speed, drive_s), (0., .40)]
        if reason != 'next_row':
            ramp_s = .20
            ramp_steps = round(ramp_s / dt)
            phases = [(speed, max(dt, drive_s - ramp_s / 2)),
                      *((speed * (1. - (i + .5) / ramp_steps), dt) for i in range(ramp_steps)),
                      (0., .40)]
        if staged is not None:
            phases = ()
            staged.step(True)
            try:
                while not staged.done:
                    hold_step()
                    count += 1
                    staged.step(True, stationary=staged.ticks >= staged.drive_ticks and stationary_feed())
            finally:
                staged.pause()
        recovery_trace = []

        def record_feed_state(label):
            current = sample_positions()
            axis = feed['feed_axes_world'][0]
            recovery_trace.append(dict(stage=label, sim_s=count * dt,
                displacement_m={name: float(current[name] - before[name]) for name in before},
                axial_speed_m_s={item['path']: float(p.data.root_lin_vel_w[0].cpu().numpy() @ axis)
                                 for p, item, _ in available}))

        if reason != 'next_row':
            record_feed_state('start')
        for phase, (surface_speed, duration) in enumerate(phases):
            feeder(surface_speed)
            steps = int(round(duration / dt))
            for _ in range(steps):
                hold_step()
            count += steps
            if reason != 'next_row':
                for marker, label in ((0, 'drive'), (len(phases) - 2, 'ramp'), (len(phases) - 1, 'coast')):
                    if phase == marker:
                        record_feed_state(label)
        recovery_steps = 0
        staged_settled = staged is not None and staged.settled
        prefetch_stale = staged_settled and not stationary_feed()
        still = 5 if staged_settled and not prefetch_stale else 0
        bounded_motion = False
        motion = None if reason != 'next_row' else FeedMotionWindow(
            dt, [.5 * np.linalg.norm(item['dimensions_m']) for _, item, _ in available])
        max_sample_speed = None
        settle_trace = []
        axes_feed = np.asarray(feed['feed_axes_world'])
        center_feed = np.asarray(feed['feed_center_m'])

        def record_settle():
            settle_trace.append(dict(sim_s=(count + recovery_steps) * dt, stationary_samples=still,
                parcels={item['path']: dict(
                    center_feed_m=(axes_feed @ (p.data.root_pos_w[0].cpu().numpy() - center_feed)).tolist(),
                    velocity_feed_m_s=(axes_feed @ p.data.root_lin_vel_w[0].cpu().numpy()).tolist(),
                    angular_speed_rad_s=float(torch.linalg.norm(p.data.root_ang_vel_w[0])))
                    for p, item, _ in available}))

        settle_deadline = round(.45 / dt)
        if still < 5:
            # Simulation motion gate only; the grasp pose still comes from the next RGB-D frame.
            while recovery_steps < settle_deadline + 4 and still < 5:
                if recovery_steps >= settle_deadline and still == 0:
                    break
                hold_step()
                recovery_steps += 1
                for sample, _, _ in available:
                    sample.update(dt)
                max_sample_speed = max(float(torch.linalg.norm(p.data.root_lin_vel_w[0]))
                                       for p, _, _ in available)
                still = still + 1 if max_sample_speed < .003 else 0
                if motion is not None:
                    motion.observe([p.data.root_pos_w[0].cpu().numpy().copy() for p, _, _ in available],
                                   [p.data.root_quat_w[0].cpu().numpy().copy() for p, _, _ in available])
                    if still < 5 and max_sample_speed <= .020 and motion.bounded():
                        bounded_motion = True
                        break
                if recovery_steps % max(1, round(.067 / dt)) == 0:
                    record_settle()
        after = sample_positions()
        record_settle()
        if staged is not None and staged.before is not None:
            before = {name: staged.before[name] for name in after}
        motion_bound = None if motion is None else motion.bound_m()
        ready = still >= 5 or bounded_motion
        feed_events.append(dict(after_picks=len(completed), reason=reason, requested_advance_m=advance,
                                sim_s=(count + recovery_steps) * dt,
                                overlap_status_at_release=overlap_status,
                                overlapped_sim_s=overlapping * dt,
                                total_feed_sim_s=(overlapping + count + recovery_steps) * dt,
                                row_physically_settled=still >= 5 if reason == 'next_row' else None,
                                bounded_feed_motion=bounded_motion,
                                feed_motion_bound_m=None if motion_bound is None else dict(zip(after, motion_bound.tolist())),
                                prefetch_stale_after_feed=prefetch_stale,
                                recovery_settle_sim_s=recovery_steps * dt,
                                stationary_samples=still,
                                settle_trace=settle_trace,
                                max_sample_speed_m_s=max_sample_speed,
                                stationary_after_recovery=None if reason == 'next_row' else still >= 5,
                                recovery_trace=recovery_trace,
                                wall_s=time.perf_counter() - feed_start,
                                hold_error_rad=float(torch.max(torch.abs(robot.data.joint_pos[:, arm_ids] - hold))),
                                actual_advance_m={name: float(after[name] - before[name]) for name in before}))
        return ready, prefetch_stale

    def jog_until_plan(result, out, initial_out, *, failed_pose=None, self_geometry=None):
        nonlocal feed_jog_credit
        last_front = None
        failed_reason = 'no_online_plan'
        for jog in range(5):
            if result is not None or feeder is None:
                break
            timing = json.loads((out / 'online_plan_timing.json').read_text())
            front = timing.get('foremost_observed_feed_edge_m')
            if front is None or timing['transport_attempts']:
                break
            edge = .5 * feed['feed_dimensions_m'][0]
            hits_head = hits_feed_roller(timing)
            # Continue forward only after measured progress; never oscillate.
            if jog and (last_front is None or front - last_front < .008 or hits_head):
                break
            limit = .075 if not jog else .110
            forward_budget = edge - .030 - front
            advance = -.04 if hits_head and front > edge - .11 else max(0., min(limit, forward_budget))
            if abs(advance) < .020:
                break
            ready, _ = index_feed(advance, 'roller_clearance_recovery' if advance < 0. else
                                  'reachable_zone_recovery')
            if not ready:
                failed_reason = 'feed_not_settled'
                break
            last_front = front if advance > 0. else None
            out = initial_out / ('after_feed_jog' if jog == 0 else f'after_feed_jog_{jog + 1:02d}')
            capture(camera, sim, robot, feed, out, self_geometry=self_geometry)
            result = prepare_plan(args.cache.resolve(), out, dt, worker, startup, 0., completed,
                             release_clearance=release_clearance,
                             centered_contact=args.centered_contact, extended_release=True,
                             failed_pose=failed_pose, return_forecast=measured_return(regrasp=failed_pose is not None),
                             return_target_padding=REGRASP_TARGET_PADDING_M if failed_pose is not None else 0.)
            new_timing = json.loads((out / 'online_plan_timing.json').read_text())
            updated_front = new_timing.get('foremost_observed_feed_edge_m')
            if updated_front is not None:
                signed_progress = (updated_front - front) * np.sign(advance)
                feed_jog_credit += float(np.sign(advance) * np.clip(signed_progress, 0., abs(advance)))
        return result, out, failed_reason

    for cycle in range(len(samples)):
        out = root if len(samples) == 1 else root / f'cycle_{cycle + 1:02d}'
        captured_after_row = False
        if feeder is not None and cycle > 0 and cycle % 2 == 0:
            ready, stale = index_feed(.23 - feed_jog_credit, 'next_row', staged_row)
            if not ready:
                results.append(dict(cycle=cycle + 1, result='feed_not_settled', out_dir=str(out)))
                break
            if stale and pending is not None:
                out = out / 'after_row_motion'
                feed_events[-1].update(replace_stale_prefetch(
                    pending, pending_stop, lambda: capture(camera, sim, robot, feed, out)))
                captured_after_row = True
                pending = None
            feed_jog_credit = 0.
            staged_row = None
        sensing_start = time.perf_counter()
        prefetched = pending is not None
        covered_wall_s = exposed_wall_s = None
        if pending is not None:
            result, began, ready = pending.result()
            pending = None
            covered_wall_s = max(0., min(previous_release_wall, ready) - began)
            exposed_wall_s = max(0., ready - sensing_start)
        else:
            if not captured_after_row:
                capture(camera, sim, robot, feed, out)
            result = prepare_plan(args.cache.resolve(), out, dt, worker, startup,
                             startup_wait if cycle == 0 else 0., completed, release_clearance=release_clearance,
                             centered_contact=args.centered_contact and cycle > 0,
                             refine_initial_contact=cycle == 0 and args.centered_contact,
                             extended_release=feeder is not None, return_forecast=measured_return())
        initial_out = out
        recovery_baseline_reused = False
        if result is None and feeder is not None and prefetched:
            timing = json.loads((out / 'online_plan_timing.json').read_text())
            if timing.get('foremost_observed_feed_edge_m') is not None and not timing['transport_attempts']:
                # The failed lookahead happened during the previous carry. Measure the
                # current stopped belt before using visual displacement as feed feedback.
                current = initial_out / 'recovery_baseline'
                capture(camera, sim, robot, feed, current)
                near_roller = (hits_feed_roller(timing) and
                               timing['foremost_observed_feed_edge_m'] > .5 * feed['feed_dimensions_m'][0] - .11)
                recovery_baseline_reused = near_roller and same_pick_depth(out, current)
                if not recovery_baseline_reused:
                    out = current
                    result = prepare_plan(args.cache.resolve(), out, dt, worker, startup, 0., completed,
                                     release_clearance=release_clearance,
                                     centered_contact=args.centered_contact, extended_release=True,
                                     return_forecast=measured_return())
        result, out, failed_reason = jog_until_plan(result, out, initial_out)
        online_wait = time.perf_counter() - sensing_start
        if result is None:
            results.append(dict(cycle=cycle + 1, result=failed_reason, out_dir=str(out),
                                sensing_and_plan_wall_s=online_wait,
                                recovery_baseline_reused=recovery_baseline_reused,
                                used_prefetch=prefetched, prefetch_covered_wall_s=covered_wall_s,
                                prefetch_exposed_wall_s=exposed_wall_s))
            break
        def match_sample(planned):
            # Simulator labels select only the contact sensor for the visual target.
            target_world = base + axes.T @ planned[3]
            for item, _, _ in available:
                item.update(dt)
            distances = [np.linalg.norm(item.data.root_pos_w[0].cpu().numpy() - target_world)
                         for item, _, _ in available]
            matched = int(np.argmin(distances))
            return matched, float(distances[matched])

        index, association_distance = match_sample(result)
        prefetched_association_distance = None
        if association_distance > .08 and prefetched and out == initial_out:
            prefetched_association_distance = association_distance
            out = initial_out / 'association_refresh'
            capture(camera, sim, robot, feed, out)
            result = prepare_plan(args.cache.resolve(), out, dt, worker, startup, 0., completed,
                             release_clearance=release_clearance, centered_contact=args.centered_contact,
                             extended_release=feeder is not None, return_forecast=measured_return())
            if result is not None:
                index, association_distance = match_sample(result)
            online_wait = time.perf_counter() - sensing_start
        if result is None or association_distance > .08:
            results.append(dict(cycle=cycle + 1, result='no_associated_physical_sample', out_dir=str(out),
                                association_distance_m=association_distance,
                                prefetched_association_distance_m=prefetched_association_distance,
                                sensing_and_plan_wall_s=online_wait))
            break
        settle = settle_selected(available[index][0]) if feeder is not None else None
        if settle is not None:
            if settle['ready'] and settle['refresh']:
                out = initial_out / 'settled_refresh'
                capture(camera, sim, robot, feed, out)
                result = prepare_plan(args.cache.resolve(), out, dt, worker, startup, 0., completed,
                                      release_clearance=release_clearance, centered_contact=args.centered_contact,
                                      extended_release=True, return_forecast=measured_return())
                if result is not None:
                    index, association_distance = match_sample(result)
            online_wait = time.perf_counter() - sensing_start
            if (not settle['ready'] or result is None or association_distance > .08
                    or float(torch.linalg.norm(available[index][0].data.root_lin_vel_w[0])) >= .003):
                results.append(dict(cycle=cycle + 1, result='no_stable_associated_sample', out_dir=str(out),
                                    settle_before_grasp=settle, sensing_and_plan_wall_s=online_wait))
                break
        candidates, rank, transport, observed_center, extra, plan = result
        parcel, record, sensors = available[index]
        start_motion = []
        capture_trigger = {}
        new_obstacle = None
        release_joints = None

        def update_release_obstacle(selected):
            nonlocal new_obstacle, release_joints
            pose = np.asarray(selected['planned_release_load_pose']).copy()
            pose[:3, 3] -= axes[:, 2] * selected['release_clearance_m']
            new_obstacle = world_box(f'p1_delivered_{cycle + 1}', pose,
                                     selected['estimated_payload_dimensions_m'], margin=LANDED_BOX_MARGIN_M)
            release_joints = np.asarray(selected['waypoints_rad'][-1]).copy()

        update_release_obstacle(plan)
        next_capture = on_clear = plane = on_feed_step = motion_plane = None
        stage_next_row = feeder is not None and cycle % 2 == 1 and args.overlap_row_feed
        if args.online_lookahead and cycle + 1 < len(samples) and (
                feeder is None or cycle % 2 == 0 or stage_next_row):
            next_capture = root / f'cycle_{cycle + 2:02d}'
            request = json.loads((out / 'perception_request.json').read_text())
            normal = axes[:, 0]
            camera_translation = request['camera_to_robot']['translation_m']
            workspace = request['workspace_bounds_robot_m']
            max_corner = np.where(normal > 0., workspace['max'], workspace['min'])
            workspace_upper = float(normal @ max_corner)
            plane = (normal, max(normal @ camera_translation, workspace_upper) + .025)

            def on_clear(stage, elapsed):
                nonlocal pending, pending_stop
                capture_trigger.update(stage=stage, segment_sim_s=elapsed, wall_time=time.perf_counter())
                frame = read_capture(camera, sim, robot, feed, next_capture)
                pending_stop = Event()
                pending = pool.submit(prepare_ahead, next_capture, (*completed, new_obstacle), frame,
                                      release_joints, pending_stop)

            if stage_next_row:
                capture_ready = on_clear
                on_clear = None
                staged_row = new_row_feed(.23 - feed_jog_credit)
                motion_plane = (normal, feed_motion_boundary(feed, normal, workspace_upper))

                def on_feed_step(clear, view_clear):
                    if clear and staged_row.before is None:
                        staged_row.before = sample_positions()
                    still = (clear and not staged_row.done and staged_row.ticks >= staged_row.drive_ticks
                             and stationary_feed(exclude=parcel))
                    staged_row.step(clear, stationary=still)
                    if clear and staged_row.settled and pending is None and view_clear():
                        capture_ready('overlapped_row_settled', staged_row.ticks * dt)

        def execute_with_lookahead(*, regrasp_start=False):
            try:
                return execute_delivery(candidates, rank, args.cache.resolve(), out, sim, robot, parcel,
                                        sensors, render=not args.headless, dynamics_control=True,
                                        transport_plan=transport, event_handoff=True, blend_transport=True,
                                        extra_obstacles=extra, on_first_motion=start_motion.append,
                                        on_pick_view_clear=on_clear, pickup_camera_plane=plane,
                                        on_row_feed_step=on_feed_step, feed_motion_plane=motion_plane,
                                        adaptive_lift=args.adaptive_lift,
                                        guard_return_margin=args.overlap_row_feed,
                                        recover_low_slip=args.recover_low_slip,
                                        on_release_plan_update=update_release_obstacle,
                                        adaptive_transport=feeder is not None and args.adaptive_lift,
                                        regrasp_start=regrasp_start, effort_screen=effort_screen)
            finally:
                if staged_row is not None:
                    staged_row.pause()

        observed = execute_with_lookahead()
        recovery = None
        if rejected_before_pregrasp_motion(observed):
            from .reachability import ArmIK

            timing = json.loads((out / 'online_plan_timing.json').read_text())
            first = next(row for row in json.loads(candidates.read_text())['passed'] if row['rank'] == rank)
            urdf = args.cache.resolve() / 'er7_910_robotiq_sim.urdf'
            failed_pose = ArmIK(urdf).fk(first['contact_joints_rad'])
            retry_out = out / 'pregrasp_alternative'
            retry_out.mkdir(exist_ok=True)
            retry_start = time.perf_counter()
            retry = prepare_plan(args.cache.resolve(), retry_out, dt, worker, startup, 0., completed,
                                 release_clearance=release_clearance, centered_contact=args.centered_contact,
                                 extended_release=True, failed_pose=failed_pose, return_forecast=measured_return(),
                                 reuse_prediction_from=out, only_instance_rank=timing['selected_instance_rank'])
            recovery = dict(trigger='pregrasp_path_blocked', first_attempt_out=str(out), first_rank=rank,
                            replan_out=str(retry_out), replan_wall_s=time.perf_counter() - retry_start)
            if retry is not None:
                candidates, rank, transport, observed_center, extra, plan = retry
                update_release_obstacle(plan)
                out = retry_out
                recovery['second_rank'] = rank
                observed = execute_with_lookahead()

        grip_attempts = []
        failed_poses = []
        while can_retry_grip(observed['result'], grip_attempts):
            from isaaclab_pipeline.grasp_self_filter import RobotSelfGeometry
            from .reachability import ArmIK

            first = next(row for row in json.loads(candidates.read_text())['passed'] if row['rank'] == rank)
            urdf = args.cache.resolve() / 'er7_910_robotiq_sim.urdf'
            failed_poses.append(ArmIK(urdf).fk(first['contact_joints_rad']))
            recovery = dict(trigger=observed['result'], first_attempt_out=str(out), first_rank=rank,
                            first_execution_wall_s=observed['execution_wall_s'])
            grip_attempts.append(recovery)
            retry_start = time.perf_counter()
            retry_out = initial_out / ('after_grip_recovery' if len(grip_attempts) == 1
                                       else 'after_grip_recovery_02')
            if recovery_self_geometry is None:
                recovery_self_geometry = RobotSelfGeometry(urdf)
            if pending is not None:
                pending_stop.set()
                if not pending.cancel():
                    pending.result()
                pending = pending_stop = None
                capture_trigger.clear()
            capture(camera, sim, robot, feed, retry_out, self_geometry=recovery_self_geometry)
            retry = prepare_plan(args.cache.resolve(), retry_out, dt, worker, startup, 0., completed,
                            release_clearance=release_clearance, centered_contact=args.centered_contact,
                            extended_release=True, failed_pose=failed_poses,
                            return_forecast=measured_return(regrasp=True),
                            return_target_padding=REGRASP_TARGET_PADDING_M)
            retry, retry_out, retry_failure = jog_until_plan(
                retry, retry_out, retry_out, failed_pose=failed_poses, self_geometry=recovery_self_geometry)
            recovery['replan_wall_s'] = time.perf_counter() - retry_start
            recovery['replan_out'] = str(retry_out)
            if retry is None:
                recovery['replan_failure'] = retry_failure
                break
            if retry is not None:
                retry_index, retry_distance = match_sample(retry)
                recovery['association_distance_m'] = retry_distance
                observed_shift = float(np.linalg.norm(retry[3] - observed_center))
                if observed['result'] == 'approach_displacement_recovered':
                    recovery['observed_target_shift_m'] = observed_shift
                if retry_distance <= .08 and (observed['result'] != 'approach_displacement_recovered'
                                              or observed_shift <= .045):
                    index, association_distance = retry_index, retry_distance
                    out = retry_out
                    candidates, rank, transport, observed_center, extra, plan = retry
                    parcel, record, sensors = available[index]
                    update_release_obstacle(plan)
                    recovery['second_rank'] = rank
                    observed = execute_with_lookahead(regrasp_start=True)
                else:
                    recovery['replan_failure'] = 'recovery_association_rejected'
                    break
        released = time.perf_counter()
        interval = (start_motion[0] - previous_release_wall
                    if previous_release_wall is not None and start_motion else None)
        results.append(dict(cycle=cycle + 1, result=observed['result'], selected_rank=rank,
                            sample=record['path'], out_dir=str(out), inter_pick_wall_s=interval,
                            association_distance_m=association_distance,
                            prefetched_association_distance_m=prefetched_association_distance,
                            sensing_and_plan_wall_s=online_wait,
                            settle_before_grasp=settle,
                            used_prefetch=prefetched,
                            recovery_baseline_reused=recovery_baseline_reused,
                            prefetch_covered_wall_s=covered_wall_s, prefetch_exposed_wall_s=exposed_wall_s,
                            next_capture_trigger=capture_trigger or None,
                            low_slip_recovery=recovery,
                            grip_recovery_attempts=grip_attempts,
                            sim_motion_and_events_s=observed['measured_stage_sim_s'],
                            execution_wall_s=observed['execution_wall_s']))
        if observed['result'] != 'physical_delivery_verified':
            break
        previous_release_wall = released
        available.pop(index)
        completed.append(new_obstacle)
    write_report(root / 'online_run_summary.json', dict(
        requested=len(samples), verified=sum(row['result'] == 'physical_delivery_verified' for row in results),
        feed_surface='rubber_trial' if getattr(args, 'feed_rubber_belt', False) else 'authored_default',
        row_feed_forward_compensation_s=row_compensation_s,
        row_feed_brake='cosine' if smooth_feed_brake else 'linear',
        overlap_row_feed=args.overlap_row_feed,
        recover_low_slip=args.recover_low_slip,
        schedule='transport lookahead' if args.online_lookahead else 'serial perception/planning benchmark',
        effort_worker_startup_wall_s=effort_startup,
        task_wall_s=time.perf_counter() - task_start,
        cycles=results, feeder_events=feed_events, worker_pid=worker.process.pid))
