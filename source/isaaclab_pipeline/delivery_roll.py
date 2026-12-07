"""Choose an upright delivery branch with a short, checked withdrawal."""
import numpy as np

from isaaclab_pipeline.geometry import suction_tcp_orientations


def released_payload_stable(velocity, on_belt, gripper_state):
    velocity = np.asarray(velocity, dtype=float)
    return bool(on_belt and gripper_state == -1.0 and velocity.shape == (6,)
                and np.isfinite(velocity).all()
                and np.linalg.norm(velocity[:3]) < .03
                and np.linalg.norm(velocity[3:]) < .15)


class ReleaseStabilityTracker:
    """Count consecutive physics observations, including during withdrawal."""

    def __init__(self, target_index):
        self.target_index = int(target_index)
        self.observations = 0

    def update(self, velocity, on_belt, gripper_state):
        return self.update_released(velocity, on_belt, gripper_state == -1.0)

    def update_released(self, velocity, on_belt, release_confirmed):
        """A prior object's open feedback survives closing on the next object."""
        stable = bool(release_confirmed) and released_payload_stable(velocity, on_belt, -1.0)
        self.observations = self.observations + 1 if stable else 0
        return self.observations >= 3


def select_delivery_roll(planner, names, start, release_position, original_goal, speed,
                         *, handoff_clear=None, goal_clear=None,
                         minimum_retreat_z_m=None, original_retreat_positions=None):
    start = np.asarray(start, dtype=float)
    position = np.asarray(release_position, dtype=float)
    original_span = float(np.max(np.abs(np.asarray(original_goal) - start)))
    original_retreat_cost = 0.
    if original_retreat_positions is not None:
        rows = np.asarray(original_retreat_positions, dtype=float)
        target_z = max(position[2] + .04,
                       minimum_retreat_z_m if minimum_retreat_z_m is not None else position[2])
        end = len(rows) - 1
        for index, row in enumerate(rows[1:], 1):
            tcp, _ = planner.tcp_pose(names, row)
            if tcp[2] >= target_z and (handoff_clear is None or handoff_clear(row)):
                end = index
                break
        original_retreat_cost = float(np.max(np.sum(
            np.abs(np.diff(rows[:end + 1], axis=0)), axis=0)))
    original_cost = original_span + original_retreat_cost
    candidates = []
    camera_rejected = 0
    for quaternion in suction_tcp_orientations([0., 0., 1.], roll_count=16):
        for candidate in planner.analytic_goal_candidates(names, start, position, quaternion):
            goal = np.asarray(candidate["joint_positions"], dtype=float)
            span = float(np.max(np.abs(goal - start)))
            if span < (original_cost if original_retreat_positions is not None else original_span * .95):
                # Filter before the bounded expensive path checks so blocked
                # wrist rolls cannot consume the entire candidate budget.
                if goal_clear is not None and not goal_clear(goal):
                    camera_rejected += 1
                    continue
                candidates.append((span, quaternion, goal))
    attempts = []
    best = None
    best_cost = original_cost
    for span, quaternion, goal in sorted(candidates, key=lambda c: c[0])[:4]:
        direct = planner.plan_pose_interpolated(
            names, start, position, quaternion, selected_goal_positions=goal,
            minimum_duration_s=0., maximum_joint_speed_rad_s=speed,
            collision_sample_count=64)
        record = {"joint_span_rad": span, "direct_status": direct.status}
        attempts.append(record)
        if not direct.success:
            continue
        top = position + [0., 0., .04]
        if minimum_retreat_z_m is not None:
            top[2] = max(top[2], float(minimum_retreat_z_m))
        retreat = planner.plan_cartesian_line_interpolated(
            names, goal, top, quaternion, minimum_duration_s=0.,
            maximum_joint_speed_rad_s=speed, sample_spacing_m=.003)
        record["retreat_status"] = retreat.status
        if not retreat.success:
            continue
        # A shorter delivery is not a win if it forces a camera-clearance trip.
        if handoff_clear is not None:
            record["handoff_camera_clear"] = bool(handoff_clear(retreat.selected_goal))
            if not record["handoff_camera_clear"]:
                continue
        cost = span + float(np.max(np.sum(np.abs(np.diff(retreat.positions, axis=0)), axis=0)))
        record["transport_and_retreat_joint_cost_rad"] = cost
        if cost >= best_cost:
            continue
        fallback = planner.plan_pose_interpolated(
            names, start, top, quaternion, selected_goal_positions=retreat.selected_goal,
            minimum_duration_s=0., maximum_joint_speed_rad_s=speed,
            collision_sample_count=64)
        record["fallback_status"] = fallback.status
        if not fallback.success:
            continue
        best_cost = cost
        best = {"direct": direct, "retreat": retreat, "fallback": fallback,
                "quaternion": quaternion, "predrop_position": top}
    return best, {"selected": best is not None, "original_joint_span_rad": original_span,
                  "original_retreat_joint_cost_rad": original_retreat_cost,
                  "original_transport_and_retreat_joint_cost_rad": original_cost,
                  "selected_joint_cost_rad": best_cost, "attempts": attempts,
                  "camera_rejected_goals": camera_rejected,
                  "eligible_goals": len(candidates)}


def select_continuous_delivery_roll(planner, names, lift, drop, release_position,
                                    speed, target_name, *, goal_clear=None,
                                    collision_positions=None, maximum_efficiency=2.25):
    """Rank the whole loaded path, without requiring an unused upward retreat."""
    import time
    from isaaclab_pipeline.extraction_routes import (
        payload_release_options, payload_release_center_supported)

    started = time.perf_counter()
    delivery = drop.get('direct_release_trajectory')
    if delivery is None:
        rows = np.vstack([drop['trajectory'].positions, drop['release_trajectory'].positions[1:]])
    else:
        rows = np.asarray(delivery.positions)
    prefix = np.asarray(lift.positions)
    baseline = np.vstack([prefix, rows[1:]])
    def cost(path):
        return float(np.max(np.abs(np.diff(path, axis=0)).sum(axis=0)))
    original_cost = best_cost = cost(baseline)
    position = np.asarray(release_position)
    report = {'selected': False, 'policy': 'whole_loaded_path_no_unused_retreat',
              'original_joint_travel_rad': original_cost, 'attempts': []}
    payload = getattr(planner, '_attached_payload_box', None)
    fixtures = [box for name, box in getattr(planner, '_collision_cuboids', {}).items()
        if name in ('feed_slope', 'conveyor_section_a', 'conveyor_section_b',
                    'slope_stop', 'robot_platform', 'robot_platform_pedestal', 'ground')]
    if payload is None or not fixtures:
        return None, {**report, 'reason': 'missing_payload_or_support_geometry'}
    quaternions = suction_tcp_orientations([0., 0., 1.], roll_count=16)
    options = payload_release_options([
        {'release_position': position.tolist(), 'drop_quaternion_wxyz': q,
         'drop_roll_index': index} for index, q in enumerate(quaternions)], payload, fixtures)
    options = [o for o in options if np.allclose(o['release_position'], position, atol=1e-7, rtol=0.)]
    supported = [o for o in options if payload_release_center_supported(o, payload, fixtures)]
    report['unsupported_release_rolls'] = len(options) - len(supported)
    options = supported
    if not options:
        return None, {**report, 'reason': 'no_same_position_clearance_safe_roll'}
    solutions = planner.analytic_batch_goal_candidates(names, prefix[-1],
        [position]*len(options), [o['drop_quaternion_wxyz'] for o in options])
    prefix_travel = np.abs(np.diff(prefix, axis=0)).sum(axis=0)
    candidates = []
    for option, records in zip(options, solutions):
        for record in records:
            goal = np.asarray(record['joint_positions'])
            bound = float(np.max(prefix_travel + np.abs(goal - prefix[-1])))
            if bound < original_cost - 1e-7 and (goal_clear is None or goal_clear(goal)):
                candidates.append((bound, option, goal))
    best = None
    for bound, option, goal in sorted(candidates, key=lambda item: item[0])[:4]:
        direct = planner.plan_pose_interpolated(names, prefix[-1], position,
            option['drop_quaternion_wxyz'], selected_goal_positions=goal,
            minimum_duration_s=0., maximum_joint_speed_rad_s=speed, collision_sample_count=64)
        attempt = {'roll_index': option['drop_roll_index'], 'joint_travel_bound_rad': bound,
                   'direct_status': direct.status}
        report['attempts'].append(attempt)
        if not direct.success:
            continue
        efficiency = planner.trajectory_tcp_path_efficiency(direct)
        attempt['tcp_path_efficiency'] = efficiency
        if not np.isfinite(efficiency) or efficiency > maximum_efficiency:
            continue
        values = np.vstack([prefix, direct.positions[1:]])
        value = cost(values)
        attempt['whole_joint_travel_rad'] = value
        if value >= best_cost - 1e-7:
            continue
        proof = planner.check_attached_transfer(names,
            collision_positions(values) if collision_positions is not None else values, target_name)
        attempt['complete_loaded_curve_check'] = proof
        if not proof['passed']:
            continue
        best_cost = value
        best = {'direct': direct, 'option': option, 'quaternion': option['drop_quaternion_wxyz']}
    report.update(selected=best is not None, eligible_goals=len(candidates),
                  selected_joint_travel_rad=best_cost, wall_s=time.perf_counter()-started,
                  fixed_release_xyz=True, unused_upward_retreat_required=False)
    return best, report


def refine_composed_delivery_roll(planner, route, target_name, speed,
                                  maximum_efficiency, minimum_lift_m, compose,
                                  *, collision_positions=None, interpolation='natural',
                                  goal_clear=None, stop_requested=None):
    """Refine an already checked loaded curve; rank the actual composed C2 path."""
    import time
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    from isaaclab_pipeline.extraction_routes import (
        payload_release_options, planned_lift_gains, payload_release_center_supported)

    started = time.perf_counter()
    original = route['chain']
    names, boundary = original.joint_names, route['boundary']
    values = np.asarray(original.positions)
    prefix = values[:boundary+1].copy()
    position, _ = planner.tcp_pose(names, values[-1])
    report = dict(selected=False, attempts=[], policy='checked_composed_curve_dynamics',
                  original_duration_s=route['duration_s'], fixed_release_xyz=True,
                  fixed_grasp=True, background_only=True)
    if stop_requested is not None and stop_requested():
        return route, {**report, 'stopped': True, 'wall_s': time.perf_counter()-started}
    payload = getattr(planner, '_attached_payload_box', None)
    fixtures = [box for name, box in getattr(planner, '_collision_cuboids', {}).items()
        if name in ('feed_slope', 'conveyor_section_a', 'conveyor_section_b',
                    'slope_stop', 'robot_platform', 'robot_platform_pedestal', 'ground')]
    if payload is None or not fixtures or len(prefix) < 2:
        return route, {**report, 'reason': 'missing_payload_support_or_lift'}
    options = payload_release_options([
        dict(release_position=np.asarray(position).tolist(), drop_quaternion_wxyz=q,
             drop_roll_index=i)
        for i, q in enumerate(suction_tcp_orientations([0., 0., 1.], roll_count=16))],
        payload, fixtures)
    options = [o for o in options if np.allclose(o['release_position'], position,
                                                atol=1e-7, rtol=0.)]
    supported = [o for o in options if payload_release_center_supported(o, payload, fixtures)]
    report['unsupported_release_rolls'] = len(options) - len(supported)
    options = supported
    if not options:
        return route, {**report, 'reason': 'no_same_position_clearance_safe_roll'}
    groups = planner.analytic_batch_goal_candidates(names, prefix[-1],
        [position]*len(options), [o['drop_quaternion_wxyz'] for o in options])
    original_travel = float(np.max(np.abs(np.diff(values, axis=0)).sum(axis=0)))
    prefix_travel = np.abs(np.diff(prefix, axis=0)).sum(axis=0)
    candidates = []
    for option, records in zip(options, groups):
        for record in records:
            goal = np.asarray(record['joint_positions'])
            bound = float(np.max(prefix_travel+np.abs(goal-prefix[-1])))
            if bound < original_travel-1e-7 and (goal_clear is None or goal_clear(goal)):
                candidates.append((bound, option, goal))
    lift = PlannedTrajectory(True, original.status+'_CHECKED_PREFIX', names,
        positions=prefix, velocities=np.gradient(prefix, original.interpolation_dt, axis=0),
        selected_goal=prefix[-1].copy(), interpolation_dt=original.interpolation_dt)
    best = route
    for bound, option, goal in sorted(candidates, key=lambda item: item[0])[:4]:
        if stop_requested is not None and stop_requested():
            break
        direct = planner.plan_pose_interpolated(names, prefix[-1], position,
            option['drop_quaternion_wxyz'], selected_goal_positions=goal,
            minimum_duration_s=0., maximum_joint_speed_rad_s=speed, collision_sample_count=64)
        attempt = dict(roll_index=option['drop_roll_index'], joint_travel_bound_rad=bound,
                       direct_status=direct.status)
        report['attempts'].append(attempt)
        if not direct.success:
            continue
        efficiency = planner.trajectory_tcp_path_efficiency(direct)
        attempt['tcp_path_efficiency'] = efficiency
        if not np.isfinite(efficiency) or efficiency > maximum_efficiency:
            continue
        chain, split, blend, duration = compose(lift, direct)
        check_limits = getattr(planner, 'check_source_joint_limits', None)
        if callable(check_limits):
            proof = check_limits(names, chain.positions, interpolation)
            attempt['joint_limit_check'] = proof
            if not proof['passed']:
                continue
        gains = planned_lift_gains(planner, names, chain.positions[0], chain.positions[split])
        attempt.update(tcp_lift_m=gains[0], payload_center_lift_m=gains[1])
        if min(gains) < minimum_lift_m:
            continue
        proof = planner.check_attached_transfer(names,
            collision_positions(chain.positions) if collision_positions is not None else chain.positions,
            target_name)
        attempt['complete_curve_check'] = proof
        if not proof['passed']:
            continue
        if duration is None or not np.isfinite(duration) or duration <= 0.:
            attempt['reason'] = 'invalid_dynamics_duration'
            continue
        attempt['reference_duration_s'] = float(duration)
        if duration >= best['duration_s']-1e-6:
            continue
        best = dict(lift=lift, delivery=direct, chain=chain, boundary=split,
                    blend=blend, duration_s=float(duration), changed=True,
                    lift_position=np.asarray(planner.tcp_pose(names, chain.positions[split])[0]),
                    release_option=option)
        report.update(selected=True, selected_roll_index=option['drop_roll_index'],
                      selected_complete_curve_check=proof)
    report.update(selected_duration_s=best['duration_s'], eligible_goals=len(candidates),
                  wall_s=time.perf_counter()-started)
    return best, report


def apply_composed_delivery_roll(drop, route):
    """Keep the release event and recovery metadata on the checked endpoint."""
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    direct, option = route['delivery'], route['release_option']
    goal = np.asarray(direct.selected_goal).copy()
    drop.update(trajectory=direct, direct_release_trajectory=direct, retreat_trajectory=None,
        release_trajectory=PlannedTrajectory(True, 'RELEASE_AT_TRANSPORT_ENDPOINT',
            direct.joint_names, positions=goal[None], velocities=np.zeros((1, len(goal))),
            selected_goal=goal.copy(), interpolation_dt=direct.interpolation_dt),
        selected_option={**drop.get('selected_option', {}), **option,
            'predrop_position': list(option['release_position']),
            'release_goal_policy': 'direct_checked_transport_endpoint'},
        release_segment=dict(success=True, acceptable=True, distance_m=0.,
            release_position=list(option['release_position']),
            status='RELEASE_AT_TRANSPORT_ENDPOINT', support_contact_exemption=False),
        direct_release_diagnostics={**drop.get('direct_release_diagnostics', {}),
            'accepted': True, 'status': direct.status, 'fallback': None,
            'release_position_m': list(option['release_position']),
            'release_quaternion_wxyz': list(option['drop_quaternion_wxyz']),
            'composed_roll_refinement': True})
