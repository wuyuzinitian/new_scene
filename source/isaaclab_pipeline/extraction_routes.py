"""Collision-checked bent extraction when a single Cartesian line is blocked."""
import numpy as np

from .geometry import quat_wxyz_to_matrix

LIFT_CHECKPOINT_RESERVE_M = .001


def cuboid_top_over_footprint(box, xy_min, xy_max, footprint=None):
    """Highest box surface inside a vertical footprint, not its global AABB top."""
    center = np.asarray(box['center'], dtype=float)
    rotation = quat_wxyz_to_matrix(box['quaternion_wxyz'])
    half = np.asarray(box['dimensions'], dtype=float) * .5
    if footprint is None:
        footprint = np.array([[xy_min[0], xy_min[1]], [xy_max[0], xy_min[1]],
                              [xy_max[0], xy_max[1]], [xy_min[0], xy_max[1]]])
    footprint = np.asarray(footprint, dtype=float)
    best = None
    for axis in range(3):
        if abs(rotation[2, axis]) < 1.e-12:
            continue
        face_center = center + rotation[:, axis] * half[axis] * np.sign(rotation[2, axis])
        u, v = [rotation[:, i] * half[i] for i in range(3) if i != axis]
        polygon = [face_center + a*u + b*v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for first, second in zip(footprint, np.roll(footprint, -1, axis=0)):
            edge = second - first
            normal = np.array([-edge[1], edge[0]])
            clipped = []
            for previous, current in zip(polygon[-1:] + polygon[:-1], polygon):
                a = float((previous[:2] - first) @ normal)
                b = float((current[:2] - first) @ normal)
                if (a >= 0.) != (b >= 0.):
                    clipped.append(previous + (current - previous) * a / (a - b))
                if b >= 0.:
                    clipped.append(current)
            polygon = clipped
            if not polygon:
                break
        if polygon:
            top = max(float(vertex[2]) for vertex in polygon)
            best = top if best is None else max(best, top)
    return best


def payload_release_options(options, payload, fixtures, clearance_m=.03,
                            require_supported_center=False):
    """Place the rotated payload above overlapping calibrated fixture tops."""
    local = np.asarray(payload['local_pose'], dtype=np.float64)
    half_size = np.asarray(payload['dimensions'], dtype=np.float64) * .5
    if (local.shape != (4, 4) or half_size.shape != (3,)
            or not np.isfinite(local).all() or not np.isfinite(half_size).all()
            or np.any(half_size <= 0.) or not np.isfinite(clearance_m)
            or clearance_m < 0.):
        raise ValueError('Invalid attached payload or release clearance')
    result = []
    from scipy.spatial import ConvexHull
    signs = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    for option in options:
        if require_supported_center and not payload_release_center_supported(option, payload, fixtures):
            continue
        position = np.asarray(option['release_position'], dtype=np.float64).copy()
        rotation = quat_wxyz_to_matrix(option['drop_quaternion_wxyz'])
        offset = rotation @ local[:3, 3]
        extent = np.abs(rotation @ local[:3, :3]) @ half_size
        projected = (signs * half_size) @ (rotation @ local[:3, :3]).T
        projected = projected[:, :2] + position[:2] + offset[:2]
        footprint = projected[ConvexHull(projected).vertices]
        support_top = -float('inf')
        supports = []
        for box in fixtures:
            center = np.asarray(box['center'], dtype=np.float64)
            box_extent = np.abs(quat_wxyz_to_matrix(box['quaternion_wxyz'])) @ (
                np.asarray(box['dimensions'], dtype=np.float64) * .5)
            if np.all(np.abs(position[:2] + offset[:2] - center[:2])
                      <= extent[:2] + box_extent[:2]):
                top = cuboid_top_over_footprint(
                    box, position[:2] + offset[:2] - extent[:2],
                    position[:2] + offset[:2] + extent[:2], footprint)
                if top is not None:
                    support_top = max(support_top, top)
                    supports.append(box['name'])
        minimum = support_top - offset[2] + extent[2] + clearance_m
        position[2] = max(position[2], minimum)
        predrop = np.asarray(option.get('predrop_position', position), dtype=np.float64).copy()
        predrop[2] = max(predrop[2], position[2])
        result.append({**option, 'release_position': position.tolist(),
            'predrop_position': predrop.tolist(),
            'payload_release_geometry': {
                'support_names': supports, 'clearance_m': float(clearance_m),
                'bottom_offset_from_tcp_m': float(offset[2] - extent[2]),
                'minimum_release_tcp_z_m': float(minimum) if supports else None}})
    return result


def payload_release_center_supported(option, payload, fixtures, margin_m=.02):
    """A wrist-roll shortcut must not move an offset payload off the belt."""
    belts = [box for box in fixtures
             if box['name'] in ('conveyor_section_a', 'conveyor_section_b')]
    if not belts:
        return True
    local = np.asarray(payload.get('nominal_local_pose', payload['local_pose']), dtype=float)
    position = np.asarray(option['release_position'], dtype=float)
    if (local.shape != (4, 4) or position.shape != (3,)
            or not np.isfinite(local).all() or not np.isfinite(position).all()
            or not np.isfinite(margin_m) or margin_m < 0.):
        return False
    center = position + quat_wxyz_to_matrix(option['drop_quaternion_wxyz']) @ local[:3, 3]
    for belt in belts:
        belt_local = quat_wxyz_to_matrix(belt['quaternion_wxyz']).T @ (
            center - np.asarray(belt['center'], dtype=float))
        if np.all(np.abs(belt_local[:2]) <= np.asarray(belt['dimensions'])[:2] * .5 - margin_m):
            return True
    return False


def _direct_release_result(direct, option, attempts, diagnostics):
    from .curobo_planner import PlannedTrajectory
    goal = np.asarray(direct.positions[-1])
    marker = PlannedTrajectory(True, 'RELEASE_AT_TRANSPORT_ENDPOINT', tuple(direct.joint_names),
        positions=goal[None].copy(), velocities=np.zeros((1, len(goal))),
        selected_goal=goal.copy(), interpolation_dt=direct.interpolation_dt)
    selected = {**option, 'predrop_position': list(option['release_position']),
                'release_goal_policy': 'direct_checked_transport_endpoint'}
    return dict(trajectory=direct, direct_release_trajectory=direct,
        release_trajectory=marker,
        release_segment={'success': True, 'acceptable': True, 'status': marker.status,
            'release_position': option['release_position'], 'height_offset_m': 0.,
            'distance_m': 0., 'support_contact_exemption': False},
        retreat_trajectory=None, selected_option=selected, attempts=attempts,
        lift_ik_candidates=[], status=direct.status, direct_release_diagnostics=diagnostics)


def intermediate_release_height_options(options, higher, step_m=.025):
    """Fill the reachable-height gap without moving XY or changing clearance."""
    if not np.isfinite(step_m) or step_m <= 0.:
        raise ValueError('Release height step must be finite and positive')
    result = []
    stale = {'predrop_joint_positions', 'predrop_joint_candidates', 'cached_predrop_height_m', 'predrop_camera_clear',
             'exact_release_analytic_solution_count', 'exact_release_analytic_ik'}
    for option in options:
        position = np.asarray(option['release_position'], dtype=float)
        ceilings = [float(item['release_position'][2]) for item in higher
                    if np.allclose(item['release_position'][:2], position[:2], atol=1e-7, rtol=0.)
                    and item['release_position'][2] > position[2]+step_m]
        if not ceilings:
            continue
        ceiling = min(ceilings)
        for height in np.arange(position[2]+step_m, ceiling-1e-8, step_m):
            raised = [*position[:2], float(height)]
            result.append({**{k:v for k,v in option.items() if k not in stale},
                'release_position': raised, 'predrop_position': raised.copy(),
                'predrop_joint_source': 'analytic_intermediate_release_height',
                'release_height_policy': 'checked_intermediate_height'})
    return result


def plan_direct_loaded_release(planner, names, start, options, target_name, speed,
                               maximum_efficiency, collision_positions=None,
                               loaded_prefix=None, goal_clear=None, complete_check=None,
                               interpolation='natural', complete_execution_only=False,
                               complete_batch_check=None):
    """Try the real release goal before requiring an unnecessary hover/downstroke."""
    if not options:
        return None
    records = planner.analytic_batch_goal_candidates(
        names, start, [option['release_position'] for option in options],
        [option['drop_quaternion_wxyz'] for option in options])
    ranked = [(option, candidate) for option, candidates in zip(options, records)
              for candidate in candidates]
    if loaded_prefix is not None:
        travel = np.abs(np.diff(np.asarray(loaded_prefix), axis=0)).sum(axis=0)
        ranked.sort(key=lambda pair: float(np.max(
            travel + np.abs(np.asarray(pair[1]['joint_positions']) - start))))
    attempts = []
    joined_execution_check = (complete_execution_only and loaded_prefix is not None and complete_check is not None
                              and collision_positions is not None)
    pending_paths = {}
    pending_efficiencies, pending_proofs = {}, {}
    batch_counts = {'strict_option_batch_count': 0, 'strict_option_batch_paths': 0,
                    'complete_proof_batch_count': 0, 'complete_proof_batch_paths': 0,
                    'complete_proof_batch_reported_paths': 0}
    batch_after_rejection = False
    batch_planner = getattr(planner, 'plan_fixed_goal_options_interpolated', None)
    for candidate_index, (option, candidate) in enumerate(ranked):
        if goal_clear is not None and not goal_clear(candidate['joint_positions']):
            continue
        if (batch_after_rejection and joined_execution_check and goal_clear is None
                and callable(batch_planner) and candidate_index not in pending_paths):
            stop = min(len(ranked), candidate_index+8)
            paths = batch_planner(names, start,
                [row[1]['joint_positions'] for row in ranked[candidate_index:stop]], speed)
            if len(paths) != stop-candidate_index:
                raise RuntimeError('Incomplete direct-release option batch')
            batch_counts['strict_option_batch_count'] += 1
            batch_counts['strict_option_batch_paths'] += len(paths)
            pending_paths.update({candidate_index+i: path for i, path in enumerate(paths)})
            qualified = []
            if complete_batch_check is not None:
                for owner,path in enumerate(paths, candidate_index):
                    if not path.success:
                        continue
                    efficiency = planner.trajectory_tcp_path_efficiency(path)
                    pending_efficiencies[owner] = efficiency
                    if np.isfinite(efficiency) and efficiency <= maximum_efficiency:
                        qualified.append(owner)
                if qualified:
                    proofs = complete_batch_check([
                        {'direct_release_trajectory': pending_paths[owner]} for owner in qualified])
                    if (not proofs or len(proofs)>len(qualified)
                            or (len(proofs)<len(qualified) and not proofs[-1]['passed'])):
                        raise RuntimeError('Incomplete direct-release complete-proof batch')
                    batch_counts['complete_proof_batch_count'] += 1
                    batch_counts['complete_proof_batch_paths'] += len(qualified)
                    batch_counts['complete_proof_batch_reported_paths'] += len(proofs)
                    pending_proofs.update(zip(qualified, proofs))
        direct = pending_paths.pop(candidate_index) if candidate_index in pending_paths else (
            planner.plan_pose_interpolated(
                names, start, option['release_position'], option['drop_quaternion_wxyz'],
                selected_goal_positions=candidate['joint_positions'], minimum_duration_s=0.,
                maximum_joint_speed_rad_s=speed, collision_sample_count=64))
        record = {'release_position': option['release_position'],
                  'drop_roll_index': option.get('drop_roll_index'), 'status': direct.status}
        attempts.append(record)
        if not direct.success:
            continue
        limit_check = getattr(planner, 'check_source_joint_limits', None)
        if not joined_execution_check and collision_positions is not None and callable(limit_check):
            record['joint_limit_check'] = limit_check(names, direct.positions, interpolation)
            if not record['joint_limit_check']['passed']:
                continue
        efficiency = (pending_efficiencies.pop(candidate_index) if candidate_index in pending_efficiencies
                      else planner.trajectory_tcp_path_efficiency(direct))
        record['tcp_path_efficiency'] = efficiency
        if not np.isfinite(efficiency) or efficiency > maximum_efficiency:
            continue
        diagnostics = {
            'accepted': True, 'mode': 'no_hover_ik_requirement',
            'tcp_path_efficiency': efficiency, **batch_counts}
        if joined_execution_check:
            # A natural spline changes when the lift is prepended. Prove the
            # actual joined curve, not an extra standalone curve never executed.
            record['payload_check_scope'] = 'joined_execution_curve'
            record['joint_limit_check_scope'] = 'joined_execution_curve'
            diagnostics['payload_check_scope'] = 'joined_execution_curve'
        else:
            check = planner.check_attached_transfer(names,
                collision_positions(direct.positions) if collision_positions else direct.positions, target_name)
            record['complete_payload_check'] = check
            if not check['passed']:
                continue
            diagnostics['complete_payload_check'] = check
        result = _direct_release_result(direct, option, attempts, diagnostics)
        if complete_check is not None:
            proof = (pending_proofs.pop(candidate_index) if candidate_index in pending_proofs
                     else complete_check(result))
            record['complete_curve_check'] = proof
            if not proof['passed']:
                batch_after_rejection = True
                continue
            result['complete_curve_check'] = proof
            if joined_execution_check:
                record['complete_payload_check'] = proof
                diagnostics['complete_payload_check'] = proof
        return result
    return None


def attached_lift_probe(planner, names, contact_joints, lift_position, quaternion,
                        target_name, maximum_joint_speed_rad_s,
                        disabled_obstacles=()):
    """Screen a grasp with its payload before commitment; target starts enabled."""
    attached = False
    support_names = tuple(
        name for name in dict.fromkeys(disabled_obstacles)
        if name != target_name
    )
    try:
        attached = planner.attach_object(names, contact_joints, target_name)
        if not attached:
            return {"success": False, "status": "ATTACH_FAILED"}
        planner.set_obstacle_states(
            [(name, False) for name in support_names]
        )
        path = planner.plan_contact_escape_interpolated(
            names, contact_joints, lift_position, quaternion, target_name=target_name,
            minimum_duration_s=0., maximum_joint_speed_rad_s=maximum_joint_speed_rad_s,
            sample_spacing_m=.005)
        # Initial support contact is allowed only during separation. Restore
        # every support before accepting the extraction endpoint.
        planner.set_obstacle_states(
            [(name, True) for name in support_names]
            + [(target_name, False)]
        )
        valid, status = (
            planner.check_state(path.joint_names, path.selected_goal)
            if path.success
            else (False, path.status)
        )
        return {"success": bool(path.success and valid), "status": str(status),
                "contact_escape_check": getattr(planner, 'last_contact_escape_report', None)}
    finally:
        try:
            if attached:
                planner.detach_object()
        finally:
            planner.set_obstacle_states(
                [(name, True) for name in support_names]
                + [(target_name, True)]
            )


def repair_loaded_delivery(planner, lift, drop, check_complete, maximum_efficiency,
                           prefix_check=None):
    """Search once between fixed analytic endpoints, then prove the full cubic."""
    import time
    from .curobo_planner import PlannedTrajectory
    started = time.perf_counter()
    names = tuple(lift.joint_names)
    prefix = prefix_check(lift) if prefix_check is not None else None
    if prefix is not None and not prefix['passed']:
        # A global spline can couple both legs. Defer, rather than permanently
        # discard, this query until other lift geometries have been considered.
        return None, dict(accepted=False, status='DEFERRED_INVALID_FIXED_LIFT_PREFIX',
            solver='curobo_fixed_endpoint_js', deferred=True, joint_space_query_skipped=True,
            fixed_lift_prefix_check=prefix, wall_s=time.perf_counter()-started)
    goal = np.asarray(drop['release_trajectory'].selected_goal, dtype=float)
    path = planner.plan_joint_positions(names, lift.selected_goal, goal,
        max_attempts=1, timeout=.2, enable_graph=False)
    report = dict(accepted=False, status=path.status, solver='curobo_fixed_endpoint_js')
    if prefix is not None:
        report['fixed_lift_prefix_check'] = prefix
    if path.success:
        values = np.asarray(path.positions, dtype=float).copy()
        endpoints_ok = bool(tuple(path.joint_names) == names and values.ndim == 2
            and len(values) >= 2 and values.shape[1] == len(names) and np.isfinite(values).all()
            and np.max(np.abs(values[0] - lift.selected_goal)) <= .001
            and np.max(np.abs(values[-1] - goal)) <= .001)
        report['fixed_endpoints_ok'] = endpoints_ok
        if endpoints_ok:
            values[0], values[-1] = lift.selected_goal, goal
            direct = PlannedTrajectory(True, path.status, names, positions=values,
                velocities=np.gradient(values, path.interpolation_dt, axis=0),
                selected_goal=goal.copy(), interpolation_dt=path.interpolation_dt)
            efficiency = planner.trajectory_tcp_path_efficiency(direct)
            report['tcp_path_efficiency'] = efficiency
            if np.isfinite(efficiency) and efficiency <= maximum_efficiency:
                repaired = {**drop, 'trajectory': direct, 'direct_release_trajectory': direct}
                proof = check_complete(lift, repaired)
                report.update(accepted=bool(proof['passed']), complete_curve_check=proof)
                if proof['passed']:
                    report['wall_s'] = time.perf_counter() - started
                    repaired['direct_release_diagnostics'] = report
                    repaired['complete_curve_check'] = proof
                    return repaired, report
    report['wall_s'] = time.perf_counter() - started
    return None, report


def route_loaded_release(planner, lift, options, check_complete, maximum_efficiency,
                         goal_clear=None):
    """One bounded joint-space route to a valid analytic release endpoint."""
    from .curobo_planner import PlannedTrajectory
    names = tuple(lift.joint_names)
    report = {'accepted': False, 'joint_space_queries': 0}
    if not options:
        return None, {**report, 'reason': 'no_release_options'}
    if not planner.check_state(names, lift.selected_goal)[0]:
        return None, {**report, 'reason': 'invalid_lift_endpoint'}
    sets = planner.analytic_batch_goal_candidates(names, lift.selected_goal,
        [o['release_position'] for o in options], [o['drop_quaternion_wxyz'] for o in options])
    ranked = sorted([(float(np.max(np.abs(np.asarray(c['joint_positions'])-lift.selected_goal))), o, c)
        for o, group in zip(options, sets) for c in group], key=lambda row: row[0])
    valid = planner.check_states(names, [c['joint_positions'] for _, _, c in ranked]) if ranked else []
    for (_, option, candidate), clear in zip(ranked, valid):
        if not clear or (goal_clear is not None and not goal_clear(candidate['joint_positions'])):
            continue
        goal = np.asarray(candidate['joint_positions'], dtype=float)
        # This is an internal endpoint request, never an executable fallback.
        endpoint = PlannedTrajectory(True, 'ANALYTIC_RELEASE_ENDPOINT_REQUEST', names,
            positions=goal[None].copy(), selected_goal=goal.copy())
        request = _direct_release_result(endpoint, option, [], {})
        result, proof = repair_loaded_delivery(planner, lift, request, check_complete, maximum_efficiency)
        return result, {**proof, 'joint_space_queries': 1}
    return None, {**report, 'reason': 'no_valid_release_endpoint'}


def preflight_loaded_route(planner, names, contact_joints, target_name, lift_positions,
                           options, supports, concatenate, speed_limits, acceleration_limits,
                           minimum_lift_m, maximum_efficiency=2.25, interpolation='natural',
                           defer_timing=True, goal_clear=None, release_height_cache=(),
                           release_orientations=None, allow_repair=True,separated_tool_axis=None,
                           preserve_release_poses=False,lift_pose_options=(),prepared_release_option_factory=None):
    """Compile one full loaded route before commitment, keeping all safety checks."""
    import time
    import copy
    from .dynamics_client import source_cubic_collision_samples
    started = time.perf_counter()
    attached = planner.attach_object(names, contact_joints, target_name)
    report = {'success': False, 'attached': False, 'status': 'NO_CHECKED_COMPLETE_ROUTE',
              'extraction_attempts': [], 'joint_space_queries': 0}
    if not attached:
        return {**report, 'status': 'CUROBO_ATTACH_FAILED', 'wall_duration_s': time.perf_counter()-started}
    position, quaternion = planner.tcp_pose(names, contact_joints)
    fixtures = [box for name, box in planner._collision_cuboids.items() if name in (
        'feed_slope', 'conveyor_section_a', 'conveyor_section_b', 'slope_stop',
        'robot_platform', 'robot_platform_pedestal', 'ground')]
    expanded, release_positions = [], []
    from .geometry import suction_tcp_orientations
    orientations=(suction_tcp_orientations([0.,0.,1.],roll_count=16)
                  if release_orientations is None else release_orientations)
    for option in options:
        position_key = np.asarray(option['release_position'], dtype=float)
        if preserve_release_poses:
            expanded.append(dict(option))
            if not any(np.allclose(position_key,p,atol=1e-7,rtol=0.) for p in release_positions):
                release_positions.append(position_key.copy())
            continue
        if any(np.allclose(position_key, p, atol=1e-7, rtol=0.) for p in release_positions):
            continue
        release_positions.append(position_key.copy())
        for index, q in enumerate(orientations):
            expanded.append({**option, 'drop_quaternion_wxyz': q, 'drop_roll_index': index})
    expanded = payload_release_options(expanded, planner._attached_payload_box, fixtures,
                                       require_supported_center=True)
    report.update(input_release_option_count=len(options),
                  unique_release_position_count=len(release_positions),
                  expanded_release_option_count=len(expanded))
    higher = []
    if expanded and release_height_cache:
        from .geometry import cached_release_height_options, suction_tcp_orientations
        cached = cached_release_height_options(expanded[0], release_height_cache)
        heights = []
        for option in cached:
            release_position = np.asarray(option['release_position'], dtype=float)
            if (any(np.allclose(release_position, old, atol=1e-7, rtol=0.) for old in release_positions)
                    or any(np.allclose(release_position, old, atol=1e-7, rtol=0.) for old in heights)):
                continue
            heights.append(release_position.copy())
            for index, q in enumerate(orientations):
                higher.append({**option, 'drop_quaternion_wxyz': q, 'drop_roll_index': index})
        higher = payload_release_options(higher, planner._attached_payload_box, fixtures,
                                         require_supported_center=True)
    report['fallback_release_option_count'] = len(higher)
    intermediate = intermediate_release_height_options(expanded, higher)
    report['intermediate_release_option_count'] = len(intermediate)
    candidates = []
    for target in [*lift_positions, *(position+d for d in workspace_lift_displacements(
            position, max(.12, minimum_lift_m + LIFT_CHECKPOINT_RESERVE_M)))]:
        target = np.asarray(target, dtype=float)
        if target[2]-position[2] >= minimum_lift_m-1e-8 and not any(
                np.allclose(target, prior, atol=1e-6, rtol=0.) for prior in candidates):
            candidates.append(target)
    # RGB-D and FK anchoring can produce near-identical endpoints. Keep every
    # candidate, but try distinct directions before repeating the same IK line.
    distinct, nearby = [], []
    for target in candidates:
        if any(np.linalg.norm(target-prior) < .005 for prior in distinct):
            nearby.append(target)
        else:
            distinct.append(target)
    candidates = [*distinct, *nearby]
    report['deferred_nearby_lift_count'] = len(nearby)
    mask, screen = planner.analytic_constant_attitude_lines(names, contact_joints, candidates, quaternion)
    report['lift_endpoint_screen'] = screen
    contact_flags = [(s, False) for s in dict.fromkeys((*supports, target_name))]
    full_flags = [(s, True) for s in dict.fromkeys(supports) if s != target_name]+[(target_name, False)]
    def samples(q):
        return source_cubic_collision_samples(q, interpolation=interpolation)
    def prove(lift, drop):
        route = optimize_loaded_extraction(planner, lift, drop['direct_release_trajectory'],
            target_name, supports, [], concatenate, speed_limits, acceleration_limits,
            maximum_efficiency, minimum_lift_m=minimum_lift_m, candidate_count=0,
            blend_half_window=24, collision_positions=samples, defer_timing=defer_timing,
            interpolation=interpolation)
        limit_check = getattr(planner, 'check_source_joint_limits', None)
        if callable(limit_check):
            limit_proof = limit_check(names, route['chain'].positions, interpolation)
            if not limit_proof['passed']:
                return limit_proof
        proof = planner.check_attached_transfer(names, samples(route['chain'].positions), target_name)
        gains = planned_lift_gains(planner, names, contact_joints, route['chain'].positions[route['boundary']])
        if min(gains) < minimum_lift_m:
            return {**proof, 'passed': False, 'reason': 'insufficient_planned_lift'}
        if proof['passed']:
            drop.update(optimized_loaded_chain=route['chain'], loaded_chain_alternatives=[],
                        extraction_route_comparison=route['report'])
        return proof
    def accepted(lift, target, drop, proof, drop_started):
        drop['wall_duration_s'] = time.perf_counter()-drop_started
        return copy.deepcopy({**report, 'success': True, 'attached': True, 'trajectory': lift,
            'status': lift.status, 'lift_position': target, 'drop_plan_result': drop,
            'drop_plan_status': drop['status'], 'drop_plan_trackable': True,
            'contact_escape_check': proof, 'ik_solver': 'piper_ikfast',
            'wall_duration_s': time.perf_counter()-started})
    pending_repairs = []
    def try_delivery(lift,target,attempt):
        drop_started = time.perf_counter()
        drop = None
        local_options=(expanded,intermediate,higher)
        if prepared_release_option_factory is not None:
            local_options=(prepared_release_option_factory(lift.selected_goal),)
        for release_options in local_options:
            if not release_options:
                continue
            drop = plan_direct_loaded_release(planner, names, lift.selected_goal, release_options,
                target_name, float(np.max(speed_limits)), maximum_efficiency, collision_positions=samples,
                loaded_prefix=lift.positions, goal_clear=goal_clear, interpolation=interpolation,
                complete_execution_only=bool(defer_timing),
                complete_check=lambda proposed: prove(lift, proposed))
            if drop is not None:
                if release_options is higher:
                    drop['direct_release_diagnostics']['height_policy'] = 'checked_cached_endpoint_fallback'
                elif release_options is intermediate:
                    drop['direct_release_diagnostics']['height_policy'] = 'checked_intermediate_height'
                break
        proof = drop.get('complete_curve_check', {'passed': False}) if drop is not None else {
            'passed': False, 'reason': 'no_direct_release'}
        attempt['complete_curve_check'] = proof
        if drop is None or not proof['passed']:
            pending_repairs.append((lift, target, attempt, drop_started,local_options))
            return None
        return accepted(lift, target, drop, proof, drop_started)
    for target, continuous in zip(candidates, mask):
        if not continuous:
            continue
        planner.set_obstacle_states(contact_flags)
        lift = planner.plan_contact_escape_interpolated(names, contact_joints, target, quaternion,
            target_name=target_name, minimum_duration_s=0.,
            maximum_joint_speed_rad_s=float(np.max(speed_limits)), sample_spacing_m=.005)
        attempt = {'position_m': target.tolist(), 'status': lift.status, 'success': lift.success}
        report['extraction_attempts'].append(attempt)
        planner.set_obstacle_states(full_flags)
        if not lift.success or not planner.check_state(names, lift.selected_goal)[0]:
            continue
        result=try_delivery(lift,target,attempt)
        if result is not None:return result
    if separated_tool_axis is not None:
        selected={}
        def try_separated(lift):
            target=np.asarray(planner.tcp_pose(names,lift.selected_goal)[0])
            attempt=dict(position_m=target.tolist(),status=lift.status,success=True,
                mode='piper_separated_lift_route')
            report['extraction_attempts'].append(attempt)
            result=try_delivery(lift,target,attempt)
            if result is not None:selected['result']=result
            return result is not None
        separated_lift_route(planner,names,contact_joints,candidates,quaternion,target_name,supports,
            concatenate,0.,float(np.max(speed_limits)),continuation=try_separated,
            approach_axis=separated_tool_axis,batch_endpoint_screen=True)
        if selected:return selected['result']
    if lift_pose_options:
        # Articulated tools can require object-centred reorientation after
        # separation. Use the same batched IK/interpolated source compiler.
        for height in (.02,.04,.06):
            separation=np.asarray(position)+[0.,0.,height]
            first=planner.plan_contact_escape_interpolated(names,contact_joints,separation,quaternion,
                target_name=target_name,minimum_duration_s=0.,
                maximum_joint_speed_rad_s=float(np.max(speed_limits)),sample_spacing_m=.005)
            if first.success:break
        planner.set_obstacle_states(full_flags)
        if first.success and planner.check_state(names,first.selected_goal)[0]:
            groups=planner.analytic_batch_goal_candidates(names,first.selected_goal,
                [option['position'] for option in lift_pose_options],
                [option['quaternion'] for option in lift_pose_options])
            goals=[row['joint_positions'] for group in groups for row in group]
            valid=planner.check_states(names,goals) if goals else []
            goals=[goal for goal,clear in zip(goals,valid) if clear]
            paths=planner.plan_fixed_goal_options_interpolated(names,first.selected_goal,goals,
                maximum_joint_speed_rad_s=float(np.max(speed_limits)),collision_sample_count=96)
            for second in paths:
                if not second.success:continue
                lift=concatenate('ATTACHED_SEPARATE_THEN_OBJECT_LIFT',first,second)
                target=np.asarray(planner.tcp_pose(names,lift.selected_goal)[0])
                attempt=dict(position_m=target.tolist(),status=lift.status,success=True,
                    mode='object_centred_tool_lift')
                report['extraction_attempts'].append(attempt)
                result=try_delivery(lift,target,attempt)
                if result is not None:return result
    # A cheap, fully checked route from another lift must be tried before
    # paying for trajopt on the first blocked lift. Keep the same one-query cap.
    if pending_repairs and allow_repair:
        for lift,target,attempt,drop_started,local_options in pending_repairs:
            drop,repair=route_loaded_release(planner,lift,[o for group in local_options for o in group],
                prove,maximum_efficiency,goal_clear=goal_clear)
            report['joint_space_queries']+=repair['joint_space_queries']
            attempt['joint_space_repair']=repair
            proof=(drop or {}).get('complete_curve_check',{'passed':False})
            if drop is not None and proof['passed']:
                return accepted(lift,target,drop,proof,drop_started)
            if repair['joint_space_queries']:break
    return {**report, 'wall_duration_s': time.perf_counter()-started}


def workspace_lift_displacements(start, height_m=.12):
    """Try inward then outward routes for both outer and inner reach limits."""
    inward = -np.asarray(start, dtype=np.float64)[:2]
    length = np.linalg.norm(inward)
    if length < 1.e-8:
        return []
    inward /= length
    result = []
    for radius in (.08, .12, .16):
        for angle in (0., -45., 45., -90., 90.):
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            xy = np.array([[c, -s], [s, c]]) @ inward * radius
            result.append(np.r_[xy, height_m])
    for radius in (.08, .12, .16):
        for angle in (-135., 135., 180.):
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            xy = np.array([[c, -s], [s, c]]) @ inward * radius
            result.append(np.r_[xy, height_m])
    return result


def planned_lift_gains(planner, names, start_joints, lifted_joints):
    """Track payload-center rise as well as TCP rise when rounding a lift."""
    start, start_q = planner.tcp_pose(names, start_joints)
    lifted, lifted_q = planner.tcp_pose(names, lifted_joints)
    tcp_gain = float(lifted[2] - start[2])
    payload = getattr(planner, '_attached_payload_box', None)
    if payload is None:
        return tcp_gain, tcp_gain
    offset = np.asarray(payload.get('nominal_local_pose', payload['local_pose']))[:3, 3]
    payload_gain = float(tcp_gain + (quat_wxyz_to_matrix(lifted_q) @ offset)[2]
                         - (quat_wxyz_to_matrix(start_q) @ offset)[2])
    return tcp_gain, payload_gain


def loaded_route_hint_target(hint, measured_tcp, original_target, alternatives, minimum_lift_m=.1):
    """Use speculative geometry only as a hint; retain the original route."""
    if not hint or not hint.get('ok'):
        return np.asarray(original_target), list(alternatives), False
    delta = np.asarray(hint.get('lift_delta_m'), dtype=float)
    if delta.shape != (3,) or not np.isfinite(delta).all() or delta[2] < minimum_lift_m:
        return np.asarray(original_target), list(alternatives), False
    preferred = np.asarray(measured_tcp) + delta
    if np.allclose(preferred, original_target, atol=1e-6, rtol=0.):
        return np.asarray(original_target), list(alternatives), False
    return preferred, [np.asarray(original_target), *alternatives], True


def optimize_loaded_extraction(planner, lift, delivery, target_name, supports,
                              positions, concatenate, speed_limits, acceleration_limits,
                              maximum_efficiency, minimum_lift_m=.1, candidate_count=3,
                              blend_half_window=5, collision_positions=None,
                              defer_timing=False, initial_route_callback=None,
                              refinement_stop_requested=None, interpolation='natural',
                              timing_evaluator=None, delivery_goal_clear=None,allow_delivery_roll=True):
    """Compare complete checked routes with the grasp and release endpoint fixed."""
    import time
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    from isaaclab_pipeline.motion_profiles import (
        blend_joint_path_through_waypoint, joint_model_trajectory_timing,
    )

    started = time.perf_counter()
    if defer_timing and candidate_count != 0:
        raise ValueError('Timing may only be deferred when no alternative route is ranked')
    names = lift.joint_names
    start = np.asarray(lift.positions)[0]
    start_tcp, quaternion = planner.tcp_pose(names, start)
    goal = np.asarray(delivery.selected_goal)
    release, release_quaternion = planner.tcp_pose(names, goal)
    speed = np.asarray(speed_limits)
    acceleration = np.asarray(acceleration_limits)
    full_world = [(name, True) for name in dict.fromkeys(supports) if name != target_name]
    full_world.append((target_name, False))
    contact_world = [(name, False) for name in dict.fromkeys((target_name, *supports))]
    def within_limits(values):
        checker = getattr(planner, 'check_source_joint_limits', None)
        return (checker(names, values, interpolation) if callable(checker)
                else {'passed': True})

    def travel_score(travel):
        times = np.where(travel <= speed**2 / acceleration,
                         2 * np.sqrt(travel / acceleration),
                         travel / speed + speed / acceleration)
        # The maximum alone ties whenever the shoulder spans the same angle.
        # The secondary sum exposes reversal work on the other joints.
        return float(times.max() + .1 * times.sum())

    def compose(first, second):
        chain = concatenate('CHECKED_LOADED_ROUTE', first, second)
        boundary = len(first.positions) - 1
        blend = {'attempted': True, 'accepted': False, 'waypoint_index': boundary}
        attempts = []
        maximum_window = min(int(blend_half_window), boundary, len(chain.positions) - boundary - 1)
        windows = [(min(int(blend_half_window), boundary),
                    min(24, len(chain.positions)-boundary-1), 1.),
                   (maximum_window, maximum_window, .5), (5, 5, .5)]
        for window, right, tangent in dict.fromkeys(windows):
            if min(window, right) < 2:
                continue
            try:
                blended, (lo, hi) = blend_joint_path_through_waypoint(
                    chain.positions, boundary, half_window=window, right_window=right,
                    tangent_scale=tangent)
            except ValueError as exc:
                attempts.append({'half_window': window, 'reason': str(exc)})
                continue
            limit_proof = within_limits(blended)
            valid = bool(limit_proof['passed'])
            # The complete cubic proof checks robot/self/payload collisions and
            # monotonic separation from initial contact. A raw state gate here
            # incorrectly rejects the same allowed contact near the lift start.
            if valid and collision_positions is None:
                valid = bool(all(planner.check_states(names, blended[lo:hi+1])))
            tcp_gain, payload_gain = planned_lift_gains(planner, names, start, blended[boundary])
            lift_clear = bool(min(tcp_gain, payload_gain) >= minimum_lift_m)
            box_check = {'passed': False, 'reason': 'robot_or_lift_check_failed'}
            if valid and lift_clear:
                box_check = (planner.check_attached_transfer(
                    names, collision_positions(blended), target_name)
                    if collision_positions is not None else
                    planner.validate_attached_box_escape(names, blended[:hi+1]))
            attempt = dict(half_window=window, right_window=right, tangent_scale=tangent,
                           range=[lo, hi], collision_free=valid,
                           joint_limit_check=limit_proof,
                           minimum_lift_preserved=lift_clear, payload_obb=box_check,
                           tcp_lift_m=tcp_gain, payload_center_lift_m=payload_gain)
            attempts.append(attempt)
            if valid and lift_clear and box_check['passed']:
                chain = PlannedTrajectory(
                    True, chain.status + '_BLENDED', names, positions=blended,
                    velocities=np.gradient(blended, chain.interpolation_dt, axis=0),
                    selected_goal=chain.selected_goal, interpolation_dt=chain.interpolation_dt)
                blend.update(attempt)
                blend['accepted'] = True
                break
            blend.update(attempt)
        blend['attempts'] = attempts
        duration = None
        if timing_evaluator is not None:
            duration = float(timing_evaluator(chain.positions, names)['duration_s'])
            if not np.isfinite(duration) or duration <= 0.:
                raise ValueError('Ranking timing must be finite and positive')
        elif not defer_timing:
            timing_started = time.perf_counter()
            timing = joint_model_trajectory_timing(
                chain.positions, chain.velocities, chain.interpolation_dt, speed, acceleration)
            chain.prepared_transport_timing = {
                'positions': np.asarray(chain.positions).copy(), 'timing': timing,
                'speed_limits': speed.copy(), 'acceleration_limits': acceleration.copy(),
                'wall_s': time.perf_counter() - timing_started}
            duration = timing['duration_s']
        return chain, boundary, blend, duration

    chain, boundary, blend, original_duration = compose(lift, delivery)
    best = {'lift': lift, 'delivery': delivery, 'chain': chain, 'boundary': boundary,
            'blend': blend, 'duration_s': original_duration, 'changed': False,
            'lift_position': np.asarray(planner.tcp_pose(names, lift.selected_goal)[0]),
            'release_option': {'release_position': np.asarray(release).tolist(),
                               'drop_quaternion_wxyz': np.asarray(release_quaternion).tolist()}}
    checked_routes = [best]
    if initial_route_callback is not None:
        planner.set_obstacle_states(full_world)
        values = collision_positions(chain.positions) if collision_positions is not None else chain.positions
        initial_check = planner.check_attached_transfer(names, values, target_name)
        gains = planned_lift_gains(planner, names, start, chain.positions[boundary])
        if initial_check['passed'] and min(gains) >= minimum_lift_m and within_limits(chain.positions)['passed']:
            initial_route_callback({**best, 'alternatives': [], 'initial_curve_check': initial_check,
                'report': {'changed': False, 'initial_complete_route': True,
                    'original_duration_s': original_duration, 'selected_duration_s': original_duration,
                    'minimum_planned_lift_m': minimum_lift_m, 'blend': blend,
                    'cached_backup_count': 0, 'attempts': [], 'eligible_endpoints': 0,
                    'timing_deferred_to_execution_dynamics': bool(defer_timing or timing_evaluator),
                    'ranking_timing_backend': 'nominal_robot_dynamics' if timing_evaluator else 'local',
                    'wall_s': time.perf_counter()-started}})
    original_travel = np.abs(np.diff(chain.positions, axis=0)).sum(axis=0)
    original_score = travel_score(original_travel)
    roll_report = {'selected': False, 'attempts': []}
    if candidate_count > 0 and timing_evaluator is not None and allow_delivery_roll:
        from isaaclab_pipeline.delivery_roll import refine_composed_delivery_roll
        planner.set_obstacle_states(full_world)
        refined, roll_report = refine_composed_delivery_roll(
            planner, best, target_name, float(speed.max()), maximum_efficiency,
            minimum_lift_m, compose, collision_positions=collision_positions,
            interpolation=interpolation, goal_clear=delivery_goal_clear,
            stop_requested=refinement_stop_requested)
        if refined is not best:
            best = refined
            checked_routes.append(best)
    ranked, seen = [], [best['lift_position']]
    attempts = []
    try:
        for position in positions:
            if refinement_stop_requested is not None and refinement_stop_requested():
                break
            position = np.asarray(position, dtype=float)
            if position[2] - start_tcp[2] < minimum_lift_m:
                continue
            if any(np.allclose(position, old, atol=1e-5, rtol=0.) for old in seen):
                continue
            seen.append(position)
            records = planner.analytic_goal_candidates(names, start, position, quaternion)
            if not records:
                continue
            endpoint = np.asarray(records[0]['joint_positions'])
            score = travel_score(np.abs(endpoint - start) + np.abs(goal - endpoint))
            if score < original_score:
                ranked.append((score, position))
        for score, position in sorted(ranked, key=lambda item: item[0])[:candidate_count]:
            if refinement_stop_requested is not None and refinement_stop_requested():
                break
            planner.set_obstacle_states(contact_world)
            alternative = planner.plan_contact_escape_interpolated(
                names, start, position, quaternion, target_name=target_name,
                minimum_duration_s=0., maximum_joint_speed_rad_s=float(speed.max()),
                sample_spacing_m=.005)
            record = {'position_m': position.tolist(), 'travel_score': score,
                      'lift_status': alternative.status,
                      'contact_escape_check': getattr(planner, 'last_contact_escape_report', None)}
            attempts.append(record)
            planner.set_obstacle_states(full_world)
            if not alternative.success:
                continue
            valid, status = planner.check_state(names, alternative.selected_goal)
            record.update(exit_valid=valid, exit_status=status)
            if not valid:
                continue
            transfer = planner.plan_pose_interpolated(
                names, alternative.selected_goal, release, release_quaternion,
                selected_goal_positions=goal, minimum_duration_s=0.,
                maximum_joint_speed_rad_s=float(speed.max()), collision_sample_count=64)
            record['delivery_status'] = transfer.status
            if not transfer.success:
                continue
            efficiency = planner.trajectory_tcp_path_efficiency(transfer)
            record['tcp_path_efficiency'] = efficiency
            if not np.isfinite(efficiency) or efficiency > maximum_efficiency:
                continue
            if collision_positions is not None:
                raw_chain = concatenate('CUBIC_CANDIDATE_CHECK', alternative, transfer)
                record['joint_limit_check'] = within_limits(raw_chain.positions)
                if not record['joint_limit_check']['passed']:
                    continue
                curve_proof = planner.check_attached_transfer(
                    names, collision_positions(raw_chain.positions), target_name)
                record['complete_curve_check'] = curve_proof
                if not curve_proof['passed']:
                    continue
            new_chain, new_boundary, new_blend, duration = compose(alternative, transfer)
            record['reference_duration_s'] = duration
            route = {'lift': alternative, 'delivery': transfer, 'chain': new_chain,
                     'boundary': new_boundary, 'blend': new_blend, 'duration_s': duration,
                     'changed': True, 'lift_position': position,
                     'release_option': checked_routes[0]['release_option']}
            checked_routes.append(route)
            if duration < best['duration_s']:
                best = route
    finally:
        planner.set_obstacle_states(full_world)
    join_report = {'accepted': False, 'attempts': []}
    join_fallback = None
    stopped = bool(refinement_stop_requested is not None and refinement_stop_requested())
    if candidate_count > 0 and not stopped:
        refined, join_report = refine_loaded_join(
            planner, best, target_name, speed, acceleration, minimum_lift_m,
            collision_positions=collision_positions, refinement_stop_requested=refinement_stop_requested,
            interpolation=interpolation, timing_evaluator=timing_evaluator)
        if refined is not best:
            join_fallback, best = best, refined
            checked_routes.append(best)
    # These routes have already been paid for in the isolated planner. Retain
    # distinct backups for actual-start validation, not new IK.
    backups = []
    ordered_backups = ([join_fallback] if join_fallback is not None else []) + sorted(
        checked_routes, key=lambda item: item['duration_s'])
    for route in ordered_backups:
        if route is best or any(np.allclose(route['lift_position'], old['lift_position'],
                                            atol=1e-5, rtol=0.) for old in backups):
            continue
        backups.append(route)
        if len(backups) == 2:
            break
    best['alternatives'] = backups
    best['report'] = {
        'changed': best['changed'], 'original_duration_s': original_duration,
        'selected_duration_s': best['duration_s'], 'attempts': attempts,
        'eligible_endpoints': len(ranked), 'wall_s': time.perf_counter() - started,
        'fixed_grasp_and_release': True, 'minimum_planned_lift_m': minimum_lift_m,
        'blend': best['blend'],
        'cached_backup_count': len(backups),
        'timing_deferred_to_execution_dynamics': bool(defer_timing or timing_evaluator),
        'ranking_timing_backend': 'nominal_robot_dynamics' if timing_evaluator else 'local',
        'delivery_roll_refinement': roll_report,
        'refinement_stopped_after_actual_reuse': bool(
            refinement_stop_requested is not None and refinement_stop_requested()),
        'join_refinement': join_report,
    }
    return best


def refine_loaded_join(planner, route, target_name, speed_limits, acceleration_limits,
                       minimum_lift_m=.1, collision_positions=None, refinement_stop_requested=None,
                       interpolation='natural', timing_evaluator=None):
    """Round unequal sampled legs, preserving the lift and release exactly."""
    import time
    from .curobo_planner import PlannedTrajectory
    from .motion_profiles import blend_joint_path_through_waypoint, joint_model_trajectory_timing

    started = time.perf_counter()
    chain, boundary = route['chain'], route['boundary']
    original = np.asarray(chain.positions)
    maximum_left, maximum_right = min(24, boundary), len(original)-boundary-1
    report = {'accepted': False, 'attempts': [], 'original_duration_s': route['duration_s']}
    if min(maximum_left, maximum_right) < 2:
        return route, report
    tcp_gain, payload_gain = planned_lift_gains(
        planner, chain.joint_names, original[0], original[boundary])
    report['planned_vertical_lift_m'] = tcp_gain
    report['planned_payload_center_lift_m'] = payload_gain
    if min(tcp_gain, payload_gain) < minimum_lift_m:
        return route, report
    best = route
    seen = set()
    for left, right in ((maximum_left, 12), (maximum_left, 18), (min(boundary, 8), 12)):
        if refinement_stop_requested is not None and refinement_stop_requested():
            break
        right = min(right, maximum_right)
        if min(left,right) < 2 or (left,right) in seen:
            continue
        seen.add((left,right))
        try:
            values, window = blend_joint_path_through_waypoint(
                original, boundary, half_window=left, right_window=right)
        except ValueError:
            continue
        if np.array_equal(values, original):
            continue
        tcp_gain, payload_gain = planned_lift_gains(
            planner, chain.joint_names, values[0], values[boundary])
        if min(tcp_gain, payload_gain) < minimum_lift_m:
            report['attempts'].append({'left_window': left, 'right_window': right,
                'minimum_lift_preserved': False, 'tcp_lift_m': tcp_gain,
                'payload_center_lift_m': payload_gain})
            continue
        limit_checker = getattr(planner, 'check_source_joint_limits', None)
        if callable(limit_checker):
            limit_proof = limit_checker(chain.joint_names, values, interpolation)
            if not limit_proof['passed']:
                report['attempts'].append({'left_window': left, 'right_window': right,
                                          'joint_limit_check': limit_proof})
                continue
        check = planner.check_attached_transfer(
            chain.joint_names,
            collision_positions(values) if collision_positions is not None else values,
            target_name)
        attempt = {'left_window': left, 'right_window': right, 'range': list(window),
                   'collision_check': check}
        report['attempts'].append(attempt)
        if not check['passed']:
            continue
        velocities = np.gradient(values, chain.interpolation_dt, axis=0)
        timing = (timing_evaluator(values, chain.joint_names) if timing_evaluator is not None else
                  joint_model_trajectory_timing(values, velocities, chain.interpolation_dt,
                                               speed_limits, acceleration_limits))
        if not np.isfinite(timing['duration_s']) or timing['duration_s'] <= 0.:
            attempt['reason'] = 'invalid_ranking_duration'
            continue
        attempt['reference_duration_s'] = timing['duration_s']
        if timing['duration_s'] >= best['duration_s']-1e-6:
            continue
        refined = PlannedTrajectory(True, chain.status+'_ASYMMETRIC_JOIN', chain.joint_names,
            positions=values, velocities=velocities, selected_goal=chain.selected_goal,
            interpolation_dt=chain.interpolation_dt)
        if timing_evaluator is None:
            refined.prepared_transport_timing = {
                'positions': values.copy(), 'timing': timing,
                'speed_limits': np.asarray(speed_limits).copy(),
                'acceleration_limits': np.asarray(acceleration_limits).copy(),
                'wall_s': timing.get('acceleration_refinement_wall_s', 0.)}
        best = {**route, 'chain': refined, 'duration_s': timing['duration_s'], 'changed': True,
                'blend': {**route['blend'], 'accepted': True, 'half_window': left,
                          'right_window': right, 'range': list(window),
                          'asymmetric_join': True, 'complete_loaded_check': check}}
    report.update(accepted=best is not route, selected_duration_s=best['duration_s'],
                  wall_s=time.perf_counter()-started)
    return best, report


def repair_loaded_transfer(planner, names, positions, lift_boundary, collision, target_name):
    """Try a bounded local clearance repair, keeping every task endpoint."""
    import time

    detail = collision.get('payload_obb', collision)
    frame = detail.get('frame')
    depth = float(detail.get('penetration_m', 0.))
    report = {'attempted': False, 'accepted': False}
    if (detail.get('reason') not in {'contact_penetration_increased', 'payload_obb_penetration_increased'}
            or not isinstance(frame, int) or frame in (0, lift_boundary, len(positions)-1)
            or not 0 < frame < len(positions)-1 or not 0 < depth <= .012):
        return None, collision, report
    def rise(u):
        return u**3 * (10. - 15.*u + 6.*u**2)
    height = max(.005, depth + .003)
    report.update(attempted=True, attempts=[], ik_wall_s=0., input_positions_rad=np.asarray(positions).tolist())
    check = collision
    for _ in range(2):
        lo, hi = (0, lift_boundary) if frame < lift_boundary else (lift_boundary, len(positions)-1)
        tcp, quaternion = planner.tcp_pose(names, positions[frame])
        offset = np.array([0., 0., height])
        ik_started = time.perf_counter()
        records = planner.analytic_goal_candidates(names, positions[frame], np.asarray(tcp) + offset, quaternion)
        report['ik_wall_s'] += time.perf_counter() - ik_started
        report.update(frame=frame, range=[lo, hi], tcp_offset_m=offset.tolist())
        if not records:
            return None, check, {**report, 'reason': 'no_local_analytic_solution'}
        delta = np.asarray(records[0]['joint_positions']) - positions[frame]
        # Larger changes use the ordinary planner, not a branch-changing
        # deformation of a cached path. This is not an execution limit.
        if np.max(np.abs(delta)) > .2:
            return None, check, {**report, 'reason': 'nonlocal_ik_change'}
        weights = np.r_[rise(np.linspace(0., 1., frame-lo+1)),
                        1.-rise(np.linspace(0., 1., hi-frame+1))[1:]]
        candidate = np.asarray(positions).copy()
        candidate[lo:hi+1] += weights[:, None] * delta
        check = planner.check_attached_transfer(names, candidate, target_name)
        attempt = dict(frame=frame, range=[lo, hi], tcp_offset_m=offset.tolist(),
                       collision_check=check, joint_correction_rad=delta.tolist())
        report['attempts'].append(attempt)
        report.update(accepted=bool(check['passed']), collision_check=check,
                      joint_correction_rad=delta.tolist())
        if check['passed']:
            return candidate, check, report
        residual = check.get('payload_obb', check)
        new_frame = residual.get('frame')
        if (not isinstance(new_frame, int) or new_frame in (0, lift_boundary, len(positions)-1)
                or not 0 < new_frame < len(positions)-1):
            break
        height += max(0., float(residual.get('penetration_m', 0.))) + .003
        if height > .03:
            break
        frame = new_frame
    return None, check, report


def reuse_loaded_preparation(planner, cached, names, measured_joints, target_name,
                            speed_limits, acceleration_limits, minimum_lift_m=.1,
                            collision_positions=None, defer_timing=False, interpolation='natural'):
    """Try existing complete routes before deforming or replanning a rejected one."""
    import time

    started = time.perf_counter()
    preparation = (cached or {}).get('preparation', {})
    backups = (preparation.get('drop_plan_result') or {}).get('loaded_chain_alternatives', [])
    if not backups:
        return _reuse_loaded_candidate(planner, cached, names, measured_joints, target_name,
                                       speed_limits, acceleration_limits, minimum_lift_m,
                                       collision_positions=collision_positions, defer_timing=defer_timing,
                                       interpolation=interpolation)
    attempts = []
    variants = [cached]
    for backup in backups:
        alternative = {**preparation, 'trajectory': backup['lift'],
                       'lift_position': backup['lift_position'],
                       'drop_plan_result': {**preparation['drop_plan_result'],
                           'optimized_loaded_chain': backup['chain'],
                           'direct_release_trajectory': backup['delivery']}}
        if (preparation['drop_plan_result'].get('extraction_route_comparison', {})
                .get('delivery_roll_refinement', {}).get('selected')):
            from isaaclab_pipeline.delivery_roll import apply_composed_delivery_roll
            apply_composed_delivery_roll(alternative['drop_plan_result'], backup)
        variants.append({**cached, 'preparation': alternative})
    for index, variant in enumerate(variants):
        result, report = _reuse_loaded_candidate(
            planner, variant, names, measured_joints, target_name, speed_limits,
            acceleration_limits, minimum_lift_m, allow_local_repair=False,
            collision_positions=collision_positions, defer_timing=defer_timing, interpolation=interpolation)
        attempts.append({'candidate_index': index, **report})
        if result is not None:
            report.update(cached_candidate_index=index, cached_candidate_count=len(variants),
                          candidate_attempts=attempts, wall_s=time.perf_counter() - started)
            result.update(cached_loaded_route_validation=report,
                          wall_duration_s=time.perf_counter() - started)
            return result, report
    if (collision_positions is not None and attempts[0].get('reason') in
            ('actual_loaded_world_rejected', 'actual_loaded_joint_limits_rejected')):
        # The cubic path passed the lift-height gate. Enabling local repair
        # cannot change it: collision deformation exists only in legacy mode.
        # Return its rejection rather than checking the identical curve again.
        report = {key:value for key,value in attempts[0].items() if key != 'candidate_index'}
        report.update(cached_candidate_count=len(variants), candidate_attempts=attempts,
                      identical_candidate_recheck_skipped=True, wall_s=time.perf_counter()-started)
        return None, report
    result, report = _reuse_loaded_candidate(
        planner, cached, names, measured_joints, target_name, speed_limits,
        acceleration_limits, minimum_lift_m, collision_positions=collision_positions,
        defer_timing=defer_timing, interpolation=interpolation)
    report.update(cached_candidate_count=len(variants), candidate_attempts=attempts,
                  wall_s=time.perf_counter() - started)
    if result is not None:
        report['cached_candidate_index'] = 0
        result.update(cached_loaded_route_validation=report,
                      wall_duration_s=time.perf_counter() - started)
    return result, report


def _reuse_loaded_candidate(planner, cached, names, measured_joints, target_name,
                            speed_limits, acceleration_limits, minimum_lift_m=.1,
                            allow_local_repair=True, collision_positions=None, defer_timing=False,
                            interpolation='natural'):
    """Repair and revalidate a speculative chain against the actual attachment."""
    import copy
    import hashlib
    import time
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    from isaaclab_pipeline.motion_profiles import joint_model_trajectory_timing

    started = time.perf_counter()
    report = {'accepted': False}
    if not cached or cached.get('target') != target_name:
        return None, {**report, 'reason': 'missing_or_different_target'}
    result = cached['preparation']
    drop = result.get('drop_plan_result') or {}
    chain = drop.get('optimized_loaded_chain')
    if (not result.get('success') or chain is None
            or (chain.prepared_transport_timing is None and not defer_timing)):
        return None, {**report, 'reason': 'incomplete_cached_chain'}
    if tuple(names) != tuple(chain.joint_names):
        return None, {**report, 'reason': 'joint_order_mismatch'}
    boundary = len(result['trajectory'].positions) - 1
    positions = np.asarray(chain.positions, dtype=np.float64).copy()
    measured = np.asarray(measured_joints, dtype=np.float64)
    if boundary < 1 or boundary >= len(positions) - 1 or measured.shape != positions.shape[1:]:
        return None, {**report, 'reason': 'invalid_cached_boundary'}
    delta = measured - positions[0]
    u = np.linspace(0., 1., boundary + 1)
    taper = 1. - u**3 * (10. - 15. * u + 6. * u**2)
    positions[:boundary+1] += taper[:, None] * delta
    positions[0] = measured
    start_tcp, _ = planner.tcp_pose(names, measured)
    lift_tcp, lift_quaternion = planner.tcp_pose(names, positions[boundary])
    release_tcp, release_quaternion = planner.tcp_pose(names, positions[-1])
    payload = getattr(planner, '_attached_payload_box', None)
    if payload is not None and not payload_release_center_supported(
            dict(release_position=release_tcp, drop_quaternion_wxyz=release_quaternion),
            payload, list(getattr(planner, '_collision_cuboids', {}).values())):
        return None, {**report, 'reason': 'actual_loaded_release_outside_support'}
    gain, payload_gain = planned_lift_gains(planner, names, measured, positions[boundary])
    report.update(measured_start_error_rad=float(np.max(np.abs(delta))),
                  planned_vertical_lift_m=gain, planned_payload_center_lift_m=payload_gain,
                  repaired_prefix_end=boundary)
    timing_repair_end = boundary
    if (min(gain, payload_gain) < minimum_lift_m and allow_local_repair
            and callable(getattr(planner, 'analytic_goal_candidates', None))):
        # Correct the cached lift checkpoint, never its physical acceptance
        # threshold or release endpoint. The complete new fit is checked below.
        needed = minimum_lift_m - min(gain, payload_gain) + LIFT_CHECKPOINT_RESERVE_M
        reanchor = {'attempted': False, 'height_correction_m': float(needed)}
        report['lift_reanchor'] = reanchor
        if needed <= .03:
            raised = np.asarray(lift_tcp).copy() + [0., 0., needed]
            ik_started = time.perf_counter()
            records = planner.analytic_goal_candidates(names, positions[boundary], raised, lift_quaternion)
            local = [record for record in records if np.max(np.abs(
                np.asarray(record['joint_positions'])-positions[boundary])) <= .2]
            batch = getattr(planner, 'analytic_batch_goal_candidates', None)
            if not local and callable(batch):
                # Near the workspace envelope, a millimetric vertical change
                # can remove the local IK branch. The lift checkpoint has no
                # prescribed XY: try a small horizontal shift, never a wrist flip.
                inward = -np.asarray(raised[:2])
                length = np.linalg.norm(inward)
                if length > 1e-8:
                    inward = inward / length
                    directions = (inward, -inward, np.array([-inward[1], inward[0]]),
                                  np.array([inward[1], -inward[0]]))
                    targets = [raised + np.r_[direction * distance, 0.]
                               for distance in (.002, .005, .01) for direction in directions]
                    groups = batch(names, positions[boundary], targets, [lift_quaternion]*len(targets))
                    local = [record for group in groups for record in group if np.max(np.abs(
                        np.asarray(record['joint_positions'])-positions[boundary])) <= .2]
                    reanchor.update(horizontal_fallback_pose_count=len(targets),
                                    horizontal_fallback_local_solutions=len(local))
            if local:
                records = sorted(local, key=lambda record: float(np.max(np.abs(
                    np.asarray(record['joint_positions'])-positions[boundary]))))
            reanchor.update(attempted=True, ik_wall_s=time.perf_counter() - ik_started,
                            analytic_solution_count=len(records))
            if records:
                correction = np.asarray(records[0]['joint_positions']) - positions[boundary]
                reanchor['joint_correction_rad'] = correction.tolist()
                if np.max(np.abs(correction)) <= .2:
                    def smooth(x):
                        return x**3 * (10. - 15. * x + 6. * x**2)
                    weights = np.r_[smooth(np.linspace(0., 1., boundary + 1)),
                                    1. - smooth(np.linspace(0., 1., len(positions) - boundary))[1:]]
                    positions += weights[:, None] * correction
                    positions[0], positions[-1] = measured, chain.positions[-1]
                    lift_tcp, lift_quaternion = planner.tcp_pose(names, positions[boundary])
                    gain, payload_gain = planned_lift_gains(planner, names, measured, positions[boundary])
                    timing_repair_end = len(positions) - 2
                    report.update(planned_vertical_lift_m=gain,
                                  planned_payload_center_lift_m=payload_gain,
                                  repaired_prefix_end=timing_repair_end)
                    reanchor['checkpoint_corrected'] = True
                    reanchor['checkpoint_shift_m'] = (np.asarray(lift_tcp)-raised).tolist()
                else:
                    reanchor['reason'] = 'nonlocal_analytic_branch'
    if min(gain, payload_gain) < minimum_lift_m:
        return None, {**report, 'reason': 'insufficient_measured_start_lift'}
    def rejected_actual_source(reason):
        report['lift_prefix_proposal'] = {
            'joint_names': list(names), 'positions_rad': positions[:boundary+1].tolist(),
            'interpolation_dt': float(chain.interpolation_dt), 'target': target_name,
            'checked': False,
        }
        if getattr(planner, 'record_loaded_reuse_failure', False):
            report['replay'] = {
                'joint_names': list(names), 'source_positions_rad': positions.tolist(),
                'lift_boundary': int(boundary), 'interpolation': interpolation,
                'target': target_name,
                'payload_box': copy.deepcopy(planner._attached_payload_box),
                'cuboids': copy.deepcopy(list(planner._collision_cuboids.values())),
                'snapshot': planner.collision_diagnostic_snapshot(),
                'scope': 'rejected_actual_model_diagnostics_only_no_execution',
            }
        return None, {**report, 'reason': reason}
    limit_check = getattr(planner, 'check_source_joint_limits', None)
    if collision_positions is not None and callable(limit_check):
        report['joint_limit_check'] = limit_check(names, positions, interpolation)
        if not report['joint_limit_check']['passed']:
            return rejected_actual_source('actual_loaded_joint_limits_rejected')
    check_started = time.perf_counter()
    checked_positions = collision_positions(positions) if collision_positions is not None else positions
    check = planner.check_attached_transfer(names, checked_positions, target_name)
    report['collision_geometry'] = 'executed_cubic_spline' if collision_positions is not None else 'source_waypoints'
    report['collision_sample_count'] = len(checked_positions)
    if not check['passed'] and allow_local_repair and collision_positions is None:
        report['initial_collision_check'] = check
        candidate, repaired_check, repair = repair_loaded_transfer(
            planner, names, positions, boundary, check, target_name)
        report['local_repair'] = repair
        if candidate is not None:
            positions, check = candidate, repaired_check
            timing_repair_end = max(timing_repair_end, repair['range'][1]-1)
    report.update(collision_check=check, collision_wall_s=time.perf_counter() - check_started)
    if not check['passed']:
        return rejected_actual_source('actual_loaded_world_rejected')
    velocities = np.gradient(positions, chain.interpolation_dt, axis=0)
    timing = None
    report.update(timing_wall_s=None, timing_deferred_to_execution_dynamics=bool(defer_timing))
    if not defer_timing:
        prepared = {**chain.prepared_transport_timing, 'repair_prefix_end': timing_repair_end}
        timing_started = time.perf_counter()
        timing = joint_model_trajectory_timing(
            positions, velocities, chain.interpolation_dt, speed_limits, acceleration_limits,
            prepared_timing=prepared)
        report['timing_wall_s'] = time.perf_counter() - timing_started
    repaired = PlannedTrajectory(True, 'MEASURED_START_REVALIDATED_LOADED_CHAIN', tuple(names),
        positions=positions, velocities=velocities, selected_goal=positions[-1].copy(),
        interpolation_dt=chain.interpolation_dt)
    if timing is not None:
        repaired.prepared_transport_timing = {
            'positions': positions.copy(), 'timing': timing,
            'speed_limits': np.asarray(speed_limits).copy(),
            'acceleration_limits': np.asarray(acceleration_limits).copy(),
            'wall_s': report['timing_wall_s']}
    updated = copy.deepcopy(result)
    updated['trajectory'] = PlannedTrajectory(True, 'REVALIDATED_LOADED_LIFT_PREFIX', tuple(names),
        positions=positions[:boundary+1].copy(), velocities=velocities[:boundary+1].copy(),
        selected_goal=positions[boundary].copy(), interpolation_dt=chain.interpolation_dt)
    updated['drop_plan_result']['optimized_loaded_chain'] = repaired
    updated.update(lift_position=np.asarray(lift_tcp), status=repaired.status,
                   extraction_quaternion_wxyz=np.asarray(lift_quaternion).tolist(),
                   contact_escape_check=check, analytic_ik_duration_s=(
                       report.get('local_repair', {}).get('ik_wall_s', 0.)
                       + report.get('lift_reanchor', {}).get('ik_wall_s', 0.)),
                   planning_duration_s=time.perf_counter() - started,
                   drop_planning_duration_s=0., cached_loaded_route_reused=True,
                   wall_duration_s=time.perf_counter() - started)
    report.update(accepted=True,
                  timing_reused=timing.get('prepared_timing_reused', False) if timing is not None else None,
                  timing_prefix_repaired=timing.get('prepared_timing_prefix_repaired', False) if timing is not None else None,
                  reference_duration_s=timing['duration_s'] if timing is not None else None,
                  wall_s=time.perf_counter() - started)
    report.update(execution_geometry='reanchored_complete_loaded_chain',
                  release_tcp_m=np.asarray(release_tcp).tolist(),
                  positions_sha256=hashlib.sha256(np.asarray(positions, dtype='<f8').tobytes()).hexdigest())
    updated['cached_loaded_route_validation'] = report
    return updated, report


def revalidate_cached_lift_prefix(planner, report, names, measured_joints, target_name,
                                   minimum_lift_m, collision_positions, interpolation='natural'):
    """A failed delivery is not proof that its extraction prefix also failed."""
    import time
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory

    started = time.perf_counter()
    proposal = (report or {}).get('lift_prefix_proposal')
    check = {'passed': False, 'scope': 'lift_prefix_only_complete_delivery_still_required'}
    if (not proposal or proposal.get('target') != target_name
            or tuple(proposal.get('joint_names', ())) != tuple(names)):
        return None, {**check, 'reason': 'missing_or_mismatched_lift_proposal'}
    positions = np.asarray(proposal['positions_rad'], dtype=float)
    measured = np.asarray(measured_joints, dtype=float)
    if (positions.ndim != 2 or len(positions)<2 or positions.shape[1:]!=measured.shape
            or not np.isfinite(positions).all() or not np.array_equal(positions[0], measured)):
        return None, {**check, 'reason': 'lift_proposal_start_mismatch'}
    gain, payload_gain = planned_lift_gains(planner, names, measured, positions[-1])
    if min(gain, payload_gain)<minimum_lift_m:
        return None, {**check, 'reason': 'insufficient_measured_start_lift'}
    limit = planner.check_source_joint_limits(names, positions, interpolation)
    if not limit['passed']:
        return None, {**check, 'reason': 'lift_prefix_joint_limits', 'joint_limit_check': limit}
    proof = planner.check_attached_transfer(names, collision_positions(positions), target_name)
    if not proof['passed']:
        return None, {**check, 'reason': 'lift_prefix_collision', 'curve_check': proof}
    endpoint_ok, endpoint_status = planner.check_state(names, positions[-1])
    check.update(passed=bool(endpoint_ok), curve_check=proof, joint_limit_check=limit,
                 endpoint_status=str(endpoint_status), wall_s=time.perf_counter()-started,
                 planned_vertical_lift_m=gain, planned_payload_center_lift_m=payload_gain)
    if not endpoint_ok:
        return None, check
    dt = float(proposal['interpolation_dt'])
    return PlannedTrajectory(True, 'REVALIDATED_CACHED_LIFT_PREFIX', tuple(names),
        positions=positions.copy(), velocities=np.gradient(positions, dt, axis=0),
        selected_goal=positions[-1].copy(), interpolation_dt=dt), check


def separated_lift_route(planner, joint_names, joint_positions, targets, quaternion,
                         target_name, disabled_obstacles, concatenate,
                         minimum_duration_s, maximum_joint_speed_rad_s, continuation=None,
                         approach_axis=0,batch_endpoint_screen=False):
    start, _ = planner.tcp_pose(joint_names, joint_positions)
    normal = -quat_wxyz_to_matrix(quaternion)[:, approach_axis]
    directions = [np.array([0., 0., 1.])]
    if normal[2] > .5 and not np.allclose(normal, directions[0]):
        directions.append(normal)
    full_world = [(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)]
    contact_world = [(name, False) for name in dict.fromkeys((target_name, *disabled_obstacles))]
    attempts = []
    kwargs = dict(minimum_duration_s=minimum_duration_s,
                  maximum_joint_speed_rad_s=maximum_joint_speed_rad_s,
                  sample_spacing_m=.005)
    try:
        for distance in (.02, .04, .06):
            for direction in directions:
                intermediate = np.asarray(start) + direction * distance
                first = planner.plan_contact_escape_interpolated(
                    joint_names, joint_positions, intermediate, quaternion,
                    target_name=target_name, **kwargs)
                record = {'intermediate_m': intermediate.tolist(), 'separation_status': first.status,
                          'contact_escape_check': getattr(planner, 'last_contact_escape_report', None),
                          'continuations': []}
                attempts.append(record)
                if not first.success:
                    continue
                # Initial-contact exemptions must end before the bend.
                planner.set_obstacle_states(full_world)
                try:
                    valid, status = planner.check_state(first.joint_names, first.selected_goal)
                    record['exit_status'] = str(status)
                    if not valid:
                        continue
                    mask=([True]*len(targets) if not batch_endpoint_screen else
                        planner.analytic_constant_attitude_lines(first.joint_names,first.selected_goal,
                            targets,quaternion)[0])
                    for target,reachable in zip(targets,mask):
                        if not reachable:continue
                        second = planner.plan_cartesian_line_interpolated(
                            first.joint_names, first.selected_goal, target, quaternion, **kwargs)
                        record['continuations'].append({'target_m': np.asarray(target).tolist(), 'status': second.status})
                        if not second.success:
                            continue
                        valid, status = planner.check_state(second.joint_names, second.selected_goal)
                        if not valid:
                            continue
                        joined = concatenate('ATTACHED_SEPARATE_THEN_LIFT', first, second)
                        if joined.success:
                            if continuation is not None and not continuation(joined):
                                record['continuations'][-1]['complete_delivery'] = False
                                continue
                            record['continuations'][-1]['complete_delivery'] = True
                            return joined, np.asarray(target), attempts
                finally:
                    planner.set_obstacle_states(contact_world)
        return None, None, attempts
    finally:
        planner.set_obstacle_states(full_world)
