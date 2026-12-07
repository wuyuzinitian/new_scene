"""Prepare a checked P1 transport route using an RGB-D-derived payload OBB."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from .analytic_ik import AnalyticER7
from .reachability import ArmIK
from .route_probe import FIXED_PARCEL_LOAD_GAP_M, SourceClearance

WAYPOINT_WRIST_DRIFT_RAD = np.array([0., 0., 0., -.08, 0., .08])
# Observed at a torque-limited release; shoulder and wrist errors act together.
LOADED_RELEASE_SAG_RAD = np.array([0., .027, 0., .047, .018, -.050])
# Coupled errors observed on loaded releases near the shoulder limit.
SHOULDER_RELEASE_DRIFTS_RAD = (
    np.array([.003, .005, .047, -.078, .021, -.018]),
    np.array([0., .021, 0., -.011, -.055, -.062]),
)


def loaded_route_cost(start, waypoints):
    travel = np.abs(np.diff(np.vstack((start, waypoints)), axis=0)).sum(0)
    return float(travel @ np.array([.45, .45, .45, 2., 1., 1.]))


def ranked_branches(solver, poses, seed):
    solutions, valid = solver.solve(poses, seed=seed)
    return [sorted(choices[allowed], key=lambda q: np.linalg.norm(q - seed))
            for choices, allowed in zip(solutions, valid)]


def occupied_footprints(obstacles, origin, axes):
    footprints = []
    for box in obstacles:
        if not box['name'].startswith('p1_delivered_'):
            continue
        center = axes.T @ (np.asarray(box['center']) - origin)
        rotation = Rotation.from_quat(np.asarray(box['quaternion_wxyz'])[[1, 2, 3, 0]]).as_matrix()
        half = np.abs(axes.T @ rotation) @ (np.asarray(box['dimensions']) * .5)
        footprints.append((center, half))
    return footprints


def overlaps_footprint(center, half, occupied):
    return any(np.all(np.abs(center - other) < half + extent) for other, extent in occupied)


def free_release_slots(half, belt_size, occupied):
    """Find interior poses in the free intervals of the belt footprint."""
    limits = np.asarray(belt_size)[:2] * .5 - half - .020
    along_limit, across_limit = limits
    if min(along_limit, across_limit) <= .001:
        return []
    along_limit = min(along_limit - .001, .60)
    across_limit = min(across_limit - .001, .21)
    slots = []
    for across in np.linspace(-across_limit, across_limit, 11):
        blocked = sorted((center[0] - extent[0] - half[0],
                          center[0] + extent[0] + half[0])
                         for center, extent in occupied
                         if abs(across - center[1]) < extent[1] + half[1])
        cursor = -along_limit
        for low, high in [*blocked, (along_limit, along_limit)]:
            end = min(low, along_limit)
            width = end - cursor
            if width > .002:
                for fraction in ((.5, .25, .75) if width > .08 else (.5,)):
                    along = cursor + fraction * width
                    center = np.array([along, across])
                    clearance = min((np.max(np.abs(center - other) - half - extent)
                                     for other, extent in occupied), default=np.inf)
                    edge = np.min(limits - np.abs(center))
                    slots.append((min(clearance, edge), float(across), float(along)))
            cursor = max(cursor, high)
            if cursor >= along_limit:
                break
    slots.sort(key=lambda slot: (-slot[0], abs(slot[2])))
    return [(across, along) for _, across, along in slots]


def release_tracking_conflict(planner, joints, aperture, limits, *, payload=None, offset=None):
    # Wrist errors observed at a checked loaded handoff. Test both signs.
    if offset is None:
        offset = np.array([0., 0., 0., .045, .030, -.018])
        offsets = (offset, -offset) if payload is None else (offset, -offset, LOADED_RELEASE_SAG_RAD)
        if payload is not None and np.min(np.abs(joints[1] - limits[:, 1])) <= .05:
            offsets += tuple(drift for profile in SHOULDER_RELEASE_DRIFTS_RAD for drift in (profile, -profile))
    else:
        offsets = (offset, -offset)
    for drift in offsets:
        q = np.clip(joints + drift, *limits)
        if payload is None:
            conflicts = planner.screen(q, aperture=aperture, self_only=True)['self_unresolved']
        else:
            check = planner.screen(q, aperture=aperture, payload=payload, first_conflict=True)
            conflicts = check['self_unresolved'] + check['world_unresolved']
        if conflicts:
            return conflicts[0]['pair']
    return None


def discard_isolated_depth(points, gap_m=.030, minimum_points=32):
    """Discard tiny detached groups, keeping every independently supported group."""
    for axis in range(points.shape[1]):
        order = np.argsort(points[:, axis])
        gaps = np.diff(points[order, axis])
        groups = np.split(order, np.flatnonzero(gaps > gap_m) + 1)
        supported = [group for group in groups if len(group) >= minimum_points]
        if supported and len(supported) < len(groups):
            points = points[np.sort(np.concatenate(supported))]
    return points


def observed_points(observation, mask_index=None):
    with np.load(observation, allow_pickle=False) as frame:
        index = int(frame['target_mask_index']) if mask_index is None else mask_index
        mask = frame['masks'][index]
        px = frame['pixels']
        return frame['points_robot_m'][mask[px[:, 1], px[:, 0]]]


def estimate_payload(report, observation, contact, *, mask_index=None, orient=False):
    basis = np.asarray(report['robot_axes_world']) @ np.asarray(report['feed_axes_world']).T
    center = np.asarray(report['robot_axes_world']) @ (
        np.asarray(report['feed_center_m']) - report['robot_base_m'])
    points = observed_points(observation, mask_index)
    if len(points) < 32:
        raise ValueError('No observed payload points for the selected grasp')
    local = discard_isolated_depth((points - center) @ basis)
    if orient:
        try:
            xy = local[ConvexHull(local[:, :2]).vertices, :2]
        except QhullError:
            return None
        edge = np.roll(xy, 1, axis=0) - xy
        angles = np.arctan2(edge[:, 1], edge[:, 0])
        rotations = Rotation.from_euler('z', angles).as_matrix()
        projected = np.einsum('ni,kij->knj', xy, rotations[:, :2, :2])
        fit = rotations[np.argmin(np.ptp(projected, axis=1).prod(axis=1))]
        local = local @ fit
        basis = basis @ fit
    low, high = local.min(0) - .006, local.max(0) + .006
    # Hidden bottom supported by the known stopped feed surface.
    low[2] = min(low[2], report['feed_dimensions_m'][2] / 2 - .003)
    payload = np.eye(4)
    payload[:3, :3] = basis
    payload[:3, 3] = center + basis @ ((low + high) * .5)
    return np.linalg.solve(contact, payload), high - low


def prepare(directory, candidate, observation, aperture, extra_obstacles=(), release_clearance=.030,
            *, extended_release=False, mask_index=None, target_estimate=None, checker=None, deadline=None,
            measured_lift_start=None, target_core=None, return_gate=None, check_cancelled=None):
    if check_cancelled is not None:
        check_cancelled()
    start = time.perf_counter()
    report = json.loads((directory / 'asset_preflight.json').read_text())
    planner = SourceClearance(directory, extra_obstacles) if checker is None else checker
    solver = AnalyticER7(directory / 'er7_910_robotiq_sim.urdf')
    fk = ArmIK(directory / 'er7_910_robotiq_sim.urdf').fk
    q_contact = np.asarray(candidate['contact_joints_rad'])
    tcp_contact = fk(q_contact)
    if target_estimate is None:
        payload = estimate_payload(report, observation, tcp_contact, mask_index=mask_index)
    else:
        pose, size = target_estimate
        payload = np.linalg.solve(tcp_contact, pose), size
    tool_from_load, dimensions = payload
    if target_core is not None:
        conflict = planner.payload_knuckle_conflict(q_contact, aperture, *target_core)
        if conflict is not None:
            return dict(passed=False, rank=candidate['rank'], aperture_rad=aperture,
                        estimated_payload_dimensions_m=dimensions.tolist(), sampled_states=0,
                        rejected_pairs={f'{conflict} vs target core at closure': 1},
                        planning_wall_s=time.perf_counter() - start)
    if release_clearance > .030:
        # A drop translates along its own upright axis; slot and yaw cancel in tool coordinates.
        tool_from_settled = tool_from_load.copy()
        tool_from_settled[:3, 3] -= tool_from_load[:3, 2] * release_clearance
        if not planner.clears_fixed_release_tool(tool_from_settled, dimensions + .030):
            return dict(passed=False, rank=candidate['rank'], aperture_rad=aperture,
                        estimated_payload_dimensions_m=dimensions.tolist(), sampled_states=0,
                        rejected_pairs={'open_hand vs released parcel': 1},
                        fixed_tool_release_rejected=True, planning_wall_s=time.perf_counter() - start)
    base_axes = np.asarray(report['robot_axes_world'])
    place = report['placement_belt']
    origin = base_axes @ (np.asarray(place['center_m']) - report['robot_base_m'])
    directions = base_axes @ np.asarray(place['axes_world']).T
    search_checks = 0
    rejected = {}
    state_cache = {}
    better_route_deadline = None
    winner = None

    def exhausted():
        if check_cancelled is not None:
            check_cancelled()
        now = time.perf_counter()
        return ((deadline is not None and now >= deadline)
                or (better_route_deadline is not None and now >= better_route_deadline))

    def passes(a, b, step=.035):
        nonlocal search_checks
        count = max(2, 1 + int(np.ceil(np.max(np.abs(b - a)) / step)))
        samples = np.linspace(a, b, count)
        # Check endpoints and high-span interior samples first. A successful
        # segment still checks every original sample at the original spacing.
        priority = dict.fromkeys((0, count - 1, count // 2, count // 4, 3 * count // 4, *range(count)))
        for i in priority:
            if exhausted():
                return False
            q = samples[i]
            key = q.tobytes()
            if key not in state_cache:
                search_checks += 1
                result = planner.screen(q, aperture=aperture, payload=payload, first_conflict=True,
                                        placement_gap_m=FIXED_PARCEL_LOAD_GAP_M if extended_release else 0.)
                issues = result['self_unresolved'] + result['world_unresolved']
                state_cache[key] = ' vs '.join(issues[0]['pair']) if issues else None
                if issues and issues[0]['witness_m'] >= 1e-6:
                    state_cache[key] = 'loaded clearance: ' + state_cache[key]
            if (pair := state_cache[key]) is not None:
                rejected[pair] = rejected.get(pair, 0) + 1
                return False
        return True

    def branches(pose, seed):
        return ranked_branches(solver, pose[None], seed)[0]

    # One geometric search, no perception or scene state is changed between options.
    pick_lifts = []
    endpoint_cache = {}
    tracking_cache = {}
    waypoint_tracking_cache = {}
    for dz in (() if measured_lift_start is not None else (.11, .16, .21, .075)):
        lifted = tcp_contact.copy()
        lifted[:3, 3] += base_axes[:, 2] * dz
        # Lift without a wrist flip when orientation freedom permits it.
        def shoulder_lift(angles):
            q = q_contact.copy()
            q[1:3] = angles
            return q

        choices = [(q, True) for q in branches(lifted, q_contact)]
        if candidate.get('source') != 'rgbd_opposed_top':
            shift = least_squares(lambda angles: fk(shoulder_lift(angles))[:3, 3] - lifted[:3, 3],
                                  q_contact[1:3], bounds=solver.limits[:, 1:3])
            if np.linalg.norm(shift.fun) <= .004:
                choices.append((shoulder_lift(shift.x), False))
        accepted = set()
        for q, locked in choices:
            if locked in accepted:
                continue
            if np.max(np.abs(q - q_contact)) <= .65 and passes(q, q):
                pick_lifts.append((dz, q, locked))
                accepted.add(locked)
    if measured_lift_start is not None:
        measured_q, measured_rise = measured_lift_start
        if passes(measured_q, measured_q):
            pick_lifts.append((measured_rise, np.asarray(measured_q), False))
    pick_lifts.sort(key=lambda entry: not entry[2])
    reason = None
    if not pick_lifts:
        reason = 'no_checked_lift_endpoint'
    elif exhausted():
        reason = 'lift_search_budget_exhausted'
    elif return_gate is not None and not return_gate():
        reason = 'return_route_rejected'
    if reason is not None:
        return dict(passed=False, rank=candidate['rank'], aperture_rad=aperture,
                    estimated_payload_dimensions_m=dimensions.tolist(), sampled_states=search_checks,
                    lift_endpoint_count=len(pick_lifts), search_budget_exhausted=exhausted(),
                    rejected_pairs=rejected | {reason: 1}, planning_wall_s=time.perf_counter() - start)
    lateral = (.16, .05, -.06, -.17) if extended_release else (.16, .05, -.06)
    longitudinal = (0., .30, -.30, .18, -.18, .45, -.45) if extended_release else (0., .18, .33)
    slots = [(across, along) for across in lateral for along in longitudinal]
    yaw_angles = (0., 90., -90., 180.)
    slot_groups = [[(a, b, yaw) for a, b in slots for yaw in yaw_angles]]
    occupied = occupied_footprints(extra_obstacles, origin, directions[:, :2])
    if extended_release and occupied:
        def spacing(slot):
            across, along = slot
            return min(np.linalg.norm(np.array([along, across]) - other) for other, _ in occupied)

        comfortable = [slot for slot in slots if spacing(slot) >= .25]
        nominal = [(a, b, yaw) for a, b in comfortable for yaw in yaw_angles]
        clustered = [(a, b, yaw) for a, b in slots if (a, b) not in comfortable for yaw in yaw_angles]
        slot_groups = [nominal, clustered]
        # Search gaps between the nominal slots only after those slots fail.
        # Start at the edge of the nominal cluster, where free space is likelier.
        across_offsets = (.21, .185, .16, .135, .11, .085, .06, .035, .01)
        along_offsets = (.60, .575, .55, .525, .50, .475, .40, .35, .25, .125, 0.)
        gap_slots = dict.fromkeys((a * across, b * along) for across in across_offsets for a in (1, -1)
                                  for along in along_offsets for b in (1, -1))
        gap_grid = [(a, b, yaw) for a, b in gap_slots if (a, b) not in slots for yaw in yaw_angles]
        if len(occupied) >= 4:
            free_by_orientation = [
                free_release_slots(dimensions[:2] * .5, place['dimensions_m'], occupied),
                free_release_slots(dimensions[[1, 0]] * .5, place['dimensions_m'], occupied),
            ]
            # Interleave yaw families and retain the existing dense grid as fallback.
            free = [(a, b, yaw) for i in range(max(map(len, free_by_orientation)))
                    for yaw in yaw_angles for choices in (free_by_orientation[int(abs(yaw) == 90.)],)
                    for a, b in choices[i:i + 1]]
            slot_groups = [nominal, free, clustered]
        slot_groups.append(gap_grid)
    load_from_tool = np.linalg.inv(tool_from_load)
    belt_half = np.asarray(place['dimensions_m'][:2]) * .5 - .02
    release_height = .5 * (dimensions[2] + place['dimensions_m'][2]) + release_clearance
    orientations = {yaw: directions @ Rotation.from_euler('z', yaw, degrees=True).as_matrix()
                    for yaw in yaw_angles}
    footprints = {yaw: (np.abs(directions.T @ rot) @ (dimensions * .5))[:2]
                  for yaw, rot in orientations.items()}

    def batch_drop_poses(group):
        records = {}
        occupied_slots = set()
        poses = []
        for across, along, yaw in group:
            key = (across, along, yaw)
            center = np.array([along, across])
            if np.any(np.abs(center) + footprints[yaw] >= belt_half):
                continue
            if overlaps_footprint(center, footprints[yaw], occupied):
                occupied_slots.add(key)
                continue
            pose = np.eye(4)
            pose[:3, :3] = orientations[yaw]
            pose[:3, 3] = origin + directions @ np.array([along, across, release_height])
            records[key] = (len(poses), pose)
            poses.append(pose)
        if not poses:
            return records, occupied_slots, (), ()
        drops = np.asarray(poses) @ load_from_tool
        batches = [ranked_branches(solver, drops, start_q) for _, start_q, _ in pick_lifts]
        return records, occupied_slots, drops, batches

    for group in slot_groups:
        if exhausted():
            break
        records, occupied_slots, drops, batches = batch_drop_poses(group)
        by_center = {}
        for across, along, yaw in group:
            by_center.setdefault((across, along), []).append(yaw)
        for (across, along), yaws in by_center.items():
            if exhausted():
                break
            for yaw in yaws:
                key = (across, along, yaw)
                if key in occupied_slots:
                    label = 'release footprint vs delivered parcel'
                    rejected[label] = rejected.get(label, 0) + 1
                if key not in records:
                    continue
                index, load_pose = records[key]
                drop = drops[index]
                for (lift_m, start_q, locked), endpoints in zip(pick_lifts, batches):
                    if exhausted():
                        break
                    for q in endpoints[index]:
                        if exhausted():
                            break
                        if release_clearance > .030:
                            key = q.tobytes()
                            if key not in endpoint_cache:
                                settled = load_pose.copy()
                                settled[:3, 3] -= directions[:, 2] * release_clearance
                                endpoint_cache[key] = False
                                if planner.clears_open_release(q, settled, dimensions + .030):
                                    opened = planner.screen(q, aperture=0., first_conflict=True)
                                    endpoint_cache[key] = not (
                                        opened['self_unresolved'] or opened['world_unresolved'])
                            if not endpoint_cache[key]:
                                rejected['open_hand vs released parcel'] = rejected.get(
                                    'open_hand vs released parcel', 0) + 1
                                continue
                            if extended_release:
                                if key not in tracking_cache:
                                    tracking_cache[key] = release_tracking_conflict(
                                        planner, q, aperture, solver.limits, payload=payload)
                                if (pair := tracking_cache[key]) is not None:
                                    label = 'release tracking: ' + ' vs '.join(pair)
                                    rejected[label] = rejected.get(label, 0) + 1
                                    continue
                        routes = []
                        if passes(start_q, q):
                            routes.append([q])
                        else:
                            for height in (.13, .23):
                                elevated = drop.copy()
                                elevated[:3, 3] += base_axes[:, 2] * height
                                for pre_drop in branches(elevated, q):
                                    if np.max(np.abs(pre_drop - q)) >= .7:
                                        continue
                                    if extended_release:
                                        key = pre_drop.tobytes()
                                        if key not in waypoint_tracking_cache:
                                            waypoint_tracking_cache[key] = release_tracking_conflict(
                                                planner, pre_drop, aperture, solver.limits, payload=payload,
                                                offset=WAYPOINT_WRIST_DRIFT_RAD)
                                        if (pair := waypoint_tracking_cache[key]) is not None:
                                            label = 'waypoint tracking: ' + ' vs '.join(pair)
                                            rejected[label] = rejected.get(label, 0) + 1
                                            continue
                                    if passes(pre_drop, q) and passes(start_q, pre_drop):
                                        routes.append([pre_drop, q])
                                        break
                                if routes:
                                    break
                        if routes:
                            route = routes[0]
                            cost = loaded_route_cost(start_q, route)
                            short_lift = measured_lift_start is None and lift_m < .10
                            record = dict(passed=True, rank=candidate['rank'], aperture_rad=aperture,
                                        estimated_payload_dimensions_m=dimensions.tolist(),
                                        tool_from_payload=tool_from_load.tolist(),
                                        planned_lift_m=lift_m, lift_joints_rad=start_q.tolist(),
                                        lift_endpoint_orientation_locked=locked,
                                        waypoints_rad=[j.tolist() for j in route],
                                        planned_release_load_base_m=load_pose[:3, 3].tolist(),
                                        planned_release_load_pose=load_pose.tolist(),
                                        release_clearance_m=release_clearance,
                                        loaded_joint_travel_cost=cost, short_lift_fallback=short_lift)
                            if winner is None or (short_lift, cost) < (
                                    winner['short_lift_fallback'], winner['loaded_joint_travel_cost']):
                                winner = record
                            wrist_turn = np.max(np.abs(np.diff(
                                np.vstack((start_q, route)), axis=0)[:, 3]), initial=0.)
                            if not extended_release or (wrist_turn <= 1.2 and not short_lift):
                                return dict(winner, sampled_states=search_checks, rejected_pairs=rejected,
                                            planning_wall_s=time.perf_counter() - start)
                            if better_route_deadline is None:
                                better_route_deadline = time.perf_counter() + .18
    if winner is not None:
        return dict(winner, sampled_states=search_checks, rejected_pairs=rejected,
                    planning_wall_s=time.perf_counter() - start)
    return dict(passed=False, rank=candidate['rank'], aperture_rad=aperture,
                estimated_payload_dimensions_m=dimensions.tolist(), sampled_states=search_checks,
                search_budget_exhausted=exhausted(),
                rejected_pairs=rejected, planning_wall_s=time.perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight', type=Path)
    parser.add_argument('candidate_report', type=Path)
    parser.add_argument('observation', type=Path)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--aperture-rad', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    candidate = next(row for row in json.loads(args.candidate_report.read_text())['passed']
                     if row['rank'] == args.rank)
    result = prepare(args.preflight, candidate, args.observation, args.aperture_rad)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
