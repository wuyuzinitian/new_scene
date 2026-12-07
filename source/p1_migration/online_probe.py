"""P1 measurement from a fresh camera request through an executable single delivery plan."""

import json
from functools import partial
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_worker_client import GraspWorker
from litearm_migration.assets import frames, transform
from . import candidate_probe, return_route, transport_probe
from .effort_client import DYNAMICS_PYTHON
from .reachability import ArmIK


def aperture_model(urdf):
    root = ET.parse(urdf).getroot()
    angles = np.linspace(0., .7, 36)
    parts = []
    for side in ('left', 'right'):
        name = f'rq_{side}_inner_finger_pad'
        collision = root.find(f'link[@name="{name}"]/collision')
        half = np.fromstring(collision.find('geometry/box').get('size'), sep=' ') * .5
        parts.append((name, transform(collision.find('origin')), half))
    offsets, pad_envelopes = [], []
    for angle in angles:
        poses = frames(root, {'rq_finger_joint': angle})
        gap = 0.
        envelopes = []
        for name, local, half in parts:
            pose = np.linalg.solve(poses['graspgen_base'], poses[name] @ local)
            extent = np.abs(pose[:3, :3]) @ half
            gap += abs(pose[0, 3]) - extent[0]
            envelopes.append((pose[1:3, 3] - extent[1:3], pose[1:3, 3] + extent[1:3]))
        offsets.append(gap)
        pad_envelopes.append(envelopes)
    return angles[::-1], np.asarray(offsets)[::-1], np.asarray(pad_envelopes)[::-1]


def estimated_pad_coverage(relative, dimensions, aperture, axes, envelopes):
    envelope = envelopes[np.argmin(np.abs(axes - aperture))]
    half = np.abs(relative[:3, :3]) @ dimensions * .5
    lower, upper = relative[1:3, 3] - half[1:3], relative[1:3, 3] + half[1:3]
    overlap = np.maximum(0., np.minimum(upper, envelope[:, 1]) - np.maximum(lower, envelope[:, 0]))
    area_fraction = (overlap / (envelope[:, 1] - envelope[:, 0])).prod(axis=1)
    # The projected OBB is a ranking hint, not a physical contact certificate.
    return float(area_fraction.min())


def opposed_face_evidence(tool, core, jaw_model):
    box, dimensions = core
    angles, gaps, envelopes = jaw_model
    rotation = box[:3, :3].T @ tool[:3, :3]
    center = box[:3, :3].T @ (tool[:3, 3] - box[:3, 3])
    closing = rotation[:, 0]
    axis = int(np.argmax(np.abs(closing[:2])))
    alignment = abs(float(closing[axis]))
    if alignment < 1e-6:
        return alignment, None
    # Use the narrow observed core, not the expanded transport envelope.
    aperture = np.interp(np.abs(closing) @ dimensions, gaps, angles)
    pad_centers = envelopes[np.argmin(np.abs(angles - aperture))].mean(axis=1)
    rays = center + pad_centers @ rotation[:, 1:].T
    half = .5 * dimensions
    side = np.arange(3) != axis
    # Both opposing faces must be supported across the two pad centerlines.
    distance = (np.array([-half[axis], half[axis]])[None, :] - rays[:, axis, None]) / closing[axis]
    contacts = rays[:, None, :] + distance[..., None] * closing
    offset = np.max(np.abs(contacts[..., side]) / half[side])
    return alignment, float(offset)


def deprioritize_off_face_grasps(rows, evidence):
    # The fitted box is not a contact measurement; keep every checked candidate.
    def clearly_off_face(row):
        _, offset = evidence[row['rank']]
        return offset is None or offset > 1.25

    return sorted(rows, key=clearly_off_face)


def opposed_top_proposals(box, dimensions, jaw_model, *, opening_allowance_m=.008):
    """Box-side pinch proposals in the belt frame, using only the visual envelope."""
    angles, gaps, envelopes = jaw_model
    rotation, center = box[:3, :3], box[:3, 3]
    poses = []
    for axis in np.argsort(dimensions[:2]):
        if dimensions[axis] + opening_allowance_m > gaps[-1]:
            continue
        angle = np.interp(dimensions[axis], gaps, angles)
        pad_depth = float(envelopes[np.argmin(np.abs(angles - angle)), :, :, 1].mean())
        along = rotation[:, 1 - axis]
        for height in (.10, .23):
            for shift in (0., -.17, .17):
                pinch = center + height * dimensions[2] * rotation[:, 2] + shift * dimensions[1 - axis] * along
                for sign in (1., -1.):
                    close = sign * rotation[:, axis]
                    for tilt in (0., -30., 30., -55., 55., -65., 65., -75., 75.):
                        down = Rotation.from_rotvec(np.deg2rad(tilt) * close).apply(-rotation[:, 2])
                        tcp = np.eye(4)
                        tcp[:3, :3] = np.column_stack((close, np.cross(down, close), down))
                        for setback in (0., .020, .040, .060):
                            tcp[:3, 3] = pinch - down * (pad_depth + setback)
                            relative = np.linalg.solve(tcp, box)
                            if estimated_pad_coverage(relative, dimensions, angle, angles, envelopes) >= .20:
                                poses.append(tcp.copy())
    return np.asarray(poses).reshape(-1, 4, 4)


def opposed_fallback_poses(oriented, core, jaw_model):
    if oriented is None:
        return (), False
    poses = opposed_top_proposals(*oriented, jaw_model)
    if len(poses) or core is None:
        return poses, False
    # This estimate is only for proposal generation; the route retains the larger box.
    poses = opposed_top_proposals(*core, jaw_model)
    if len(poses) == 0:
        poses = opposed_top_proposals(*core, jaw_model, opening_allowance_m=.004)
    return poses, True


def order_near_scores(rows, effort, support, band=.03, *, priority_pad_coverage=0.):
    ordered = []
    for retimed in (False, True):
        group = [row for row in rows if effort[row['rank']]['retimed'] == retimed]
        group.sort(key=lambda row: -row['score'])
        while group:
            score = group[0]['score']
            i = next((i for i, row in enumerate(group) if score - row['score'] > band), len(group))
            ordered.extend(sorted(group[:i], key=lambda row: -support[row['rank']]))
            group = group[i:]
    # A substantially unsupported pinch is a fallback, not a way to save retiming.
    return sorted(ordered, key=lambda row: support[row['rank']] < priority_pad_coverage)


def prefer_shallower_twins(rows, poses, support):
    if not rows:
        return rows
    ranks = np.asarray([row['rank'] for row in rows])
    ranked = poses[ranks - 1]
    positions, rotations = ranked[:, :3, 3], ranked[:, :3, :3]
    coverage = np.asarray([support[rank] for rank in ranks])
    emitted = set()
    result = []
    def emit(index):
        if index in emitted:
            return
        retreat = -rotations[index, :, 2] * .020
        same_orientation = np.max(np.abs(rotations - rotations[index]), axis=(1, 2)) < 1e-8
        same_line = np.linalg.norm(positions - positions[index] - retreat, axis=1) < 1e-6
        for twin in np.flatnonzero(same_orientation & same_line & (coverage >= .5)):
            if twin not in emitted:
                emit(twin)
                break
        result.append(rows[index])
        emitted.add(index)

    for index in range(len(rows)):
        emit(index)
    return result


def prefer_supported_top_grasps(rows, poses, support, feed_normal, *, core=None, jaw_model=None):
    def preferred(row):
        rank = row['rank']
        normal_alignment = -float(feed_normal @ poses[rank - 1, :3, 2])
        return support[rank] >= .80 and normal_alignment >= .5

    if core is None or jaw_model is None:
        return sorted(rows, key=lambda row: not preferred(row))

    box, dimensions = core
    angles, gaps, envelopes = jaw_model
    pad_centers = envelopes.mean(axis=2)
    basis = box[:3, :3]

    def contact_margin(row):
        rank = row['rank']
        pose = poses[rank - 1]
        rotation = basis.T @ pose[:3, :3]
        center = basis.T @ (pose[:3, 3] - box[:3, 3])
        closure = np.abs(rotation[:, 0])
        side_axes = np.arange(3) != np.argmax(closure)
        aperture = np.interp(closure @ dimensions, gaps, angles)
        # Pad position also changes with the actual closed aperture.
        samples = aperture + np.array([-.075, 0., .075])
        indices = np.argmin(np.abs(angles[:, None] - samples), axis=0)
        centers = pad_centers[indices] @ rotation[:, 1:].T + center
        offset = np.max(np.abs(centers[..., side_axes]) / (.5 * dimensions[side_axes]))
        return not preferred(row), offset, -support[rank], rank

    return sorted(rows, key=contact_margin)


def write_report(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def contact_needs_centering(relative, dimensions, opening):
    width = float(np.abs(relative[0, :3]) @ dimensions)
    offset = abs(float(relative[0, 3]))
    return width < opening and (opening - width) * .5 < offset <= .025


def publish_variant(out, variant_out, result):
    write_report(out / 'loaded_plan.json', result[3])
    write_report(out / 'candidate_probe.json', json.loads((variant_out / 'candidate_probe.json').read_text()))


def start_worker(out):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    worker = GraspWorker(out)
    return worker, time.perf_counter() - started


def world_box(name, pose, size, margin=0.):
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return dict(name=name, center=pose[:3, 3].tolist(), dimensions=(np.asarray(size) + 2 * margin).tolist(),
                quaternion_wxyz=quat.tolist(), representation='box')


def effort_one_shot(urdf, candidates_path, dt, loaded_plan=None):
    command = [DYNAMICS_PYTHON, '-m', 'p1_migration.approach_effort', str(urdf),
               str(candidates_path), '--dt', str(dt)]
    if loaded_plan is not None:
        command.extend(['--loaded-plan', str(loaded_plan)])
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True,
                                     timeout=20.).stdout)


def prepare(cache, out, dt, worker, startup, startup_wait, delivered=(), release_clearance=.030,
            centered_contact=False, extended_release=False, failed_pose=None, effort_screen=None,
            *, return_forecast=None, return_target_padding=0., refine_initial_contact=False,
            _prefix_attempt=None, check_cancelled=None,
            reuse_prediction_from=None, only_instance_rank=None):
    if check_cancelled is not None:
        check_cancelled()
    out = out.resolve()
    source = out if reuse_prediction_from is None else reuse_prediction_from
    perception_request = json.loads((source / 'perception_request.json').read_text())
    perception_request.update(id=f'p1_{out.name}', preserve_original_grasps=True, predict_all_instances=True,
                              reuse_frame_observation=extended_release and failed_pose is None)
    if perception_request['reuse_frame_observation']:
        perception_request['first_instance_batch_only'] = _prefix_attempt is None
    measurement = dict(worker_startup_wall_s=startup, worker_exposed_startup_wait_s=startup_wait,
                       transport_attempts=[])
    report_path = out / 'online_plan_timing.json'
    started = time.perf_counter()
    if reuse_prediction_from is not None:
        predictions = source / 'perception' / 'grasp_predictions.npz'
        response = dict(predictions=str(predictions),
                        metadata=json.loads((predictions.parent / 'grasp_metadata.json').read_text()))
        measurement['reused_predictions_from'] = str(source)
    else:
        try:
            response = worker.request(perception_request, retry=False)
        except RuntimeError as exc:
            write_report(report_path, dict(measurement, failure=str(exc)))
            return None
    if check_cancelled is not None:
        check_cancelled()
    measurement['perception_wall_s'] = time.perf_counter() - started
    measurement['perception_metadata'] = response['metadata']['timings']
    if _prefix_attempt is not None:
        measurement['first_instance_batch_wall_s'] = _prefix_attempt['perception_wall_s']
        measurement['perception_wall_s'] += _prefix_attempt['perception_wall_s']
        measurement['transport_attempts'].extend(_prefix_attempt['transport_attempts'])
        measurement['same_frame_observation_reused'] = response['metadata']['observation_cache']['hit']
    predictions = Path(response['predictions'])
    observation = predictions.parent / 'observed_instances.npz'
    report = json.loads((cache / 'asset_preflight.json').read_text())
    with np.load(observation, allow_pickle=False) as data:
        mask_indices = [int(mask) for mask in data['predicted_mask_indices']]
    observed = {mask: transport_probe.estimate_payload(report, observation, np.eye(4), mask_index=mask)
                for mask in response['metadata']['distinct_sam_indices']}
    feed_axis = np.asarray(report['robot_axes_world']) @ np.asarray(report['feed_axes_world'][0])
    feed_origin = np.asarray(report['robot_axes_world']) @ (
        np.asarray(report['feed_center_m']) - report['robot_base_m'])
    measurement['foremost_observed_feed_edge_m'] = max(
        (float(feed_axis @ (pose[:3, 3] - feed_origin) +
               np.abs(feed_axis @ pose[:3, :3]) @ (size * .5))
         for pose, size in observed.values()), default=None)
    measurement['instance_attempts'] = []
    if measurement.get('same_frame_observation_reused'):
        measurement['instance_attempts'].extend(_prefix_attempt['instance_attempts'])
    urdf = cache / 'er7_910_robotiq_sim.urdf'
    ik = ArmIK(urdf)
    jaw_model = aperture_model(urdf)
    retry_guard = {} if failed_pose is None else dict(failed_pose=failed_pose)
    if effort_screen is not None:
        retry_guard['effort_screen'] = effort_screen
    if return_forecast is not None:
        retry_guard['return_forecast'] = return_forecast
    if return_target_padding:
        retry_guard['return_target_padding'] = return_target_padding
    if check_cancelled is not None:
        retry_guard['check_cancelled'] = check_cancelled
    for instance_rank, mask in enumerate(mask_indices):
        if only_instance_rank is not None and instance_rank != only_instance_rank:
            continue
        if (measurement.get('same_frame_observation_reused')
                and instance_rank < len(_prefix_attempt['instance_attempts'])):
            continue
        target_box, target_dimensions = observed[mask]
        extra = [*delivered, *(world_box(f'p1_observed_instance_{other}', pose, size)
                              for other, (pose, size) in observed.items() if other != mask)]
        attempt = dict(instance_rank=instance_rank, mask_index=mask, transport_attempts=[])
        measurement['instance_attempts'].append(attempt)
        deferred = []
        scheduling = dict(deferred=deferred) if extended_release else {}
        result = plan_instance(cache, out, dt, predictions, observation, extra, target_box, target_dimensions,
                               instance_rank, mask, centered_contact, release_clearance, extended_release,
                               urdf, ik, jaw_model, attempt, **retry_guard, **scheduling)
        if (refine_initial_contact and not centered_contact and result is not None
                and result[1].get('source') == 'graspgen' and len(attempt.get('candidate_search_order', ())) == 1):
            relative = np.linalg.solve(ik.fk(result[1]['contact_joints_rad']), target_box)
            if contact_needs_centering(relative, target_dimensions, jaw_model[1][-1]):
                variant_out = out / 'centered_initial_contact'
                variant_out.mkdir(exist_ok=True)
                correction = dict(transport_attempts=[])
                alternative = plan_instance(
                    cache, variant_out, dt, predictions, observation, extra, target_box, target_dimensions,
                    instance_rank, mask, True, release_clearance, extended_release,
                    urdf, ik, jaw_model, correction, **retry_guard)
                attempt['centered_initial_contact'] = correction
                attempt['transport_attempts'].extend(correction['transport_attempts'])
                if alternative is not None:
                    result = alternative
                    publish_variant(out, variant_out, result)
        lone_backoff_retry = (failed_pose is not None and result is not None and
                              result[1].get('source') == 'graspgen_backoff' and
                              len(attempt.get('candidate_search_order', ())) == 1)
        if (extended_release and 'top_opposed_attempt' not in attempt and (
                lone_backoff_retry or (result is None and (attempt['transport_attempts']
                                       or attempt.get('insufficient_backoff_pad_coverage'))))):
            geometry_attempt = dict(transport_attempts=[])
            geometry_out = out / 'lone_backoff_geometry' if lone_backoff_retry else out
            geometry_out.mkdir(exist_ok=True)
            alternative = plan_instance(cache, geometry_out, dt, predictions, observation, extra,
                                        target_box, target_dimensions,
                                        instance_rank, mask, centered_contact, release_clearance, extended_release,
                                        urdf, ik, jaw_model, geometry_attempt, geometry_only=True, **retry_guard)
            key = 'lone_backoff_recovery_alternative' if lone_backoff_retry else 'after_raw_route_failure'
            attempt[key] = geometry_attempt
            if alternative is not None:
                result = alternative
                if lone_backoff_retry:
                    publish_variant(out, geometry_out, result)
            attempt['transport_attempts'].extend(geometry_attempt['transport_attempts'])
        if result is None and deferred:
            result = deferred[0]()
        measurement['transport_attempts'].extend(attempt['transport_attempts'])
        if result is not None:
            candidates_path, row, path, plan = result
            measurement.update(selected_rank=row['rank'], selected_instance_rank=instance_rank,
                               selected_contact_center_shift_m=row['contact_center_shift_m'])
            write_report(report_path, measurement)
            return candidates_path, row['rank'], path, target_box[:3, 3], extra, plan
    if (reuse_prediction_from is None and perception_request.get('first_instance_batch_only')
            and len(mask_indices) < len(observed)):
        return prepare(cache, out, dt, worker, startup, startup_wait, delivered, release_clearance,
                       centered_contact, extended_release, failed_pose, effort_screen,
                       return_forecast=return_forecast, return_target_padding=return_target_padding,
                       refine_initial_contact=refine_initial_contact,
                       _prefix_attempt=measurement, check_cancelled=check_cancelled)
    write_report(report_path, dict(measurement, failure='no_effort_and_geometry_feasible_candidate'))
    return None


def plan_instance(cache, out, dt, predictions, observation, extra, target_box, target_dimensions,
                  instance_rank, mask_index, centered_contact, release_clearance, extended_release,
                  urdf, ik, jaw_model, measurement, *, geometry_only=False, failed_pose=None, deferred=None,
                  effort_screen=effort_one_shot, return_forecast=None, return_target_padding=0.,
                  check_cancelled=None):
    if check_cancelled is not None:
        check_cancelled()
    cancel_option = {} if check_cancelled is None else dict(check_cancelled=check_cancelled)
    mode = '_geometry' if geometry_only else ''
    candidates_path = out / f'candidate_instance_{instance_rank:02d}{mode}.json'
    candidate_start = time.perf_counter()
    measurement['approach_attempts'] = []
    candidates = dict(passed=[])
    approaches = (.070, .050, .035) if extended_release else (.070,)
    oriented = core = None
    if extended_release:
        report = json.loads((cache / 'asset_preflight.json').read_text())
        oriented = transport_probe.estimate_payload(report, observation, np.eye(4),
                                                    mask_index=mask_index, orient=True)
        if oriented is not None:
            fitted, envelope = oriented
            # Remove the existing 6 mm per-face planning expansion for this test.
            core = fitted, envelope - .012
            if np.any(core[1] <= 0.):
                core = None
    sweep = candidate_probe.CandidateSweep(cache, extra, core)
    for approach in (() if geometry_only else approaches):
        candidates = candidate_probe.run(cache, predictions, extra,
                                         contact_center=target_box[:3, 3] if centered_contact else None,
                                         instance_rank=instance_rank, approach_m=approach,
                                         failed_pose=failed_pose, sweep=sweep, **cancel_option)
        measurement['approach_attempts'].append(dict(
            approach_m=approach, passed=len(candidates['passed']),
            cache_hits=candidates['static_cache_hits'], rejected_pairs=candidates['rejected_pairs']))
        if candidates['passed'] or not candidates['candidates_with_contact_ik']:
            break
    if core is not None and not candidates['passed'] and any(
            'observed_target_core' in pair for attempt in measurement['approach_attempts']
            for pair in attempt['rejected_pairs']):
        for setback in (.016, .032):
            candidates = candidate_probe.run(
                cache, predictions, extra, contact_center=target_box[:3, 3] if centered_contact else None,
                instance_rank=instance_rank, approach_m=.050,
                setback_m=setback, source='graspgen_backoff', failed_pose=failed_pose, sweep=sweep, **cancel_option)
            measurement['approach_attempts'].append(dict(
                approach_m=.050, setback_m=setback, passed=len(candidates['passed']),
                cache_hits=candidates['static_cache_hits'], rejected_pairs=candidates['rejected_pairs']))
            if candidates['passed']:
                break
    measurement['candidate_screen_wall_s'] = time.perf_counter() - candidate_start
    if extended_release and not candidates['passed']:
        started = time.perf_counter()
        poses, core_opening_fallback = opposed_fallback_poses(oriented, core, jaw_model)
        if len(poses):
            derived = out / f'top_opposed_instance_{instance_rank:02d}.npz'
            # These scores encode generation order, not learned confidence.
            np.savez(derived, poses_robot_m=poses, scores=np.linspace(1., 0., len(poses), endpoint=False),
                     candidate_instance_ranks=np.full(len(poses), instance_rank))
            derived_screen = candidate_probe.run(cache, derived, extra, instance_rank=instance_rank,
                                                 approach_m=.050, source='rgbd_opposed_top',
                                                 failed_pose=failed_pose, sweep=sweep, **cancel_option)
            measurement['top_opposed_attempt'] = dict(
                proposals=len(poses), passed=len(derived_screen['passed']),
                core_opening_fallback=core_opening_fallback,
                contact_ik=derived_screen['candidates_with_contact_ik'],
                both_endpoint_ik=derived_screen['candidates_with_both_endpoints'],
                static_states_checked=derived_screen['static_states_checked'],
                rejected_pairs=derived_screen['rejected_pairs'], wall_s=time.perf_counter() - started)
            if derived_screen['passed']:
                candidates = derived_screen
                target_box, target_dimensions = oriented
    write_report(candidates_path, candidates)
    if not candidates['passed']:
        measurement['failure'] = 'no_collision_free_contact_pair'
        return None
    if check_cancelled is not None:
        check_cancelled()
    effort_start = time.perf_counter()
    effort_rows = effort_screen(urdf, candidates_path, dt)
    measurement.update(effort_screen_wall_s=time.perf_counter() - effort_start, effort_results=effort_rows)
    effort = {row['rank']: row for row in effort_rows if row['passed']}
    angles, gaps, envelopes = jaw_model
    feasible = [row for row in candidates['passed'] if row['rank'] in effort]
    apertures, support, face_evidence = {}, {}, {}
    for row in feasible:
        tool = ik.fk(row['contact_joints_rad'])
        relative = np.linalg.solve(tool, target_box)
        visible_width = np.abs(relative[0, :3]) @ target_dimensions
        aperture = float(np.interp(visible_width, gaps, angles))
        apertures[row['rank']] = aperture
        support[row['rank']] = estimated_pad_coverage(relative, target_dimensions, aperture, angles, envelopes)
        if core is not None:
            face_evidence[row['rank']] = opposed_face_evidence(tool, core, jaw_model)
    measurement['insufficient_backoff_pad_coverage'] = [
        row['rank'] for row in feasible if row.get('source') == 'graspgen_backoff' and support[row['rank']] < .5]
    rejected_support = set(measurement['insufficient_backoff_pad_coverage'])
    feasible = [row for row in feasible if row['rank'] not in rejected_support]
    band = .08 if extended_release and not geometry_only else .03
    feasible = order_near_scores(feasible, effort, support, band=band,
                                 priority_pad_coverage=.5 if extended_release and not geometry_only else 0.)
    if face_evidence and not geometry_only:
        feasible = deprioritize_off_face_grasps(feasible, face_evidence)
    if measurement.get('top_opposed_attempt', {}).get('core_opening_fallback', False):
        feasible = prefer_shallower_twins(feasible, poses, support)
        feed_normal = np.asarray(report['robot_axes_world']) @ np.asarray(report['feed_axes_world'][2])
        feasible = prefer_supported_top_grasps(
            feasible, poses, support, feed_normal, core=core, jaw_model=jaw_model)
    checker = sweep.scene if feasible else None
    if feasible and geometry_only and failed_pose is not None and core is not None:
        risks = {row['rank']: checker.payload_knuckle_conflict(
            row['contact_joints_rad'], min(.7, apertures[row['rank']] + .04), *core) for row in feasible}
        measurement['retry_knuckle_risk'] = {rank: link for rank, link in risks.items() if link}
        feasible.sort(key=lambda row: risks[row['rank']] is not None)
    measurement['candidate_search_order'] = [
        dict(rank=row['rank'], original_score=row['score'], estimated_pad_coverage=support[row['rank']],
             opposed_face_evidence=face_evidence.get(row['rank'])) for row in feasible]
    return_screen = None
    if (feasible and return_forecast is not None and
            (failed_pose is not None or
             measurement.get('top_opposed_attempt', {}).get('core_opening_fallback', False))):
        from .analytic_ik import AnalyticER7

        start, guard_margin = return_forecast
        clearance, baseline = return_route.return_checkers(cache, extra, checker, guard_margin)
        solver = AnalyticER7(urdf)
        up = np.asarray(report['robot_axes_world'])[:, 2]

        probe = return_route.return_forecast_probe(start, dt, solver, ik.fk, up, clearance, baseline, core,
                                                   target_padding=return_target_padding if core is not None else 0.)

        def return_screen(row):
            return probe(np.asarray(row['pregrasp_joints_rad']))

    search = partial(search_transport, cache, out, dt, observation, extra, target_box, target_dimensions,
                     instance_rank, mask_index, release_clearance, extended_release, urdf, measurement,
                     candidates_path, candidates, feasible, apertures, effort, core, checker, mode,
                     effort_screen=effort_screen, return_screen=return_screen, pad_coverage=support,
                     prioritize_candidates=failed_pose is not None, **cancel_option)
    can_defer = (deferred is not None and len(feasible) == 1 and core is not None
                 and not geometry_only and 'top_opposed_attempt' not in measurement)
    return search(defer=(deferred, search) if can_defer else None)


def release_height_order(clearance, extended, obstacles):
    if clearance != .065:
        return (clearance,)
    if not extended:
        return (.065, .070, .075)
    delivered = sum(box['name'].startswith('p1_delivered_') for box in obstacles)
    if delivered >= 7:
        return (.085, .065, .075)
    if delivered == 6:
        return (.075, .065, .085)
    return (.065, .075, .085)


def search_transport(cache, out, dt, observation, extra, target_box, target_dimensions,
                     instance_rank, mask_index, release_clearance, extended_release, urdf, measurement,
                     candidates_path, candidates, feasible, apertures, effort, core, checker, mode, *,
                     defer=None, resume_clearance=None, effort_screen=effort_one_shot, return_screen=None,
                     pad_coverage=None, check_cancelled=None, prioritize_candidates=False):
    cancel_option = {} if check_cancelled is None else dict(check_cancelled=check_cancelled)
    search_deadline = time.perf_counter() + 2.5 if extended_release else None
    heights = release_height_order(release_clearance, extended_release, extra)
    prioritized = heights[0] if heights[0] != release_clearance and resume_clearance is None else None
    if resume_clearance is not None:
        heights = heights[heights.index(resume_clearance):]
    breadth_first = prioritize_candidates and len(feasible) > 1 and len(heights) > 1
    first_heights = heights[:1] if breadth_first else heights
    queue = [(row, first_heights, breadth_first) for row in feasible]
    return_checks = {}
    for row, candidate_heights, queue_alternates in queue:
        if check_cancelled is not None:
            check_cancelled()
        if search_deadline is not None and time.perf_counter() >= search_deadline:
            measurement['transport_budget_exhausted'] = True
            break
        def check_return():
            rank = row['rank']
            if rank not in return_checks:
                started = time.perf_counter()
                conflict = return_screen(row)
                return_checks[rank] = conflict is None
                measurement.setdefault('return_forecast_checks', []).append(dict(
                    rank=rank, passed=return_checks[rank], wall_s=time.perf_counter() - started,
                    conflict=conflict))
            return return_checks[rank]

        forecast = {} if return_screen is None else dict(return_gate=check_return)
        aperture = apertures[row['rank']]
        core_opening_fallback = (row.get('source') == 'rgbd_opposed_top'
                                 and measurement.get('top_opposed_attempt', {}).get('core_opening_fallback', False))
        fixed_rejection = False
        for clearance in candidate_heights:
            started = time.perf_counter()
            deadline = None if search_deadline is None else min(started + .90, search_deadline)
            short_extension = defer is not None and fixed_rejection
            if short_extension:
                deadline = min(started + .32, deadline)
            plan = transport_probe.prepare(cache, row, observation, aperture, extra, clearance,
                                           extended_release=extended_release, mask_index=mask_index,
                                           target_estimate=(target_box, target_dimensions), checker=checker,
                                           deadline=deadline, target_core=core, **forecast, **cancel_option)
            measurement['transport_attempts'].append(dict(
                rank=row['rank'], wall_s=plan['planning_wall_s'], passed=plan['passed'],
                release_clearance_m=clearance, rejected_pairs=plan['rejected_pairs'],
                lift_endpoint_count=plan.get('lift_endpoint_count'),
                search_budget_exhausted=plan.get('search_budget_exhausted', False)))
            write_report(out / f'transport_search_{instance_rank:02d}{mode}.json',
                         measurement['transport_attempts'])
            if plan['passed']:
                break
            if clearance == prioritized:
                if queue_alternates:
                    queue.append((row, heights[1:], False))
                continue
            clearance_rejected = any(reason.startswith('loaded clearance: ') for reason in plan['rejected_pairs'])
            if plan.get('search_budget_exhausted'):
                if short_extension:
                    deferred, search = defer
                    deferred.append(partial(search, resume_clearance=clearance))
                    measurement['deferred_raw_release_clearance_m'] = clearance
                    return None
                if not clearance_rejected:
                    break
            fixed_rejection = plan.get('fixed_tool_release_rejected', False)
            if not clearance_rejected and not any(
                    reason == 'open_hand vs released parcel' or reason.startswith('release tracking: ')
                    for reason in plan['rejected_pairs']):
                break
            if queue_alternates:
                queue.append((row, heights[1:], False))
        if plan['passed']:
            path = out / 'loaded_plan.json'
            plan['approach_duration_s'] = effort[row['rank']]['motion_s']
            plan['candidate_source'] = row.get('source', 'graspgen')
            if pad_coverage is not None:
                plan['estimated_pad_coverage'] = pad_coverage[row['rank']]
            if plan['candidate_source'] == 'rgbd_opposed_top':
                plan['core_opening_fallback'] = core_opening_fallback
            plan['approach_setback_m'] = row.get('approach_setback_m', 0.)
            if core is not None:
                plan['approach_target_core'] = [part.tolist() for part in core]
            write_report(path, plan)
            if check_cancelled is not None:
                check_cancelled()
            lift_effort_start = time.perf_counter()
            lift, = effort_screen(urdf, candidates_path, dt, path)
            measurement['transport_attempts'][-1]['lift_effort_wall_s'] = time.perf_counter() - lift_effort_start
            measurement['transport_attempts'][-1]['lift_effort'] = lift
            segments = lift.get('transport_segments', ())
            if not lift['passed'] or not all(segment['passed'] for segment in segments):
                continue
            plan['lift_duration_s'] = lift['motion_s']
            for i, segment in enumerate(segments, 1):
                plan[f'transport_{i}_duration_s'] = segment['motion_s']
            if (blend := lift.get('transport_blend')) is not None:
                plan['transport_blended_allowed'] = blend['passed']
                plan['transport_blended_duration_s'] = blend['motion_s']
            if extended_release and clearance > .075:
                plan['release_height_limit_m'] = .105
            write_report(path, plan)
            write_report(out / 'candidate_probe.json', candidates)
            return candidates_path, row, path, plan
    measurement['failure'] = 'no_effort_and_geometry_feasible_candidate'
    return None
