"""Conservative gates for overlap between delivery and next-pick planning."""
import numpy as np
from threading import Event
from isaaclab_pipeline.scene2_conveyor import SCENE2_CAMERA_ROI_MIN_XY_B_M, SCENE2_CAMERA_ROI_MAX_XY_B_M


def publish_refreshed_frame(frame_dir, cycle_dir, planning_only=False):
    """Publish an adopted, isolated frame without changing its immutable inputs."""
    import errno
    import os
    from pathlib import Path
    import shutil
    import uuid

    source, target = Path(frame_dir).resolve(), Path(cycle_dir).resolve()
    if source == target:
        return []
    if not source.is_relative_to(target):
        raise ValueError('Refreshed input frame must belong to this cycle')
    names = ['lookahead_planning.json', 'lookahead_collision_failure.json']
    if not planning_only:
        names += ['rgb.png', 'depth.npy', 'camera_params.json', 'camera_to_robot.json',
                  'semantic_ground_truth.npy', 'semantic_labels.json',
                  'foreground_mask.png', 'workspace_mask.png', 'sam_overlay.png',
                  'suction_predictions_camera.npz', 'suction_predictions_robot.npz',
                  'suction_normal_quality.npz', 'perceived_obbs.json', 'support_plane.json',
                  'metadata.json']
    published = []
    for name in names:
        src, dst = source / name, target / name
        if not src.is_file():
            continue
        archive = target / 'lookahead_primary_frame' / name
        if dst.is_file() and not archive.exists():
            archive.parent.mkdir(exist_ok=True)
            os.link(dst, archive)
        temporary = dst.with_name('.' + name + '.' + uuid.uuid4().hex)
        try:
            try:
                os.link(src, temporary)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copy2(src, temporary)
            os.replace(temporary, dst)
        finally:
            temporary.unlink(missing_ok=True)
        published.append(name)
    return published


def forecast_released_collision_box(box, horizon_s, belt_top_z_m, belt_velocity,
                                    maximum_travel_m, gravity_m_s2=9.81):
    """Nominal future collision geometry only; actual-start proof is mandatory."""
    import copy
    from isaaclab_pipeline.geometry import quat_wxyz_to_matrix

    horizon = float(horizon_s)
    velocity = np.asarray(belt_velocity, dtype=float)
    if (not np.isfinite([horizon, belt_top_z_m, maximum_travel_m, gravity_m_s2]).all()
            or horizon < 0. or maximum_travel_m < 0. or gravity_m_s2 <= 0.
            or velocity.shape != (3,) or not np.isfinite(velocity).all()
            or abs(velocity[2]) > 1e-9):
        raise ValueError('Invalid released-parcel forecast')
    result = copy.deepcopy(box)
    position = np.asarray(box['center'], dtype=float).copy()
    extent_z = float((np.abs(quat_wxyz_to_matrix(box['quaternion_wxyz']))
                      @ (np.asarray(box['dimensions'], dtype=float) * .5))[2])
    floor_z = float(belt_top_z_m) + extent_z
    fall_height = max(0., position[2] - floor_z)
    fall_time = float(np.sqrt(2. * fall_height / gravity_m_s2))
    position[2] = max(min(position[2], floor_z),
                      position[2] - .5 * gravity_m_s2 * min(horizon, fall_time)**2)
    speed = float(np.linalg.norm(velocity))
    travel = min(float(maximum_travel_m), speed * max(0., horizon - fall_time))
    if speed > 0.:
        position += velocity * (travel / speed)
    result['center'] = position.tolist()
    return result, {'horizon_s': horizon, 'free_fall_time_s': fall_time,
                    'belt_travel_m': travel, 'actual_world_recheck_required': True,
                    'scope': 'speculative_geometry_only_not_execution_authority'}


class ProgressiveLoadedHint:
    """Use the final route if ready, otherwise an already-checked initial one."""

    def __init__(self, final_future, initial_future, consumed=None):
        self.final_future = final_future
        self.initial_future = initial_future
        self.consumed = consumed if consumed is not None else Event()

    def mark_consumed(self):
        self.consumed.set()

    def done(self):
        return self.final_future.done() or self.initial_future.done()

    def result(self):
        failure = None
        final = None
        if self.final_future.done():
            try:
                final = self.final_future.result()
                if final.get('ok') and final.get('prepared_route'):
                    return final
            except Exception as exc:
                failure = exc
        if self.initial_future.done():
            initial = self.initial_future.result()
            if initial.get('ok') and initial.get('prepared_route'):
                return initial
        if final is not None:
            return final
        if failure is not None:
            raise failure
        raise RuntimeError('No completed loaded route; waiting is not permitted')

    def add_done_callback(self, callback):
        self.final_future.add_done_callback(callback)


def completed_loaded_route(future, target_name):
    """Read only terminal hints; never wait or accept another parcel's route."""
    if future is None or not future.done():
        return None, {'ready': False}
    try:
        hint = future.result()
    except Exception as exc:
        return None, {'ready': True, 'reason': 'worker_error', 'error': str(exc)}
    if not hint.get('ok') or hint.get('target') != target_name:
        return None, {'ready': True, 'reason': 'unsuccessful_or_different_target'}
    route = hint.get('prepared_route')
    if not route or route.get('target') != target_name:
        return None, {'ready': True, 'reason': 'missing_or_different_prepared_route'}
    return route, {'ready': True, 'hint_stage': hint.get('hint_stage'),
                   'actual_collision_validation_required': True}


def loaded_hint_completion_summary(result):
    """Keep late speculative evidence without serializing full trajectory arrays."""
    route = result.get('prepared_route') or {}
    preparation = route.get('preparation') or {}
    attempts = preparation.get('extraction_attempts') or []
    return {
        **{key: result.get(key) for key in (
            'ok', 'target', 'error', 'wall_s', 'lift_status', 'drop_status', 'lift_delta_m', 'hint_stage')},
        'prepared_route_available': bool(route),
        'lift_endpoint_screen': preparation.get('lift_endpoint_screen'),
        'extraction_attempt_count': len(attempts),
        'extraction_search_wall_s': preparation.get('planning_duration_s'),
        'preparation_wall_s': preparation.get('wall_duration_s'),
        'refinement_stopped_after_actual_reuse': ((preparation.get('drop_plan_result') or {}).get(
            'extraction_route_comparison') or {}).get('refinement_stopped_after_actual_reuse'),
        'repairs': [attempt['fixed_endpoint_delivery_repair'] for attempt in attempts
                    if 'fixed_endpoint_delivery_repair' in attempt],
    }


def speculative_lift_capture_ready(context, tcp_position, gripper_state, minimum_rise_m=.03):
    """Start disposable perception from measured FK, not physical lift acceptance."""
    if (not context or float(gripper_state) != 1. or context.get('corners_ee') is None
            or context.get('capture_start_tcp_m') is None):
        return False
    start = np.asarray(context['capture_start_tcp_m'], dtype=float)
    current = np.asarray(tcp_position, dtype=float)
    return bool(start.shape == current.shape == (3,) and np.isfinite(start).all()
                and np.isfinite(current).all() and current[2]-start[2] >= minimum_rise_m)


def redundant_stationary_continuation(arrival, continuation, tolerance_rad=1e-6):
    """Only omit a no-motion planning leg, never a real contact correction."""
    start = np.asarray(arrival, dtype=float)
    rows = np.asarray(continuation, dtype=float)
    return bool(rows.ndim == 2 and start.shape == (rows.shape[1],)
                and len(rows) and np.isfinite(rows).all() and np.isfinite(start).all()
                and np.max(np.abs(rows - start)) <= tolerance_rad)


def payload_outside_camera(corners, margin_m=.02):
    points = np.asarray(corners, dtype=float)
    if points.shape != (8, 3) or not np.isfinite(points).all():
        return False
    low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    return bool(np.any(high + margin_m < SCENE2_CAMERA_ROI_MIN_XY_B_M)
                or np.any(low - margin_m > SCENE2_CAMERA_ROI_MAX_XY_B_M))


def stationary_pickup_snapshot(old_boxes, new_boxes, released, tolerance_m=.005):
    old = {b['name']: b for b in old_boxes if b['name'] not in released}
    new = {b['name']: b for b in new_boxes if b['name'] not in released}
    if old.keys() != new.keys():
        return False
    for name, before in old.items():
        after = new[name]
        distance = np.linalg.norm(np.asarray(before['center']) - after['center'])
        q1, q2 = np.asarray(before['quaternion_wxyz']), np.asarray(after['quaternion_wxyz'])
        dot = np.clip(abs(q1 @ q2) / (np.linalg.norm(q1) * np.linalg.norm(q2)), 0, 1)
        corner_motion = np.linalg.norm(before['dimensions']) * np.sqrt(1 - dot * dot)
        if not np.isfinite(distance + corner_motion) or distance + corner_motion > tolerance_m:
            return False
    return True


def preplanning_frame_status(prefetched, current_boxes, released):
    """Consume inference first, but reject a stale frame before expensive planning."""
    future = prefetched.get('response_future')
    if future is not None and not future.done():
        return 'waiting'
    if future is not None and not future.result().get('ok'):
        # Keep normal error handling in _prepare_next_pick. A changed scene
        # must not turn a worker/protocol failure into a silently dropped frame.
        return 'ready'
    captured_boxes = prefetched.get('capture_collision_snapshot')
    if captured_boxes is not None and not stationary_pickup_snapshot(
            captured_boxes, current_boxes, released):
        return 'refresh'
    return 'ready'


def bounded_candidates_per_target(
    ordered_candidates,
    required_target_by_candidate,
    per_target_limit=5,
):
    """Retain bounded candidates in the existing package-priority order."""
    limit = int(per_target_limit)
    if limit <= 0:
        raise ValueError("per-target candidate limit must be positive")
    counts = {}
    selected = []
    for candidate in ordered_candidates:
        target = required_target_by_candidate.get(candidate.source_index)
        if target is None or counts.get(target, 0) >= limit:
            continue
        counts[target] = counts.get(target, 0) + 1
        selected.append(candidate)
    return selected
