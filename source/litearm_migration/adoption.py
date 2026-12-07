"""Keep target freshness separate from mandatory live-world path validation."""
import os

import numpy as np

from isaaclab_pipeline.lookahead import stationary_pickup_snapshot


def keep_pending_capture(task, pending, ready):
    """Do not replace useful in-flight work for an unchanged pickup scene."""
    if os.environ.get('LITEARM_KEEP_STABLE_CAPTURE', '0') != '1':
        return False
    captured = pending.get('capture_collision_snapshot')
    if captured is None:
        return False
    future = ready if ready is not None else pending.get('future')
    if future is None or future.done():
        return False
    current = task.boxes()
    ignored = {box['name'] for box in current
               if box['index'] in task.finished or box['index'] == task.attached}
    return stationary_pickup_snapshot(captured, current, ignored)


def pickup_compatible(result, current, released, report):
    previous = result['boxes']
    choice = result.get('choice') or {}
    target = (choice.get('target') or {}).get('name')
    if target is not None and target in released:
        return False
    if stationary_pickup_snapshot(previous, current, released):
        return True
    old_map = {b['name']: b for b in previous if b['name'] not in released}
    new_map = {b['name']: b for b in current if b['name'] not in released}
    report['pickup_geometry_changes'] = [
        dict(parcel=name, target=name == target,
             translation_m=float(np.linalg.norm(np.asarray(old_map[name]['center']) -
                                                new_map[name]['center'])))
        if name in old_map and name in new_map else
        dict(parcel=name, target=name == target, missing_from_snapshot=name not in old_map,
             missing_from_live_world=name not in new_map)
        for name in sorted(old_map.keys() | new_map.keys())
        if name not in old_map or name not in new_map
        or not stationary_pickup_snapshot([old_map[name]], [new_map[name]], set())
    ]
    if choice.get('planning_implementation') != 'PiperSelectionRuntime':
        return False
    old = [box for box in previous if box['name'] == target]
    new = [box for box in current if box['name'] == target]
    if target is None or target in released or len(old) != 1 or len(new) != 1:
        return False
    if not stationary_pickup_snapshot(old, new, set()):
        if (os.environ.get('LITEARM_DEPTH_CHECKED_PICKUP_DRIFT') != '1'
                or not stationary_pickup_snapshot(old, new, set(), tolerance_m=.008)):
            return False
        report.update(target_snapshot_unchanged=False, target_drift_requires_live_depth=True,
                      target_corner_motion_limit_m=.008, actual_complete_curve_revalidation_required=True)
        return True
    report.update(unrelated_pickup_geometry_changed=True,
                  target_snapshot_unchanged=True,
                  actual_complete_curve_revalidation_required=True)
    return True


def validate_observation_handoff(validate, task, result, response, report):
    passed = validate(task, result, response, report)
    target_drift = report.get('target_drift_requires_live_depth')
    unrelated_motion = (report.get('unrelated_pickup_geometry_changed')
                        and report.get('target_snapshot_unchanged'))
    if ((target_drift or unrelated_motion)
            and report.get('observation_policy') == 'source_fixed_camera_rigid_snapshot'
            and report.get('fixed_camera_verified') and report.get('base_frame_unchanged')):
        report['observation_policy'] = ('live_depth_required_for_bounded_target_drift' if target_drift
                                        else 'live_target_depth_after_unrelated_motion')
        return task.observation_current(response, result['request'])
    return passed
