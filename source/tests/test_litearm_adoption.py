import copy
from concurrent.futures import Future
from types import SimpleNamespace

from litearm_migration.adoption import keep_pending_capture, pickup_compatible, validate_observation_handoff
from litearm_migration.runtime_overlay import SUBSTITUTIONS


def boxes():
    return [dict(name=name, center=[0., 0., 0.], dimensions=[.1, .1, .1],
                 quaternion_wxyz=[1., 0., 0., 0.]) for name in ('target', 'other')]


def result(previous):
    return dict(boxes=previous, choice=dict(planning_implementation='PiperSelectionRuntime',
                                          target=dict(name='target')))


def test_other_parcel_motion_requires_live_path_check_not_new_grasp_search():
    old = boxes()
    new = copy.deepcopy(old)
    new[1]['center'][0] += .03
    report = {}
    assert pickup_compatible(result(old), new, set(), report)
    assert report['target_snapshot_unchanged']
    assert report['actual_complete_curve_revalidation_required']


def test_selected_target_motion_or_missing_target_still_rejected():
    old = boxes()
    new = copy.deepcopy(old)
    new[0]['center'][0] += .006
    assert not pickup_compatible(result(old), new, set(), {})
    assert not pickup_compatible(result(old), new[1:], set(), {})
    assert not pickup_compatible(result(old), new, {'target'}, {})


def test_legacy_choices_keep_whole_scene_freshness():
    old = boxes()
    new = copy.deepcopy(old)
    new[1]['center'][0] += .03
    snapshot = result(old)
    snapshot['choice']['planning_implementation'] = 'legacy'
    assert not pickup_compatible(snapshot, new, set(), {})


def test_overlay_does_not_remove_actual_collision_validation():
    replacements = SUBSTITUTIONS['grasp_execution.py']
    assert any('pickup_compatible' in new for old, new in replacements)
    assert not any('checked_complete_approach(' in old for old, new in replacements)
    assert any('release_reference_changed_actual_curve_check_required' in new
               for old, new in replacements)


def test_litearm_keeps_existing_background_search_without_a_duplicate():
    assert any('race=False' in new for old, new in SUBSTITUTIONS['grasp_piper_planning.py'])


def test_pending_capture_survives_carried_parcel_motion_only(monkeypatch):
    monkeypatch.setenv('LITEARM_KEEP_STABLE_CAPTURE', '1')
    old = boxes()
    for index, box in enumerate(old):
        box['index'] = index
    current = copy.deepcopy(old)
    current[1]['center'][0] = .06
    task = SimpleNamespace(boxes=lambda: current, finished=set(), attached=1)
    pending = {'capture_collision_snapshot': old, 'future': Future()}
    assert keep_pending_capture(task, pending, None)
    current[0]['center'][0] = .06
    assert not keep_pending_capture(task, pending, None)
    current[0]['center'][0] = 0.
    pending['future'].set_result(None)
    assert not keep_pending_capture(task, pending, None)


def test_stale_target_is_reported_with_displacement():
    old = boxes()
    current = copy.deepcopy(old)
    current[0]['center'][0] = .06
    report = {}
    assert not pickup_compatible(result(old), current, set(), report)
    assert report['pickup_geometry_changes'] == [
        {'parcel': 'target', 'target': True, 'translation_m': .06}]


def test_bounded_target_drift_is_opt_in_and_requires_depth(monkeypatch):
    old = boxes()
    current = copy.deepcopy(old)
    current[0]['center'][0] = .006
    monkeypatch.setenv('LITEARM_DEPTH_CHECKED_PICKUP_DRIFT', '1')
    report = {}
    snapshot = dict(result(old), request={'id': 'old'})
    assert pickup_compatible(snapshot, current, set(), report)
    assert report['target_drift_requires_live_depth']
    assert report['actual_complete_curve_revalidation_required']
    calls = []

    def fixed_camera(*args):
        args[-1].update(observation_policy='source_fixed_camera_rigid_snapshot',
                        fixed_camera_verified=True, base_frame_unchanged=True)
        return False

    def live_depth(response, request):
        calls.append(request['id'])
        return False

    task = SimpleNamespace(observation_current=live_depth)
    assert not validate_observation_handoff(fixed_camera, task, snapshot, {}, report)
    assert calls == ['old']
    current[0]['center'][0] = .009
    assert not pickup_compatible(snapshot, current, set(), {})


def test_unrelated_motion_checks_only_selected_depth_after_calibration():
    old = boxes()
    new = copy.deepcopy(old)
    new[1]['center'][0] = .03
    snapshot = dict(result(old), request={'id': 'prior'})
    report = {}
    assert pickup_compatible(snapshot, new, set(), report)
    bound = {'target_mask_indices': [2]}
    calls = []
    task = SimpleNamespace(observation_current=lambda response, request:
                           calls.append((response, request)) is None)

    def camera(_, __, ___, status):
        status.update(observation_policy='source_fixed_camera_rigid_snapshot',
                      fixed_camera_verified=True, base_frame_unchanged=True)
        return False

    assert validate_observation_handoff(camera, task, snapshot, bound, report)
    assert calls == [(bound, snapshot['request'])]
    assert report['actual_complete_curve_revalidation_required']

    def moved_camera(_, __, ___, status):
        status['observation_policy'] = 'reject_camera_calibration_or_pose_changed'
        return False

    assert not validate_observation_handoff(moved_camera, task, snapshot, bound, report)
    assert len(calls) == 1
