from xml.etree import ElementTree as ET

import numpy as np

from litearm_migration.assets import frames
from p1_migration.online_probe import (
    contact_needs_centering, deprioritize_off_face_grasps, opposed_face_evidence, order_near_scores,
    prefer_shallower_twins, prefer_supported_top_grasps,
)
from p1_migration.online_loop import rejected_before_pregrasp_motion
from p1_migration.route_probe import JointFrames


def test_contact_coverage_reranks_only_near_scores_within_the_same_effort_group():
    rows = [dict(rank=i, score=s) for i, s in enumerate((.95, .94, .89, .98), start=1)]
    effort = {i: dict(retimed=(i == 4)) for i in range(1, 5)}
    support = {1: .4, 2: .8, 3: 1., 4: 1.}
    assert [r['rank'] for r in order_near_scores(rows, effort, support)] == [2, 1, 3, 4]
    assert [r['score'] for r in rows] == [.95, .94, .89, .98]


def test_wider_score_band_prefers_pad_support_without_removing_the_fallback():
    rows = [dict(rank=1, score=.85), dict(rank=2, score=.79), dict(rank=3, score=.70)]
    effort = {i: dict(retimed=False) for i in (1, 2, 3)}
    support = {1: .64, 2: .76, 3: 1.}
    assert [r['rank'] for r in order_near_scores(rows, effort, support, band=.08)] == [2, 1, 3]
    assert [r['score'] for r in rows] == [.85, .79, .70]


def test_supported_pinch_takes_priority_over_an_unretimed_low_coverage_grasp():
    rows = [dict(rank=1, score=.064), dict(rank=2, score=.539)]
    effort = {1: dict(retimed=False), 2: dict(retimed=True)}
    support = {1: .158, 2: 1.}
    assert order_near_scores(rows, effort, support, priority_pad_coverage=.5) == rows[::-1]


def test_opposed_faces_distinguish_an_edge_grasp_without_removing_it():
    jaw_model = np.array([0., .7]), np.array([.06, .14]), np.zeros((2, 2, 2, 2))
    tool = np.eye(4)
    core = np.eye(4), np.array([.10, .12, .06])
    centered = opposed_face_evidence(tool, core, jaw_model)
    tool[2, 3] = .05
    edge = opposed_face_evidence(tool, core, jaw_model)
    assert centered == (1., 0.)
    assert edge[1] > 1.25
    rows = [{'rank': 1, 'score': .9}, {'rank': 2, 'score': .8}]
    assert deprioritize_off_face_grasps(rows, {1: edge, 2: centered}) == rows[::-1]


def test_pregrasp_reuses_predictions_only_when_collision_blocks_motion_before_start():
    rejection = dict(stage='to_pregrasp', rejected={'world_unresolved': ['finger vs parcel']})
    report = dict(result='pregrasp_rejected', stages=[dict(stage='return_route_check'), rejection])
    assert rejected_before_pregrasp_motion(report)
    assert not rejected_before_pregrasp_motion(dict(report, stages=[
        dict(stage='to_pregrasp', interrupted_at_sim_s=.1), rejection]))
    assert not rejected_before_pregrasp_motion(dict(report, result='sample_not_stationary'))


def test_thin_box_prefers_a_shallower_twin_but_keeps_the_original_pose():
    rows = [dict(rank=i, score=1. - i / 10.) for i in (1, 2, 3, 4)]
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, 3] = [[0, 0, .2], [0, 0, .16], [0, 0, .18], [.005, 0, .18]]
    support = {1: .9, 2: .2, 3: .6, 4: .9}
    ordered = prefer_shallower_twins(rows, poses, support)
    assert [row['rank'] for row in ordered] == [3, 1, 2, 4]
    assert ordered[1] is rows[0]
    support[2] = .65
    assert [row['rank'] for row in prefer_shallower_twins(rows, poses, support)] == [2, 3, 1, 4]


def test_thin_box_prefers_well_supported_top_grasps_without_removing_other_candidates():
    from scipy.spatial.transform import Rotation

    rows = [dict(rank=k, score=1. - k / 100) for k in (1, 2, 3)]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, :3, :3] = Rotation.from_euler('x', [105, 125, 125], degrees=True).as_matrix()
    support = {1: .91, 2: .61, 3: .935}
    assert prefer_supported_top_grasps(rows, poses, support, np.array([0., 0., 1.])) == [
        rows[2], rows[0], rows[1]]


def test_initial_centering_only_targets_fixable_asymmetric_opening():
    relative = np.eye(4)
    dimensions = np.array([.114, .12, .06])
    relative[0, 3] = .011
    assert contact_needs_centering(relative, dimensions, .1285)
    relative[0, 3] = -.005
    assert not contact_needs_centering(relative, dimensions, .1285)
    relative[0, 3] = .030
    assert not contact_needs_centering(relative, dimensions, .1285)
    relative[0, 3] = .011
    assert not contact_needs_centering(relative, dimensions, .110)


def test_derived_candidate_screens_contact_first_but_keeps_all_samples_for_clear_routes(tmp_path, monkeypatch):
    from p1_migration import candidate_probe

    path = tmp_path / 'candidates.npz'
    np.savez(path, poses_robot_m=np.repeat(np.eye(4)[None], 2, axis=0),
             scores=[.9, .8], candidate_instance_ranks=[0, 0])
    joints = np.zeros((4, 1, 6))
    joints[:, 0, 0] = [0., .1, .045, .145]

    class Solver:
        def solve(self, poses):
            return joints, np.ones((len(poses), 1), dtype=bool)

    visited = []

    class Scene:
        def screen(self, q, *, target_core, first_conflict):
            assert first_conflict
            visited.append(q[0])
            issue = [dict(pair=['finger', 'target'])] if q[0] == .045 else []
            return dict(self_unresolved=[], world_unresolved=issue)

    monkeypatch.setattr(candidate_probe, 'AnalyticER7', lambda _: Solver())
    monkeypatch.setattr(candidate_probe, 'SourceClearance', lambda *_: Scene())
    result = candidate_probe.run(tmp_path, path, source='rgbd_opposed_top')
    assert [row['rank'] for row in result['passed']] == [2]
    np.testing.assert_allclose(visited, [.045, .145, .1, .1225])
    assert result['static_states_checked'] == 4


def test_cached_joint_transforms_preserve_urdf_fk_with_mimic_and_fixed_joints():
    root = ET.fromstring('''
    <robot>
      <link name="base"/><link name="arm"/><link name="hand"/><link name="pad"/>
      <joint name="pad_mimic" type="revolute">
        <parent link="hand"/><child link="pad"/><axis xyz="1 0 0"/>
        <mimic joint="rq_finger_joint" multiplier="-1" offset="0.01"/>
      </joint>
      <joint name="joint_1" type="revolute">
        <parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
      </joint>
      <joint name="seat" type="fixed">
        <parent link="arm"/><child link="hand"/><origin xyz="0.03 0 0.01" rpy="0.1 0 0"/>
      </joint>
    </robot>''')
    expected = frames(root, {'joint_1': .47, 'rq_finger_joint': .2})
    actual = JointFrames(root).evaluate([.47, 0., 0., 0., 0., 0.], .2)
    for link in expected:
        np.testing.assert_array_equal(actual[link], expected[link])


def test_candidate_sweep_caches_exact_states_only_inside_one_scene(monkeypatch, tmp_path):
    from p1_migration import candidate_probe

    calls = []

    class Scene:
        def screen(self, q, *, target_core, first_conflict):
            calls.append((float(q[0]), target_core, first_conflict))
            return {'world_unresolved': []}

    monkeypatch.setattr(candidate_probe, 'AnalyticER7', lambda *_: None)
    monkeypatch.setattr(candidate_probe, 'SourceClearance', lambda *_: Scene())
    first = candidate_probe.CandidateSweep(tmp_path, [], 'first')
    second = candidate_probe.CandidateSweep(tmp_path, [], 'different')
    q = np.zeros(6)
    first.screen(q, first_conflict=False)
    first.screen(q.copy(), first_conflict=False)
    first.screen(q, first_conflict=True)
    second.screen(q, first_conflict=False)
    assert first.hits == 1
    assert calls == [(0., 'first', False), (0., 'first', True), (0., 'different', False)]


def test_next_instance_reuses_one_observation_and_keeps_other_instances_as_obstacles(tmp_path, monkeypatch):
    import json
    from p1_migration import online_probe

    report = dict(robot_axes_world=np.eye(3).tolist(), robot_base_m=[0, 0, 0],
                  feed_axes_world=np.eye(3).tolist(), feed_center_m=[0, 0, 0])
    (tmp_path / 'asset_preflight.json').write_text(json.dumps(report))
    (tmp_path / 'perception_request.json').write_text('{}')
    np.savez(tmp_path / 'observed_instances.npz', predicted_mask_indices=[7, 3])
    inference_calls = []

    class Worker:
        def request(self, request, *, retry):
            inference_calls.append(request)
            return dict(predictions=str(tmp_path / 'grasp_predictions.npz'),
                        metadata=dict(distinct_sam_indices=[7, 3], timings={}))

    def project(*args, mask_index):
        pose = np.eye(4)
        pose[0, 3] = mask_index / 10.
        return pose, np.full(3, .1)

    def plan(cache, out, dt, predictions, observation, extra, target, dims,
             rank, mask, centered, clearance, extended, urdf, ik, jaw, measurement):
        assert [box['name'] for box in extra] == [f'p1_observed_instance_{3 if rank == 0 else 7}']
        if rank == 0:
            return None
        row = dict(rank=103, contact_center_shift_m=0.)
        return out / 'candidates.json', row, out / 'plan.json', {}

    monkeypatch.setattr(online_probe.transport_probe, 'estimate_payload', project)
    monkeypatch.setattr(online_probe, 'ArmIK', lambda path: None)
    monkeypatch.setattr(online_probe, 'aperture_model', lambda path: None)
    monkeypatch.setattr(online_probe, 'plan_instance', plan)
    result = online_probe.prepare(tmp_path, tmp_path, 1 / 120, Worker(), 0., 0.)
    assert len(inference_calls) == 1
    assert result[1] == 103
    np.testing.assert_allclose(result[3], [.3, 0., 0.])


def test_route_failure_tries_geometry_without_second_inference(tmp_path, monkeypatch):
    import json
    from p1_migration import online_probe

    report = dict(robot_axes_world=np.eye(3).tolist(), robot_base_m=[0, 0, 0],
                  feed_axes_world=np.eye(3).tolist(), feed_center_m=[0, 0, 0])
    (tmp_path / 'asset_preflight.json').write_text(json.dumps(report))
    (tmp_path / 'perception_request.json').write_text('{}')
    np.savez(tmp_path / 'observed_instances.npz', predicted_mask_indices=[7])
    calls = []

    class Worker:
        def request(self, request, *, retry):
            calls.append('inference')
            return dict(predictions=str(tmp_path / 'grasp_predictions.npz'),
                        metadata=dict(distinct_sam_indices=[7], timings={}))

    def plan(*args, geometry_only=False, deferred=None):
        calls.append('geometry' if geometry_only else 'raw')
        args[-1]['transport_attempts'].append(dict(passed=geometry_only))
        if geometry_only:
            return (tmp_path / 'derived.json', dict(rank=1, contact_center_shift_m=0.),
                    tmp_path / 'loaded.json', dict(candidate_source='rgbd_opposed_top'))
        return None

    monkeypatch.setattr(online_probe.transport_probe, 'estimate_payload',
                        lambda *a, **kw: (np.eye(4), np.full(3, .1)))
    monkeypatch.setattr(online_probe, 'ArmIK', lambda path: None)
    monkeypatch.setattr(online_probe, 'aperture_model', lambda path: None)
    monkeypatch.setattr(online_probe, 'plan_instance', plan)
    result = online_probe.prepare(tmp_path, tmp_path, 1 / 120, Worker(), 0., 0., extended_release=True)
    assert calls == ['inference', 'raw', 'geometry']
    assert result[-1]['candidate_source'] == 'rgbd_opposed_top'


def test_lone_backoff_retry_reuses_the_frame_and_preserves_its_plan_on_alternative_failure(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from p1_migration import online_probe

    report = dict(robot_axes_world=np.eye(3).tolist(), robot_base_m=[0, 0, 0],
                  feed_axes_world=np.eye(3).tolist(), feed_center_m=[0, 0, 0])
    (tmp_path / 'asset_preflight.json').write_text(json.dumps(report))
    (tmp_path / 'perception_request.json').write_text('{}')
    np.savez(tmp_path / 'observed_instances.npz', predicted_mask_indices=[7])
    calls = []

    def infer(*args, **kwargs):
        calls.append('inference')
        return dict(predictions=str(tmp_path / 'grasp_predictions.npz'),
                    metadata=dict(distinct_sam_indices=[7], timings={}))

    def plan(_cache, out, *args, geometry_only=False, **kwargs):
        calls.append('geometry' if geometry_only else 'backoff')
        path = out / 'loaded_plan.json'
        if geometry_only:
            path.write_text('rejected geometry')
            return None
        path.write_text('usable backoff')
        row = dict(rank=392, source='graspgen_backoff', contact_center_shift_m=0.)
        args[-1]['candidate_search_order'] = [row]
        return out / 'candidates.json', row, path, {}

    monkeypatch.setattr(online_probe.transport_probe, 'estimate_payload',
                        lambda *a, **kw: (np.eye(4), np.full(3, .1)))
    monkeypatch.setattr(online_probe, 'ArmIK', lambda path: None)
    monkeypatch.setattr(online_probe, 'aperture_model', lambda path: None)
    monkeypatch.setattr(online_probe, 'plan_instance', plan)
    result = online_probe.prepare(tmp_path, tmp_path, .01, SimpleNamespace(request=infer), 0., 0.,
                                  extended_release=True, failed_pose=np.eye(4))
    assert calls == ['inference', 'backoff', 'geometry']
    assert result[1] == 392 and result[2].read_text() == 'usable backoff'


def test_single_raw_candidate_can_defer_height_search_without_rechecking_default(tmp_path, monkeypatch):
    from functools import partial
    from types import SimpleNamespace

    from p1_migration import online_probe

    calls = []

    def route(*args, deadline, **kwargs):
        height = args[5]
        calls.append((height, round(deadline, 2)))
        return dict(passed=False, planning_wall_s=0.,
                    fixed_tool_release_rejected=height == .065,
                    search_budget_exhausted=height != .065,
                    rejected_pairs={'open_hand vs released parcel': 1})

    monkeypatch.setattr(online_probe.transport_probe, 'prepare', route)
    monkeypatch.setattr(online_probe, 'time', SimpleNamespace(perf_counter=lambda: 0.))
    for landed in (0, 7):
        calls.clear()
        obstacles = [dict(name=f'p1_delivered_{i}') for i in range(landed)]
        measurement = dict(transport_attempts=[])
        search = partial(online_probe.search_transport, tmp_path, tmp_path, .01, None, obstacles, None,
                         None, 0, 0, .065, True, None, measurement, None, {}, [{'rank': 1}],
                         {1: .1}, {}, None, None, '')
        deferred = []
        assert search(defer=(deferred, search)) is None
        prefix = [(.085, .9)] if landed else []
        assert calls == prefix + [(.065, .9), (.075, .32)]
        assert len(deferred) == 1
        assert deferred[0]() is None
        assert calls == prefix + [(.065, .9), (.075, .32), (.075, .9)]


def test_lift_endpoint_check_precedes_return_and_blocks_bad_candidate(tmp_path, monkeypatch):
    from p1_migration import online_probe

    calls = []

    def route(_cache, row, *args, return_gate, **kwargs):
        rank = row['rank']
        calls.append(('lift', rank))
        if rank == 24:
            reason = 'no_checked_lift_endpoint'
        elif not return_gate():
            reason = 'return_route_rejected'
        else:
            calls.append(('transport', rank))
            reason = 'blocked'
        return dict(passed=False, planning_wall_s=0., rejected_pairs={reason: 1})

    monkeypatch.setattr(online_probe.transport_probe, 'prepare', route)
    measurement = dict(transport_attempts=[])
    conflict = dict(world_unresolved=[dict(pair=['right_pad', 'outlet_plate'])])
    result = online_probe.search_transport(
        tmp_path, tmp_path, .01, None, [], None, None, 0, 0, .030, True, None, measurement,
        None, {}, [{'rank': 24}, {'rank': 25}, {'rank': 87}], {24: .1, 25: .1, 87: .1}, {}, None, None, '',
        return_screen=lambda row: conflict if row['rank'] == 25 else None)

    assert result is None
    assert calls == [('lift', 24), ('lift', 25), ('lift', 87), ('transport', 87)]
    assert [(r['rank'], r['passed']) for r in measurement['return_forecast_checks']] == [
        (25, False), (87, True)]


def test_recovery_tries_other_candidates_before_duplicate_release_heights(tmp_path, monkeypatch):
    from p1_migration import online_probe

    calls = []
    return_checks = []

    def route(_cache, row, _obs, _aperture, _extra, clearance, **kwargs):
        rank = row['rank']
        calls.append((rank, clearance))
        assert kwargs['return_gate']()
        return dict(passed=rank == 1 and clearance == .075, planning_wall_s=0.,
                    rejected_pairs={'open_hand vs released parcel': 1})

    monkeypatch.setattr(online_probe.transport_probe, 'prepare', route)
    result = online_probe.search_transport(
        tmp_path, tmp_path, .01, None, [], None, None, 0, 0, .065, True, None,
        dict(transport_attempts=[]), None, {}, [{'rank': 1}, {'rank': 2}],
        {1: .1, 2: .1}, {1: dict(motion_s=.2)}, None, None, '',
        prioritize_candidates=True, return_screen=lambda row: return_checks.append(row['rank']),
        effort_screen=lambda *_: [dict(passed=True, motion_s=.2)])

    assert calls == [(1, .065), (2, .065), (1, .075)]
    assert return_checks == [1, 2]
    assert result[1]['rank'] == 1


def test_forecast_reuses_departure_without_treating_margin_escape_as_hard_collision(monkeypatch):
    from collections import Counter
    from p1_migration import return_route as rr

    seen = Counter()
    departure_ik = []
    issue = dict(pair=['pad', 'housing'], witness_m=-.002)

    class Model:
        def __init__(self, padded):
            self.padded = padded

        def screen(self, q, *, target_core, allow_return_pad_overlap):
            assert allow_return_pad_overlap
            seen[self.padded, tuple(q)] += 1
            x, y = q
            blocked = (.4 < x < .6 and abs(y) < .1) or (.4 < x < .6 and y > .5)
            margin = self.padded and x == 0.
            return dict(self_unresolved=[], world_unresolved=[issue] if blocked or margin else [])

    def offset(q, distance, *args):
        departure_ik.append(distance)
        return q + [0., distance]

    def blend(start, goal, *args, vertical_departures, path_screen, deadline=None, target_padding=0.):
        y = goal[0] - 1. + .2
        samples = np.array([start, [.5, y], goal])
        result = path_screen(samples, reject_first=True)
        return (None if result else object()), None, None

    monkeypatch.setattr(rr, 'offset_joints', offset)
    monkeypatch.setattr(rr, 'clear_return_blend', blend)
    probe = rr.return_forecast_probe(np.zeros(2), .01, None, None, None, Model(True), Model(False), None)

    assert probe(np.array([1., 0.])) is None
    assert probe(np.array([2., 0.]))['world_unresolved'] == [issue]
    assert departure_ik == [.02, .04, .08, .14]
    assert seen[True, (0., 0.)] == seen[False, (0., 0.)] == 1
