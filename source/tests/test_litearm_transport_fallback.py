from types import SimpleNamespace
from threading import RLock

import numpy as np

from litearm_migration.transport_fallback import optimized_release, warm_loaded_trajopt


class Planner:
    def __init__(self, clear=True):
        self.clear = clear
        self.calls = []

    def analytic_batch_goal_candidates(self, names, start, positions, quaternions):
        return [[dict(joint_positions=[.1]*7)] for _ in positions]

    def plan_joint_positions(self, names, start, goal, **kwargs):
        self.calls.append(('trajopt', kwargs))
        return SimpleNamespace(success=True, status='OPTIMIZED', joint_names=names,
            positions=np.array([start, goal]), interpolation_dt=.02)

    def trajectory_tcp_path_efficiency(self, path):
        return 1.2

    def check_source_joint_limits(self, names, positions, interpolation):
        self.calls.append(('limits', interpolation))
        return dict(passed=True)

    def check_attached_transfer(self, names, samples, target):
        self.calls.append(('payload', target))
        return dict(passed=self.clear)


def options():
    return [dict(release_position=[.3, 0., .5], drop_quaternion_wxyz=[1., 0., 0., 0.])]


def test_blocked_joint_chord_gets_optimized_path_with_all_proofs_retained():
    planner = Planner()
    joined = []
    result = optimized_release(planner, tuple(f'j{i}' for i in range(7)), np.zeros(7),
        options(), 'parcel', 2., collision_positions=lambda q:q,
        complete_check=lambda result: joined.append(result) or dict(passed=True))
    assert result is not None
    assert result['release_segment']['distance_m'] == 0.
    assert result['direct_release_diagnostics']['mode'] == 'curobo_trajopt_after_blocked_joint_interpolation'
    assert joined
    assert [row[0] for row in planner.calls] == ['trajopt', 'limits', 'payload']


def test_collision_or_joined_curve_failure_never_authorizes_transport():
    for planner, proof in ((Planner(False), True), (Planner(), False)):
        result = optimized_release(planner, tuple(f'j{i}' for i in range(7)), np.zeros(7),
            options(), 'parcel', 2., collision_positions=lambda q:q,
            complete_check=lambda result: dict(passed=proof))
        assert result is None


def test_loaded_warmup_is_private_and_discards_trajectory(monkeypatch):
    monkeypatch.setenv('LITEARM_WARM_LOADED_TRAJOPT', '1')
    planner = Planner()
    planner.joint_names = ('q',)
    planner.joint_limits = {'q': (-1., 1.)}
    planner.reset_seed = lambda: planner.calls.append(('reset_seed',))
    start = np.array([0.5])
    snapshot = SimpleNamespace(planner=planner, q=lambda: start,
                               cycle_dir=SimpleNamespace(name='startup_next_pick_geometry'))
    assert warm_loaded_trajopt(snapshot) is None
    assert not planner.calls
    snapshot.cycle_dir.name = 'startup_loaded_route_geometry'
    report = warm_loaded_trajopt(snapshot)
    assert report['success'] and not report['execution_authorized']
    assert 'positions' not in report
    assert [row[0] for row in planner.calls] == ['trajopt', 'reset_seed']
    np.testing.assert_array_equal(start, [.5])


def test_batched_loaded_trajopt_falls_back_when_joined_proof_rejects(monkeypatch):
    from isaaclab_pipeline import grasp_batch_approach
    monkeypatch.setenv('LITEARM_BATCH_LOADED_TRAJOPT', '1')
    planner = Planner()
    planner._motion_gen_lock = RLock()

    def batch(raw, names, start, goals):
        assert raw is planner
        planner.calls.append(('batch', len(goals)))
        return [SimpleNamespace(success=True, status='BATCH', joint_names=names,
            positions=np.array([start, goal]), interpolation_dt=.02) for goal in goals]

    monkeypatch.setattr(grasp_batch_approach, 'batch_joint_trajopt', batch)
    result = optimized_release(planner, tuple(f'j{i}' for i in range(7)), np.zeros(7),
        options(), 'parcel', 2., collision_positions=lambda q: q,
        complete_check=lambda release: dict(passed=release['direct_release_trajectory'].status != 'BATCH'))
    assert result is not None and result['complete_curve_check']['passed']
    assert [row[0] for row in planner.calls] == ['batch', 'limits', 'payload',
                                                 'trajopt', 'limits', 'payload']


def test_fallback_is_actual_loaded_only_and_keeps_successful_fast_path(monkeypatch):
    from isaaclab_pipeline import extraction_routes
    from litearm_migration import transport_fallback
    from litearm_migration.release_batch import actual_scope
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', 'actual')
    fast = [None]
    monkeypatch.setattr(extraction_routes, 'plan_direct_loaded_release', lambda *a, **kw: fast[0])
    calls = []
    sentinel = object()
    monkeypatch.setattr(transport_fallback, 'optimized_release',
                        lambda *a, **kw: calls.append(True) or sentinel)
    transport_fallback.install()
    function = extraction_routes.plan_direct_loaded_release
    args = (object(), tuple(), [], options(), 'parcel', 5., 2.25)
    assert function(*args) is None
    assert not calls
    assert actual_scope(function)(*args) is sentinel
    fast[0] = dict(accepted=True)
    assert actual_scope(function)(*args) is fast[0]
    assert len(calls) == 1
