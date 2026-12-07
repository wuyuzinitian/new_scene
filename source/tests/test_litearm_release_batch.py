from types import SimpleNamespace

import numpy as np
import pytest

from litearm_migration.assets import ROOT
from litearm_migration.runtime_overlay import SUBSTITUTIONS


def release_function(adapted):
    text = (ROOT/'isaaclab_pipeline/extraction_routes.py').read_text()
    if adapted:
        for old, new in SUBSTITUTIONS['extraction_routes.py']:
            assert text.count(old) == 1
            text = text.replace(old, new)
    scope = {'__package__': 'isaaclab_pipeline'}
    exec(compile(text, 'release_batch_test', 'exec'), scope)
    scope['_direct_release_result'] = lambda path, option, attempts, diagnostics: dict(
        direct_release_trajectory=path, selected_option=option, attempts=attempts)
    return scope['plan_direct_loaded_release']


@pytest.mark.parametrize('success_id', [0, 9, None])
@pytest.mark.parametrize('joined', [True, False])
@pytest.mark.parametrize('batching', [True, False])
def test_release_batch_preserves_goal_and_full_curve_checks(success_id, joined, batching, monkeypatch):
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', '1' if batching else 'actual')
    results = []
    call_logs = []
    for adapted in (False, True):
        calls = {'scalar': 0, 'batch': 0, 'goals': [], 'proofs': []}
        def path(goal):
            index = int(goal[0])
            return SimpleNamespace(success=index in (0, 9), status='test',
                                   positions=np.array([[0.], [index]]))
        def scalar(*args, selected_goal_positions, **kwargs):
            calls['scalar'] += 1
            return path(selected_goal_positions)
        def batch(names, start, goals, speed):
            calls['batch'] += 1
            return [path(goal) for goal in goals]
        def goal_clear(goal):
            calls['goals'].append(int(goal[0]))
            return goal[0] != 2
        def proof(result):
            index = int(result['direct_release_trajectory'].positions[-1, 0])
            calls['proofs'].append(index)
            return {'passed': index == success_id}
        planner = SimpleNamespace(
            analytic_batch_goal_candidates=lambda *args: [[{'joint_positions': [i]}] for i in range(12)],
            plan_pose_interpolated=scalar, plan_fixed_goal_options_interpolated=batch,
            trajectory_tcp_path_efficiency=lambda path: 1.,
            check_attached_transfer=lambda *args: {'passed': True})
        result = release_function(adapted)(planner, ['joint'], np.array([0.]),
            [dict(release_position=[i, 0., 0.], drop_quaternion_wxyz=[1., 0., 0., 0.]) for i in range(12)],
            'parcel', 1., 2., collision_positions=lambda q: q,
            loaded_prefix=np.array([[0.], [0.]]) if joined else None, goal_clear=goal_clear,
            complete_check=proof, complete_execution_only=True)
        results.append(None if result is None else result['selected_option']['release_position'][0])
        call_logs.append(calls)
        if adapted and batching:
            assert calls['scalar'] == 0
            assert calls['batch'] in (1, 2)
            assert calls['goals'] == list(range(8 if success_id == 0 else 12))
            assert calls['proofs'] == ([0] if success_id == 0 else [0, 9])
    assert results == [success_id, success_id]
    if not batching:
        assert call_logs[0] == call_logs[1]


@pytest.mark.parametrize('joined', [False, True])
def test_witness_only_paths_cannot_bypass_the_complete_proof(joined, monkeypatch):
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', '1')
    monkeypatch.setenv('LITEARM_RELEASE_WITNESS_ONLY', '1')
    calls = []

    def batch(names, start, goals, speed, **kwargs):
        calls.append(('proposal', kwargs.get('witness_only', False)))
        return [SimpleNamespace(success=True, status='proposal', positions=np.zeros((2, 1)))]

    def proof(path):
        calls.append(('complete', True))
        return {'passed': False}

    planner = SimpleNamespace(analytic_batch_goal_candidates=lambda *args: [[{'joint_positions': [0.]}]],
        plan_fixed_goal_options_interpolated=batch, trajectory_tcp_path_efficiency=lambda path: 1.,
        check_attached_transfer=lambda *args: {'passed': True})
    result = release_function(True)(planner, ['q'], np.zeros(1),
        [dict(release_position=[0., 0., 0.], drop_quaternion_wxyz=[1., 0., 0., 0.])],
        'parcel', 1., 2., collision_positions=lambda q: q,
        loaded_prefix=np.zeros((2, 1)) if joined else None,
        complete_check=proof, complete_execution_only=joined)
    assert result is None
    assert calls == [('proposal', joined), ('complete', True)]


def test_lazy_goals_use_existing_batch_gate_and_stop_early():
    from litearm_migration.release_batch import lazy_goal_check
    class Gate:
        def __init__(self):
            self.batches = []
        def tool_release_goal_clear(self, q):
            raise AssertionError('Serial gate should not be called')
        def tool_release_goals_clear(self, qs):
            self.batches.append(qs)
            return [q[0] != 2 for q in qs]
    gate = Gate()
    check = lazy_goal_check(gate.tool_release_goal_clear,
                           [(None, dict(joint_positions=[i])) for i in range(100)])
    assert check([0]) and check([7]) and not check([2])
    assert len(gate.batches) == 1
    assert len(gate.batches[0]) == 8


def test_overlapping_goal_windows_never_recheck_same_state():
    from litearm_migration.release_batch import lazy_goal_check

    seen = []
    def gate(goal):
        seen.append(goal[0])
        return goal[0] != 2

    check = lazy_goal_check(gate, [(None, dict(joint_positions=[i]))
                                   for i in (0, 1, 1, 2, 3, 0, 4)], size=4)
    assert check([3])
    assert check([0]) and check([1]) and not check([2]) and check([4])
    assert sorted(seen) == list(range(5))


def test_default_is_actual_scope_and_global_batch_remains_opt_in(monkeypatch, tmp_path):
    from litearm_migration import runtime_overlay
    from litearm_migration.release_batch import enabled
    monkeypatch.setattr(runtime_overlay, 'DIRECTORY', tmp_path)
    build = runtime_overlay.build
    monkeypatch.delenv('LITEARM_RELEASE_BATCH', raising=False)
    report = build()
    assert report['substitutions']['extraction_routes.py']['edits']
    assert not enabled()
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', '0')
    report = build()
    assert report['substitutions']['extraction_routes.py']['edits'] == []
    edits = report['substitutions']['curobo_planner.py']['edits']
    assert len(edits) == 1
    assert 'ordered_path_check' in edits[0]['new']
    try:
        monkeypatch.setenv('LITEARM_RELEASE_BATCH', '1')
        report = build()
        assert report['substitutions']['extraction_routes.py']['edits']
        edits = [row['new'] for row in report['substitutions']['curobo_planner.py']['edits']]
        assert any('ordered_path_check' in row for row in edits)
        assert any('check_options' in row and 'witness_only=witness_only' in row for row in edits)
    finally:
        monkeypatch.delenv('LITEARM_RELEASE_BATCH', raising=False)
        build()


def test_actual_scope_does_not_change_background_planning(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from litearm_migration.release_batch import actual_scope, enabled, lazy_goal_check
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', 'actual')
    assert not enabled()
    predicate = lambda q: True
    assert lazy_goal_check(predicate, [], enabled=enabled()) is predicate
    @actual_scope
    def compile_actual():
        assert enabled()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(enabled).result() is False
        return 42
    assert compile_actual() == 42
    assert not enabled()
    @actual_scope
    def fail():
        raise ValueError('test')
    with pytest.raises(ValueError):
        fail()
    assert not enabled()
