import copy
from types import SimpleNamespace

import pytest

from litearm_migration.branch_frontier import candidate_frontier_size, prepare


def test_first_wave_keeps_each_candidate_and_original_branch_order():
    records = [dict(pair_candidates=[dict(id=i), dict(id=i+10)]) for i in range(5)]
    original = copy.deepcopy(records)
    seen = []
    def solve(adapter, names, start, pre, quat, contacts, rows, obstacles, deadline):
        seen.append(copy.deepcopy(rows))
        return [dict(success=True)], dict(timings_s=dict(total=.1))
    result, report = prepare(solve, SimpleNamespace(), (), [], [], [], [], records, (), 123.)
    assert result[0]['success']
    assert len(seen) == 1
    assert [row['pair_candidates'][0]['id'] for row in seen[0]] == list(range(5))
    assert all(len(row['pair_candidates']) == 1 for row in seen[0])
    assert records == original
    assert not report['full_branch_fallback_required']


def test_full_original_branch_search_remains_available_after_failed_first_wave():
    records = [dict(pair_candidates=[dict(id=1), dict(id=2)])]
    seen = []
    def solve(adapter, names, start, pre, quat, contacts, rows, obstacles, deadline):
        seen.append(copy.deepcopy(rows))
        success = len(rows[0]['pair_candidates']) == 2
        rows[0]['pair_candidates'].clear()
        return [dict(success=success)], dict(timings_s=dict(total=.1), numeric_ik_calls=0)
    result, report = prepare(solve, SimpleNamespace(), (), [], [], [], [], records, ())
    assert result[0]['success']
    assert len(seen) == 2
    assert seen[1] == records
    assert len(records[0]['pair_candidates']) == 2
    assert report['full_branch_fallback_required']
    assert report['timings_s']['total'] == .2


def test_exhaustive_validation_does_not_use_progressive_branch_frontier():
    records = [dict(pair_candidates=[1, 2])]
    adapter = SimpleNamespace(batch_context=SimpleNamespace(args=SimpleNamespace(
        strict_predicted_grip_preflight=True)))
    def solve(adapter, names, start, pre, quat, contacts, rows, obstacles, deadline):
        assert rows is records
        return [dict(success=True)], {}
    result, _ = prepare(solve, adapter, (), [], [], [], [], records, ())
    assert result[0]['success']


def test_frontier_size_never_changes_exhaustive_validation(monkeypatch):
    monkeypatch.delenv('LITEARM_APPROACH_FRONTIER_SIZE', raising=False)
    assert candidate_frontier_size(False) == 5
    monkeypatch.setenv('LITEARM_APPROACH_FRONTIER_SIZE', '2')
    assert candidate_frontier_size(False) == 2
    assert candidate_frontier_size(True) == 5
    monkeypatch.setenv('LITEARM_APPROACH_FRONTIER_SIZE', '0')
    with pytest.raises(ValueError, match='between 1 and 5'):
        candidate_frontier_size(False)
