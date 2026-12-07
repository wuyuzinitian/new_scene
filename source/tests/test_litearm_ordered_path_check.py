from types import SimpleNamespace

import numpy as np
import pytest

from litearm_migration.ordered_path_check import approach_proof_batches, check, first_valid_batches


def test_small_first_proof_keeps_all_candidates_in_order(monkeypatch):
    monkeypatch.setenv('LITEARM_SMALL_FIRST_APPROACH_PROOF', '1')
    owners = list(range(13))
    batches = list(approach_proof_batches(owners, exhaustive=False))
    assert [len(batch) for batch in batches] == [2, 8, 3]
    assert sum(batches, []) == owners
    assert [len(batch) for batch in approach_proof_batches(owners, exhaustive=True)] == [8, 5]


def test_loaded_curve_overlay_keeps_both_adapter_groups():
    from litearm_migration.runtime_overlay import SUBSTITUTIONS

    replacements = SUBSTITUTIONS['piper_selection_runtime.py']
    assert any('first_valid_batches' in new for _, new in replacements)
    assert any('consume_prefix' in new for _, new in replacements)


@pytest.mark.parametrize('winner, sizes', [(0, [1]), (3, [1, 4]), (None, [1, 4, 4, 1])])
def test_loaded_curves_prepared_only_as_needed(winner, sizes):
    seen = []
    def prepare(lift, candidates):
        assert lift == 'lift'
        seen.append(len(candidates))
        reports = []
        for candidate in candidates:
            reports.append({'passed': candidate == winner})
            if candidate == winner:
                break
        return reports
    reports = first_valid_batches(prepare, 'lift', list(range(10)))
    assert seen == sizes
    assert len(reports) == (10 if winner is None else winner + 1)
    assert reports[-1]['passed'] == (winner is not None)


def test_loaded_curves_reject_truncated_failure_batch():
    with pytest.raises(RuntimeError, match='Incomplete'):
        first_valid_batches(lambda lift, drops: [{'passed': False}], None, list(range(5)))


@pytest.mark.parametrize('failure', [None, 0, 7, 8, 31, 63])
def test_same_acceptance_and_first_failure(failure, monkeypatch):
    monkeypatch.setenv('LITEARM_ORDERED_PATH_CHECK', '1')
    calls = []
    def states(names, rows):
        calls.extend(rows[:, 0].tolist())
        return np.ones(len(rows), dtype=bool) if failure is None else rows[:, 0] != failure
    planner = SimpleNamespace(_attached_payload_box={}, check_states=states)
    rows = np.arange(64)[:, None]
    valid = check(planner, ['joint'], rows)
    assert valid.all() == (failure is None)
    if failure is None:
        assert calls == list(range(64))
    else:
        assert np.flatnonzero(~valid)[0] == failure
        assert calls == list(range((failure//8+1)*8))


@pytest.mark.parametrize('options', [(True, False), (False, True)])
def test_exemption_paths_keep_full_source_check(options):
    calls = []
    def states(names, rows):
        calls.append(len(rows))
        return np.zeros(len(rows), dtype=bool)
    planner = SimpleNamespace(_attached_payload_box={}, check_states=states)
    assert not check(planner, ['joint'], np.zeros((64, 1)), *options).any()
    assert calls == [64]


def test_unloaded_path_unchanged():
    calls = []
    def states(names, rows):
        calls.append(len(rows))
        return np.ones(len(rows), dtype=bool)
    planner = SimpleNamespace(_attached_payload_box=None, check_states=states)
    check(planner, ['joint'], np.zeros((64, 1)))
    assert calls == [64]
