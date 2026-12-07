from types import SimpleNamespace

import numpy as np
import pytest

from litearm_migration.path_witness import check_options


@pytest.fixture(autouse=True)
def enable_batch(monkeypatch):
    monkeypatch.setenv('LITEARM_RELEASE_BATCH', '1')


def test_failed_paths_stop_early_passing_paths_keep_all_samples():
    paths = [np.column_stack([np.full(64, i), np.arange(64)]) for i in range(3)]
    seen = []
    def check(names, rows):
        seen.extend(map(tuple, rows))
        return ~(((rows[:, 0] == 0) & (rows[:, 1] == 32)) |
                 ((rows[:, 0] == 1) & (rows[:, 1] == 11)))
    result = check_options(SimpleNamespace(check_states=check), ['owner', 'sample'], paths).reshape(3, 64)
    assert result.all(axis=1).tolist() == [False, False, True]
    assert sum(owner == 0 for owner, _ in seen) == 5
    assert sum(owner == 1 for owner, _ in seen) == 64
    assert sum(owner == 2 for owner, _ in seen) == 64
    assert len(seen) == len(set(seen))


def test_short_paths_and_incomplete_results():
    planner = SimpleNamespace(check_states=lambda names, rows: np.ones(len(rows), dtype=bool))
    assert check_options(planner, ['q'], [np.ones((2, 1)), np.ones((3, 1))]).all()
    planner.check_states = lambda names, rows: [True]
    with pytest.raises(RuntimeError, match='Incomplete'):
        check_options(planner, ['q'], [np.ones((2, 1))])


def test_witness_proposals_intentionally_leave_remaining_samples_to_final_proof():
    counts = []

    def check(names, rows):
        counts.append(len(rows))
        return np.ones(len(rows), dtype=bool)

    assert check_options(SimpleNamespace(check_states=check), ['q'],
                         [np.arange(64)[:, None]], witness_only=True).all()
    assert counts == [5]
