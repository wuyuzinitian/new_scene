import numpy as np
import pytest

from litearm_migration.insertion_ik import depth_solutions


class Planner:
    def __init__(self):
        self.calls = []

    def analytic_batch_goal_candidates(self, names, reference, xyz, attitudes):
        self.calls.append(len(xyz))
        return [[{'joint_positions': [point[2]]}] if i != .02 else []
                for point in xyz for i in [-point[2]]]

    def analytic_goal_candidates(self, names, reference, point, attitude):
        return self.analytic_batch_goal_candidates(names, reference, [point], [attitude])[0]


def requests(planner, limit=.04):
    return depth_solutions(planner, ('axis',), np.zeros(1), [1, 0, 0, 0],
                           np.eye(4), np.zeros(3), limit, [.01, .02, .03, .04, .05])


def test_one_batch_keeps_depth_order_results_and_cutoff(monkeypatch):
    eager, batch = Planner(), Planner()
    monkeypatch.delenv('LITEARM_BATCH_INSERTION_IK', raising=False)
    expected = list(requests(eager))
    monkeypatch.setenv('LITEARM_BATCH_INSERTION_IK', '1')
    got = list(requests(batch))
    assert eager.calls == [1, 1, 1]
    assert batch.calls == [3]
    assert [row[0] for row in got] == [.01, .02, .03]
    for (_, pose, solutions), (_, original, original_solutions) in zip(got, expected):
        np.testing.assert_array_equal(pose, original)
        np.testing.assert_array_equal(solutions, original_solutions)
    assert not got[1][2]


def test_eager_path_remains_lazy_and_empty_requests_do_not_solve(monkeypatch):
    monkeypatch.delenv('LITEARM_BATCH_INSERTION_IK', raising=False)
    planner = Planner()
    next(requests(planner))
    assert planner.calls == [1]
    assert list(requests(planner, limit=.01)) == []
    assert planner.calls == [1]


def test_incomplete_gpu_batch_is_rejected(monkeypatch):
    monkeypatch.setenv('LITEARM_BATCH_INSERTION_IK', '1')
    planner = Planner()
    planner.analytic_batch_goal_candidates = lambda *args: []
    with pytest.raises(RuntimeError, match='Incomplete'):
        list(requests(planner))
