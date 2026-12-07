from types import SimpleNamespace

import numpy as np
import pytest

from litearm_migration.approach_curves import (
    full_curve_mask, release_egress_queries, solve_egress,
)


def test_egress_queries_keep_original_order_and_sampling():
    def sample(p, q, goal, same, spacing):
        assert spacing == .005 and same is q
        return [p, goal], [q, q], None

    p, q, up = np.zeros(3), np.array([1., 0., 0., 0.]), np.eye(3)[2]
    lines, rises = release_egress_queries(sample, lambda _: np.eye(3), [.04, .08], p, q, up)
    assert rises == [.04, .04, .08, .08]
    np.testing.assert_array_equal([poses[-1, -1] for poses, _ in lines], [-.04, .04, -.08, .08])
    _, rises = release_egress_queries(sample, lambda _: -np.eye(3), [.04, .08], p, q, up)
    assert rises == [.04, .08]


def test_rejected_shared_start_trims_full_world_work(monkeypatch):
    monkeypatch.setenv('LITEARM_APPROACH_PREFIX_REJECT', '1')
    curves = [np.array([[0., 0.], [1., 0.]]), np.array([[0., 0.], [2., 0.]])]
    sampled = []
    cancel = object()

    def check(raw, names, paths, *, cancel):
        sampled.append(([len(p) for p in paths], cancel))
        return np.array([np.all(p[:, 0] > 0.) for p in paths])

    result = full_curve_mask(check, None, SimpleNamespace(check_cancel=cancel), (),
                             curves, 'released')
    assert sampled == [([1], cancel)]
    assert not result.any()


def test_valid_or_different_starts_still_check_full_curves(monkeypatch):
    monkeypatch.setenv('LITEARM_APPROACH_PREFIX_REJECT', '1')
    curves = [np.array([[1.], [0.]]), np.array([[1.], [2.]])]
    sampled = []

    def check(raw, names, paths, **kwargs):
        sampled.append([len(p) for p in paths])
        return np.array([np.all(p > 0.) for p in paths])

    def run(released):
        return full_curve_mask(check, None, SimpleNamespace(), (), curves, released).tolist()

    assert run('released') == [False, True]
    assert sampled == [[1], [2, 2]]
    sampled.clear()
    assert run(None) == [False, True]
    assert sampled == [[2, 2]]
    sampled.clear()
    curves[1][0] = 3
    assert run('released') == [False, True]
    assert sampled == [[2, 2]]


def test_egress_batch_preserves_every_sample_and_line_boundary(monkeypatch):
    reference = np.arange(7)
    lines = [(np.full((n, 3), j), np.full((n, 4), 10+j))
             for j, n in enumerate([3, 1, 2])]
    batches = []

    def solve(p, q, reference_arg):
        assert reference_arg is reference
        batches.append(len(p))
        return list(zip(p[:, 0], q[:, 0]))

    monkeypatch.delenv('LITEARM_BATCH_RELEASE_EGRESS', raising=False)
    eager = solve_egress(solve, lines, reference)
    assert batches == [3, 1, 2]
    batches.clear()
    monkeypatch.setenv('LITEARM_BATCH_RELEASE_EGRESS', '1')
    assert solve_egress(solve, lines, reference) == eager
    assert batches == [6]
    with pytest.raises(RuntimeError, match='Incomplete'):
        solve_egress(lambda *args: [], lines, reference)


def test_egress_dedup_keeps_attitude_and_retries_full_batch_for_missing_ik(monkeypatch):
    monkeypatch.setenv('LITEARM_BATCH_RELEASE_EGRESS', '1')
    monkeypatch.setenv('LITEARM_DEDUP_RELEASE_EGRESS', '1')
    position = np.array([[.3, 0., 0.], [.3+1e-11, 0., 0.]])
    attitude = np.array([[1., 0., 0., 0.], [1., 0., 0., 0.]])
    altered_attitude = attitude[1:].copy()
    altered_attitude[0, 1] = 1e-8
    lines = [(position, attitude), (position[1:], altered_attitude)]
    calls = []

    def solve(p, q, seed):
        calls.append(len(p))
        return [[int(i)] for i in (q[:, 1] > 0.)]

    assert solve_egress(solve, lines, np.zeros(7)) == [[[0], [0]], [[1]]]
    assert calls == [2]
    calls.clear()

    def negative_first(p, q, seed):
        calls.append(len(p))
        return [[]] * len(p) if len(p) == 2 else [[1]] * len(p)

    assert solve_egress(negative_first, lines, np.zeros(7)) == [[[1], [1]], [[1]]]
    assert calls == [2, 3]
