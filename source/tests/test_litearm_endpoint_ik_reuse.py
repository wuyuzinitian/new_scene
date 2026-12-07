import numpy as np

from litearm_migration.endpoint_ik_reuse import selection_scope, solve_pairs, store


def test_reuse_permuted_complete_batch_without_persisting_between_selections(monkeypatch):
    monkeypatch.setenv('LITEARM_REUSE_ENDPOINT_IK', '1')
    poses = np.eye(3)[:2]
    quaternions = np.tile([1., 0., 0., 0.], (2, 1))
    reference = np.ones(7)
    result = dict(success=np.ones((2, 8), bool), joints=np.ones((2, 8, 7)))
    result['joints'][1] *= 2
    fallback = lambda *args: 'computed'
    with selection_scope():
        store(poses, quaternions, reference, result)
        matched = solve_pairs(fallback, poses[::-1], quaternions, reference)
        assert np.all(np.asarray(matched[0]) == 2)
        assert np.all(np.asarray(matched[1]) == 1)
        matched[1][0][0] = 42
        assert solve_pairs(fallback, poses, quaternions, reference)[0][0][0] == 1
        assert solve_pairs(fallback, poses, quaternions, -reference) == 'computed'
    assert solve_pairs(fallback, poses, quaternions, reference) == 'computed'


def test_incomplete_seeds_force_original_solve(monkeypatch):
    monkeypatch.setenv('LITEARM_REUSE_ENDPOINT_IK', '1')
    poses = np.eye(3)[:2]
    quaternions = np.tile([1., 0., 0., 0.], (2, 1))
    reference = np.zeros(7)
    result = dict(success=np.ones((2, 8), bool), joints=np.zeros((2, 8, 7)))
    result['success'][0, 0] = False
    with selection_scope():
        store(poses, quaternions, reference, result)
        assert solve_pairs(lambda *args: 'computed', poses, quaternions, reference) == 'computed'
