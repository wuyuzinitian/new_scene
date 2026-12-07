from types import SimpleNamespace

import numpy as np

from litearm_migration import cylinder_refinement as geometry


def fixture():
    balls = np.array([[[.9, .9, 0., .1]], [[.99, 0., 0., .1]], [[2., 2., 0., .1]]])
    sizes = np.array([[2., 2., 4.]])
    poses = np.array([[0., 0., 0., 1., 0., 0., 0.]])
    known = {'roller': (np.zeros(3), np.eye(3), sizes[0].copy())}
    return balls, sizes, poses, known


def test_only_non_touching_samples_inside_the_proxy_are_candidates():
    balls, sizes, poses, known = fixture()
    args = (balls, ['roller'], sizes, poses, [True])
    assert geometry.candidate_groups(*args, set(), known) == {('roller',): [0]}
    assert geometry.candidate_groups(*args, {'roller'}, known) == {}
    poses[0, 0] = .001
    assert geometry.candidate_groups(*args, set(), known) == {}


def test_other_constraints_are_rechecked_and_world_is_restored(monkeypatch):
    balls, sizes, poses, known = fixture()
    monkeypatch.setenv('LITEARM_EXACT_LOADED_CYLINDERS', '1')
    monkeypatch.setattr(geometry, 'cylinders', lambda: known)
    changed = []
    planner = SimpleNamespace(set_obstacle_states=lambda x: changed.extend(x),
                              check_states=lambda names, rows: [False])
    valid = np.array([False, False, True])
    args = (planner, ['q'], np.arange(3)[:, None], balls, valid, ['roller'],
            sizes, poses, [True], set())
    assert geometry.retry(*args) == 0
    assert valid.tolist() == [False, False, True]
    assert changed == [('roller', False), ('roller', True)]
    planner.check_states = lambda names, rows: [True]
    assert geometry.retry(*args) == 1
    assert valid.tolist() == [True, False, True]
