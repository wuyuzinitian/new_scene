import numpy as np

from litearm_migration import fixed_mount


def test_identical_geometry_reuses_mask_but_still_queries_obstacles(monkeypatch):
    calls, masks = [], []
    original = fixed_mount.fixed_center_mask
    def counted(values, centers):
        masks.append(1)
        return original(values, centers)
    monkeypatch.setattr(fixed_mount, 'fixed_center_mask', counted)
    def query(values, obstacle):
        calls.append(obstacle)
        return values.copy()
    cached = fixed_mount.cached_fixed_world_query(query, np.zeros((1, 3)))
    spheres = np.array([[0., 0., 0., .1], [1., 0., 0., .2]])
    assert cached(spheres, 'a')[0, 3] == -1.
    assert cached(spheres.copy(), 'b')[1, 3] == .2
    spheres[1, 3] = .3
    assert cached(spheres, 'c')[1, 3] == .3
    assert len(masks) == 1
    spheres[0, 0] = .5
    assert cached(spheres, 'd')[0, 3] == .1
    assert len(masks) == 2
    assert calls == ['a', 'b', 'c', 'd']
    assert spheres[0, 3] == .1
