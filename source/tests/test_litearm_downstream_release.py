import numpy as np

from litearm_migration import workspace


def test_fixed_release_preserved_and_grid_extends_downstream(monkeypatch):
    monkeypatch.setattr(workspace, 'belt_frame', lambda: np.eye(4))
    monkeypatch.setattr(workspace, 'belt_geometry', lambda name: (np.eye(4), np.array([1.2, .3, .01])))
    args = ([.1, .1, .1], [.05, .05, .05], .65, .3)
    fixed = workspace.placement_centers(*args, search_mode='fixed')
    original = workspace.release_centers_world(*args)
    grid = workspace.placement_centers(*args, search_mode='grid')
    assert np.array_equal(fixed, original)
    assert max(p[0] for p in fixed) == .42
    assert max(p[0] for p in grid) == .90
    assert all(workspace.release_center_is_safe(p, args[0], args[1], .65, .3) for p in grid)
