from types import SimpleNamespace

import numpy as np
import pytest

from litearm_migration.approach_graph import binding, optimizer_scope, pad_goals


def test_padding_preserves_input_order_and_never_truncates(monkeypatch):
    monkeypatch.delenv('LITEARM_WIDE_APPROACH_GRAPH', raising=False)
    goals = np.arange(21).reshape(3, 7)
    padded = pad_goals(goals, True)
    assert padded.shape == (5, 7)
    np.testing.assert_array_equal(padded[:3], goals)
    np.testing.assert_array_equal(padded[3:], [goals[-1], goals[-1]])
    assert pad_goals(goals, False) is goals
    wide = np.zeros((6, 7))
    assert pad_goals(wide, True) is wide
    monkeypatch.setenv('LITEARM_WIDE_APPROACH_GRAPH', '1')
    assert pad_goals(wide, True).shape == (8, 7)
    np.testing.assert_array_equal(pad_goals(goals, True)[:3], goals)


def test_only_unloaded_cuboid_worlds_with_small_batches_use_the_graph(monkeypatch):
    tensor = SimpleNamespace(data_ptr=lambda: 123, shape=(2, 3))
    kin = SimpleNamespace(fixed_transforms=tensor, link_spheres=tensor)
    checker = SimpleNamespace(_env_mesh_names=[], _cube_tensor_list=[tensor])
    raw = SimpleNamespace(world_collision=checker,
                          kinematics=SimpleNamespace(kinematics_config=kin))
    planner = SimpleNamespace(motion_gen=raw, _attached_payload_box=None)
    monkeypatch.delenv('LITEARM_APPROACH_GRAPH', raising=False)
    assert binding(planner, 3) is None
    monkeypatch.setenv('LITEARM_APPROACH_GRAPH', '1')
    monkeypatch.delenv('LITEARM_WIDE_APPROACH_GRAPH', raising=False)
    assert binding(planner, 3) == (5, ((123, (2, 3)),) * 3)
    assert binding(planner, 6) is None
    monkeypatch.setenv('LITEARM_WIDE_APPROACH_GRAPH', '1')
    assert binding(planner, 8) == (8, ((123, (2, 3)),) * 3)
    assert binding(planner, 9) is None
    planner._attached_payload_box = {}
    assert binding(planner, 3) is None
    planner._attached_payload_box = None
    checker._env_mesh_names = [['mesh']]
    assert binding(planner, 3) is None


def test_rebind_invalidates_capture_and_restores_optimizer_flag():
    optimizer = SimpleNamespace(use_cuda_graph=False, cu_opt_graph=object(), cu_opt_init=True)
    solver = SimpleNamespace(solver=SimpleNamespace(newton_optimizer=optimizer))
    with pytest.raises(RuntimeError), optimizer_scope(solver, ('new',)):
        assert optimizer.use_cuda_graph
        assert not optimizer.cu_opt_init
        raise RuntimeError('planner failure')
    assert not optimizer.use_cuda_graph
    optimizer.cu_opt_init = True
    with optimizer_scope(solver, ('new',)):
        assert optimizer.cu_opt_init
