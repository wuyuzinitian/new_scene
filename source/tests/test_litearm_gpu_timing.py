from types import SimpleNamespace

import pytest

from litearm_migration.gpu_timing import disable_solver_timing, trajectory_timing_scope


def solver_with_flags():
    optimizer = SimpleNamespace(sync_cuda_time=True)
    return SimpleNamespace(sync_cuda_time=True, solver=SimpleNamespace(
        sync_cuda_time=None, optimizers=[optimizer])), optimizer


def test_timing_switch_is_opt_in(monkeypatch):
    monkeypatch.delenv('LITEARM_NO_CUDA_TIMING_SYNC', raising=False)
    solver, optimizer = solver_with_flags()
    disable_solver_timing(solver)
    with trajectory_timing_scope(solver):
        assert solver.sync_cuda_time and optimizer.sync_cuda_time


def test_trajectory_scope_restores_settings_even_on_failure(monkeypatch):
    monkeypatch.setenv('LITEARM_NO_CUDA_TIMING_SYNC', '1')
    solver, optimizer = solver_with_flags()
    with pytest.raises(RuntimeError), trajectory_timing_scope(solver):
        assert not solver.sync_cuda_time and not optimizer.sync_cuda_time
        assert solver.solver.sync_cuda_time is False
        raise RuntimeError('solver failure')
    assert solver.sync_cuda_time and optimizer.sync_cuda_time
    assert solver.solver.sync_cuda_time is None


def test_private_ik_solver_disables_only_timing_flags(monkeypatch):
    monkeypatch.setenv('LITEARM_NO_CUDA_TIMING_SYNC', '1')
    solver, optimizer = solver_with_flags()
    optimizer.use_cuda_graph = True
    disable_solver_timing(solver)
    assert not solver.sync_cuda_time and not optimizer.sync_cuda_time
    assert optimizer.use_cuda_graph
