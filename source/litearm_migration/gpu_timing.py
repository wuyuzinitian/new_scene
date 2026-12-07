"""Remove optional device-wide timing barriers, not result synchronization."""
from contextlib import contextmanager
import os


def enabled():
    return os.environ.get('LITEARM_NO_CUDA_TIMING_SYNC', '0') == '1'


def timing_objects(solver):
    wrapper = solver.solver
    return [item for item in (solver, wrapper, *wrapper.optimizers)
            if hasattr(item, 'sync_cuda_time')]


def disable_solver_timing(solver):
    if enabled():
        for item in timing_objects(solver):
            item.sync_cuda_time = False


@contextmanager
def trajectory_timing_scope(solver):
    previous = [(item, item.sync_cuda_time) for item in timing_objects(solver)] if enabled() else []
    try:
        for item, _ in previous:
            item.sync_cuda_time = False
        yield
    finally:
        for item, value in previous:
            item.sync_cuda_time = value
