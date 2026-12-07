"""Optional fixed-shape graph for the unloaded approach optimizer only."""
from contextlib import contextmanager
import os

import numpy as np


BATCH_SIZE = 5


def graph_batch_size():
    return 8 if os.environ.get('LITEARM_WIDE_APPROACH_GRAPH') == '1' else BATCH_SIZE


def enabled():
    return os.environ.get('LITEARM_APPROACH_GRAPH', '0') == '1'


def pad_goals(goals, active):
    size = graph_batch_size()
    if not active or not 0 < len(goals) < size:
        return goals
    return np.concatenate([goals, np.repeat(goals[-1:], size-len(goals), axis=0)])


def binding(planner, size):
    capacity = graph_batch_size()
    if not enabled() or not 0 < size <= capacity:
        return None
    raw = planner.motion_gen
    checker = raw.world_collision
    if any(name for group in (getattr(checker, '_env_mesh_names', None) or ()) for name in group):
        return None
    if getattr(planner, '_attached_payload_box', None) is not None:
        return None
    kin = raw.kinematics.kinematics_config
    tensors = (*checker._cube_tensor_list, kin.fixed_transforms, kin.link_spheres)
    tensor_binding = tuple((tensor.data_ptr(), tuple(tensor.shape)) for tensor in tensors)
    return (capacity, tensor_binding)


@contextmanager
def optimizer_scope(solver, graph_binding):
    if graph_binding is None:
        yield
        return
    optimizer = solver.solver.newton_optimizer
    previous = optimizer.use_cuda_graph
    if (getattr(optimizer, '_litearm_approach_graph_binding', None) != graph_binding
            or optimizer.cu_opt_graph is None):
        optimizer.cu_opt_init = False
        optimizer._litearm_approach_graph_binding = graph_binding
    optimizer.use_cuda_graph = True
    try:
        yield
    finally:
        optimizer.use_cuda_graph = previous


def warm(snapshot):
    if not enabled() or snapshot.cycle_dir.name != 'startup_next_pick_geometry':
        return
    from isaaclab_pipeline.grasp_batch_approach import batch_joint_trajopt

    planner = snapshot.planner
    if binding(planner, 1) is not None:
        start = np.asarray(snapshot.q())
        # Results are discarded; the actual request always supplies fresh goals.
        for _ in range(2):
            batch_joint_trajopt(planner, planner.joint_names, start, [start])
