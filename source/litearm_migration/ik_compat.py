"""Numerical seven-axis implementations of V2's arm-specific IK interface."""
import threading
import os
import time
from itertools import count
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

from .runtime_assets import URDF, CONFIG
from .wrist_reach import WristReach

_solver = None
_lock = threading.RLock()
_trace_sequence = count()


@lru_cache(maxsize=2)
def _fk_chain(path, modified_ns, size):
    from .kinematics import LiteArmKinematics
    chain = LiteArmKinematics(path).chain
    for origin, _, axis in chain:
        origin.setflags(write=False)
        if axis is not None:
            axis.setflags(write=False)
    return tuple(chain)


@lru_cache(maxsize=2)
def _wrist_reach(path, modified_ns, size):
    return WristReach.from_chain(_fk_chain(path, modified_ns, size))


def forward_suction(joint_positions):
    q = np.asarray(joint_positions, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError('Expected seven finite LiteArm joint positions')
    stamp = URDF.stat()
    result = np.eye(4)
    for origin, index, axis in _fk_chain(str(URDF), stamp.st_mtime_ns, stamp.st_size):
        local = origin
        if index is not None:
            motion = np.eye(4)
            motion[:3, :3] = Rotation.from_rotvec(axis*q[index]).as_matrix()
            local = origin @ motion
        result = result @ local
    return result


def inverse_suction_batch(positions, quaternions, references, return_reachability=False, **kwargs):
    global _solver
    if not len(positions):
        return []
    poses = np.tile(np.eye(4), (len(positions), 1, 1))
    poses[:, :3, 3] = positions
    poses[:, :3, :3] = Rotation.from_quat(np.asarray(quaternions)[:, [1, 2, 3, 0]]).as_matrix()
    references = np.asarray(references)
    if references.shape not in ((7,), (len(poses), 7)):
        raise ValueError('Expected (7,) or (N,7) reference positions')
    if not np.isfinite(references).all():
        raise ValueError('Nonfinite IK request')
    trace = os.environ.get('LITEARM_IK_TRACE_DIR')
    diagnostic = os.environ.get('LITEARM_FAILED_IK_DIR')
    if (return_reachability and not trace and not diagnostic
            and os.environ.get('LITEARM_REJECT_UNREACHABLE_WRISTS') == '1'):
        from .native_ik import POSITION_THRESHOLD_M, ROTATION_THRESHOLD_RAD
        stamp = URDF.stat()
        reach = _wrist_reach(str(URDF), stamp.st_mtime_ns, stamp.st_size)
        if reach.excludes_batch(poses, position_tolerance_m=POSITION_THRESHOLD_M,
                                rotation_tolerance_rad=ROTATION_THRESHOLD_RAD):
            return [False] * len(poses)
    with _lock:
        if _solver is None:
            from .native_ik import LiteArmBatchIK
            # Match Piper's analytical proposal stage: solve kinematics here,
            # then retain the original full endpoint/path collision screening.
            _solver = LiteArmBatchIK(CONFIG, collision_checks=False,
                use_cuda_graph=os.environ.get('LITEARM_IK_CUDA_GRAPH', '1') == '1',
                kinematic_batch_size=int(os.environ.get('LITEARM_IK_BATCH_SIZE', '32')))
        started = time.perf_counter()
        result = _solver.solve(poses, references, return_seeds=8)
        solve_s = time.perf_counter() - started
        if trace:
            destination = Path(trace)
            destination.mkdir(parents=True, exist_ok=True)
            np.savez(destination / f'ik_{os.getpid()}_{next(_trace_sequence):06d}.npz',
                     poses=poses, references=references, solve_s=solve_s,
                     reachability_only=return_reachability, **result)
        flags = result['success'].any(axis=1).tolist()
        if not return_reachability:
            return [q[ok].tolist() for ok, q in zip(result['success'], result['joints'])]
        from .endpoint_ik_reuse import store
        store(positions, quaternions, references, result)
    if diagnostic and not any(flags):
        destination = Path(diagnostic)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination / f'failed_{len(list(destination.glob("failed_*.npz"))):03d}.npz',
                            poses=poses, references=references, **result)
    return flags


def inverse_suction(position, quaternion, reference):
    return inverse_suction_batch([position], [quaternion], reference)[0]


def solver_metadata():
    return dict(solver='litearm_curobo_numerical_7dof', analytical=False, dof=7,
                cuda_graph=os.environ.get('LITEARM_IK_CUDA_GRAPH', '1') == '1')
