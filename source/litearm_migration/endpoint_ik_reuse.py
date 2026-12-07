"""Reuse successful kinematic proposals inside one next-pick selection."""
from contextlib import contextmanager
from contextvars import ContextVar
import os

import numpy as np


_proposals = ContextVar('litearm_endpoint_ik_proposals', default=None)


@contextmanager
def selection_scope():
    enabled = (os.environ.get('LITEARM_REUSE_ENDPOINT_IK') == '1'
               and not os.environ.get('LITEARM_IK_TRACE_DIR')
               and not os.environ.get('LITEARM_FAILED_IK_DIR'))
    token = _proposals.set({} if enabled else None)
    try:
        yield
    finally:
        _proposals.reset(token)


def keys(positions, quaternions, reference):
    positions = np.asarray(positions, dtype='<f8')
    quaternions = np.asarray(quaternions, dtype='<f8')
    # The numeric solver loads both reference paths into float32 tensors.
    reference = np.broadcast_to(np.asarray(reference, dtype='<f4'), (len(positions), 7))
    if not all(np.isfinite(x).all() for x in (positions, quaternions, reference)):
        raise ValueError('Nonfinite IK request')
    return [p.tobytes() + q.tobytes() + ref.tobytes()
            for p, q, ref in zip(positions, quaternions, reference)]


def store(positions, quaternions, reference, result):
    proposals = _proposals.get()
    if proposals is None:
        return
    for key, ok, joints in zip(keys(positions, quaternions, reference),
                               result['success'], result['joints']):
        # An incomplete seed bank could make the collision pass lose a branch.
        if len(ok) == 8 and ok.all():
            proposals.setdefault(key, joints.copy())


def solve_pairs(solve, positions, quaternions, reference):
    proposals = _proposals.get()
    if proposals is not None:
        batch = [proposals.get(key) for key in keys(positions, quaternions, reference)]
        if batch and all(row is not None for row in batch):
            return [row.tolist() for row in batch]
    return solve(positions, quaternions, reference)
