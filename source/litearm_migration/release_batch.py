"""Lazy endpoint batches retain V2's release gates and candidate order."""
import numpy as np
import os
import functools
from contextvars import ContextVar

_actual_loaded = ContextVar('litearm_actual_loaded_batch', default=False)


def enabled():
    mode = os.environ.get('LITEARM_RELEASE_BATCH', 'actual')
    return mode == '1' or (mode == 'actual' and _actual_loaded.get())


def actual_scope(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        token = _actual_loaded.set(True)
        try:
            return function(*args, **kwargs)
        finally:
            _actual_loaded.reset(token)
    return wrapped


def lazy_goal_check(predicate, ranked, size=8, *, enabled=True):
    if not enabled:
        return predicate
    if predicate is None:
        return None
    batch = getattr(getattr(predicate, '__self__', None), 'tool_release_goals_clear', None)
    goals = [candidate['joint_positions'] for _, candidate in ranked]
    def key(q):
        return np.ascontiguousarray(q, dtype='<f8').tobytes()
    indices = {}
    identities = []
    for i, goal in enumerate(goals):
        identity = key(goal)
        indices.setdefault(identity, i)
        identities.append(identity)
    results = {}
    def check(goal):
        identity = key(goal)
        if identity not in results:
            start = indices[identity]
            missing = dict.fromkeys(k for k in identities[start:start+size] if k not in results)
            selected = [goals[indices[k]] for k in missing]
            values = batch(selected) if callable(batch) else [predicate(q) for q in selected]
            if len(values) != len(selected):
                raise RuntimeError('Incomplete LiteArm release goal batch')
            results.update((k, bool(value)) for k, value in zip(missing, values))
        return results[identity]
    return check
