"""Exact state memoization within one immutable candidate search."""
from contextlib import contextmanager
import os
import numpy as np


@contextmanager
def collision_cache_scope(planner):
    previous=getattr(planner,'_grasp_state_cache',None)
    cache=dict(worlds={},queries=0,hits=0,misses=0)
    planner._grasp_state_cache=cache if os.environ.get('GRASP_EXACT_COLLISION_CACHE','1')=='1' else None
    try:yield cache
    finally:planner._grasp_state_cache=previous


def state_checker(planner,names):
    cache=getattr(planner,'_grasp_state_cache',None)
    key_fn=getattr(planner,'_collision_proof_key',None)
    if cache is None or not callable(key_fn):return lambda q:planner.check_states(names,q)
    refiner=getattr(planner,'grasp_pad_refiner',None)
    policy=dict(kind='grasp_exact_state_v1',refiner_id=id(refiner))
    if refiner is not None:
        policy.update(target=refiner.target,scene_targets=refiner.scene_targets,
            minimum_gap_m=refiner.minimum_gap_m,neighbor_gap_m=refiner.neighbor_gap_m,
            refine_neighbors=refiner.refine_neighbors)
    key=key_fn(names,np.empty((0,len(names))),policy)
    if key is None:return lambda q:planner.check_states(names,q)
    memo=cache['worlds'].setdefault(key,{})

    def check(positions):
        rows=np.ascontiguousarray(positions,dtype=np.float64)
        keys=[row.tobytes() for row in rows]
        missing={}
        for i,k in enumerate(keys):
            if k not in memo:missing.setdefault(k,i)
        cache['queries']+=len(rows)
        cache['hits']+=len(rows)-len(missing)
        cache['misses']+=len(missing)
        if missing:
            values=np.asarray(planner.check_states(names,rows[list(missing.values())]),dtype=bool)
            if values.shape!=(len(missing),):raise RuntimeError('Incomplete cached collision batch')
            memo.update(zip(missing,values.tolist()))
        return [memo[k] for k in keys]
    return check
