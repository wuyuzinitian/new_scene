"""Bound raw model candidates before any geometric or IK filtering."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

RAW_CANDIDATE_LIMIT = 50
CPU_CHECK_WORKERS = 10


def raw_top_candidate_indices(scores):
    scores = np.asarray(scores)
    if scores.ndim != 1:
        raise ValueError('GraspGen scores must be one-dimensional')
    finite = np.flatnonzero(np.isfinite(scores))
    return finite[np.argsort(-scores[finite], kind='stable')[:RAW_CANDIDATE_LIMIT]]


def highest_package_top_indices(scores, candidate_masks, contexts, mask_targets):
    """Use observed RGB-D height, never simulated parcel height or grasp height."""
    if not contexts:
        return None, np.empty(0,dtype=np.int64)
    heights={name:float(context['visible']['height_q95_m']) for name,context in contexts.items()}
    if not np.isfinite(list(heights.values())).all():
        raise ValueError('Observed package heights must be finite')
    name=min(heights,key=lambda key:(-heights[key],key))
    scores=np.asarray(scores)
    masks=np.asarray(candidate_masks)
    if scores.ndim!=1 or masks.shape!=scores.shape:
        raise ValueError('Per-candidate masks must match scores')
    eligible=np.flatnonzero([mask_targets.get(int(mask))==name for mask in masks])
    local_indices=raw_top_candidate_indices(scores[eligible])
    return name, eligible[local_indices]


def parallel_candidate_checks(indices, check):
    """CPU-only independent checks; never call a mutable GPU planner here."""
    indices = list(indices)
    if not indices:
        return []
    with ThreadPoolExecutor(max_workers=min(CPU_CHECK_WORKERS, len(indices)),
                            thread_name_prefix='grasp-candidate') as pool:
        # map preserves original score order, not completion order.
        return list(pool.map(check, indices))
