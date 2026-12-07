"""Compute fixture retreat geometry only for rejected original contacts."""

import numpy as np


def batched_fixture_clearance(boxes, rotation_matrix):
    """Prepack the unchanged world boxes once for all retreat distances."""
    by_name = {box['name']: box for box in boxes}
    names = list(by_name)
    centers = np.asarray([by_name[name]['center'] for name in names], dtype=float)
    rotations = np.asarray([rotation_matrix(by_name[name]['quaternion_wxyz']) for name in names])
    half_sizes = np.asarray([by_name[name]['dimensions'] for name in names], dtype=float) / 2

    def clearance(points):
        local = (points[None, :, :] - centers[:, None, :]) @ rotations
        excess = np.abs(local) - half_sizes[:, None, :]
        distance = np.linalg.norm(np.maximum(excess, 0.), axis=-1) + np.minimum(excess.max(axis=-1), 0.)
        minima = distance.min(axis=1)
        index = int(np.argmin(minima))
        return float(minima[index]), names[index]

    return clearance


def prepare_rejected(runner, candidates, pairs, compute):
    context = getattr(runner, 'lazy_fixture_supports', None)
    if context is None:
        return
    from isaaclab_pipeline.grasp_candidate_budget import parallel_candidate_checks

    static, parcels, clearance = context
    cache = runner.lazy_fixture_results
    rejected = [c for c in candidates if c.insertion_backoff_m == 0.
                and not pairs.get((c.source_index, 0), {}).get('success')]

    def prepare(candidate):
        name = candidate.target_name
        supports = static + [box for box in parcels if box['name'] != name]
        result, _ = compute(runner.task, candidate.pose, runner.target_contexts[name]['points'],
                            supports, maximum_backoff_m=clearance)
        return candidate.source_index, result

    cache.update(parallel_candidate_checks(
        [c for c in rejected if c.source_index not in cache], prepare))
    for candidate in rejected:
        candidate.fixture_backoff = cache[candidate.source_index]
