"""Reject fixed-goal paths early, but certify all original samples before acceptance."""
import numpy as np


def check_options(planner, names, paths, *, witness_only=False):
    from .release_batch import enabled
    if not enabled():
        return np.asarray(planner.check_states(names, np.concatenate(paths)), dtype=bool)
    probes = [np.unique([0, len(path)-1, len(path)//4, len(path)//2, 3*len(path)//4])
              for path in paths]
    observed = np.asarray(planner.check_states(names, np.concatenate(
        [path[index] for path, index in zip(paths, probes)])), dtype=bool)
    if len(observed) != sum(map(len, probes)):
        raise RuntimeError('Incomplete fixed-goal witness collision batch')
    masks, pending = [], []
    offset = 0
    for owner, (path, indices) in enumerate(zip(paths, probes)):
        values = observed[offset:offset+len(indices)]
        offset += len(indices)
        # This mask is consumed only by all()/first failure in the source caller.
        # On rejected paths unchecked entries are not clearance certificates.
        mask = np.ones(len(path), dtype=bool)
        mask[indices] = values
        masks.append(mask)
        if values.all():
            rest = np.setdiff1d(np.arange(len(path)), indices, assume_unique=True)
            if len(rest):
                pending.append((owner, rest))
    if pending and not witness_only:
        remaining = np.asarray(planner.check_states(names, np.concatenate(
            [paths[owner][indices] for owner, indices in pending])), dtype=bool)
        if len(remaining) != sum(len(indices) for _, indices in pending):
            raise RuntimeError('Incomplete fixed-goal remaining collision batch')
        offset = 0
        for owner, indices in pending:
            masks[owner][indices] = remaining[offset:offset+len(indices)]
            offset += len(indices)
    return np.concatenate(masks)
