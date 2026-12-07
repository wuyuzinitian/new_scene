"""Cheap analytic endpoint screening before the per-parcel score truncation."""
import numpy as np

from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch


def reachable_candidate_ids(candidates, reference, solver=None):
    positions, orientations, spans = [], [], []
    for candidate in candidates:
        start = len(positions)
        for quaternion in candidate.orientations_wxyz:
            positions.extend((candidate.pregrasp_m, candidate.tcp_contact_m))
            orientations.extend((quaternion, quaternion))
        spans.append((candidate.source_index, start, len(positions)))
    if not positions:
        return set()
    if solver is None:
        reachable = inverse_suction_batch(np.asarray(positions), np.asarray(orientations),
                                         reference, return_reachability=True)
    else:
        reachable = [bool(len(solutions)) for solutions in
                     solver(np.asarray(positions), np.asarray(orientations), reference)]
    if len(reachable) != len(positions):
        raise ValueError("Analytic IK returned an incomplete endpoint batch")
    # Both endpoints must be reachable at the same axial roll. This is not
    # path feasibility; continuous-branch and collision checks still follow.
    return {index for index, start, end in spans
            if any(reachable[j] and reachable[j + 1]
                   for j in range(start, end, 2))}


def admitted_candidate_ids(ordered_candidates, pair_records, limit=5):
    admitted = []
    for candidate in ordered_candidates:
        if any(pair_records.get((candidate.source_index, roll), {}).get("success", False)
               for roll in range(len(candidate.orientations_wxyz))):
            admitted.append(candidate.source_index)
            if len(admitted) >= limit:
                break
    return set(admitted)


def group_by_execution_target(ordered_candidates, associate):
    """Partition collision batches by the obstacle actually exempted at contact."""
    groups = {}
    for candidate in ordered_candidates:
        target, _ = associate(candidate)
        if target is not None:
            groups.setdefault(target, []).append(candidate)
    return groups
