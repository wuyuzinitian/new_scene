"""Preserve the first failing state while avoiding work after a rejected prefix."""
import os

import numpy as np


def approach_proof_batches(owners, *, exhaustive):
    first_size = 2 if not exhaustive and os.environ.get('LITEARM_SMALL_FIRST_APPROACH_PROOF') == '1' else 8
    if len(owners):
        yield owners[:first_size]
    for offset in range(first_size, len(owners), 8):
        yield owners[offset:offset+8]


def first_valid_batches(check, lift, drops):
    """Avoid preparing curves that follow an already accepted candidate."""
    reports = []
    offset = 0
    while offset < len(drops):
        end = min(len(drops), 1 if offset == 0 else offset + 4)
        batch = check(lift, drops[offset:end])
        if not batch or len(batch) > end - offset:
            raise RuntimeError('Invalid loaded curve result count')
        reports.extend(batch)
        if batch[-1]['passed']:
            break
        if len(batch) != end - offset:
            raise RuntimeError('Incomplete loaded curve results')
        offset = end
    return reports


def check(planner, names, positions, allow_start_state_collision=False,
          allow_start_world_collision_escape=False):
    if (os.environ.get('LITEARM_ORDERED_PATH_CHECK', '1') != '1'
            or getattr(planner, '_attached_payload_box', None) is None
            or allow_start_state_collision or allow_start_world_collision_escape
            or len(positions) <= 8):
        return planner.check_states(names, positions)
    # The source caller exits at the first failure. Later entries on a rejected
    # path are not certificates; a successful path must visit every entry.
    valid = np.ones(len(positions), dtype=bool)
    for start in range(0, len(positions), 8):
        batch = positions[start:start+8]
        observed = np.asarray(planner.check_states(names, batch), dtype=bool)
        if observed.shape != (len(batch),):
            raise RuntimeError('Incomplete ordered path collision result')
        valid[start:start+len(batch)] = observed
        if not observed.all():
            break
    return valid
