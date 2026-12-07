"""Reject common invalid starts before checking their complete curves."""
import os
import time

import numpy as np


def full_curve_mask(check_paths, raw, adapter, names, curves, released):
    if os.environ.get('LITEARM_APPROACH_PREFIX_REJECT', '0') != '1' or released is None:
        return check_paths(raw, names, curves, cancel=getattr(adapter, 'check_cancel', None))
    cancel = getattr(adapter, 'check_cancel', None)
    # Use the identical collision predicate, with the released object still in the world.
    if curves and all(len(path) and np.array_equal(path[0], curves[0][0]) for path in curves):
        if not check_paths(raw, names, [curves[0][:1]], cancel=cancel)[0]:
            return np.zeros(len(curves), dtype=bool)
    return check_paths(raw, names, curves, cancel=cancel)


def record(raw, stage, started, paths):
    profile = getattr(raw, '_litearm_curve_profile', None)
    if profile is not None:
        profile.append(dict(stage=stage, wall_s=time.perf_counter()-started,
                            paths=len(paths), samples=sum(map(len, paths))))


def release_egress_queries(sample, rotation, rises, position, attitude, up):
    directions = [-rotation(attitude)[:, 2], up]
    if float(directions[0] @ up) > .995:
        directions = directions[1:]
    lines, heights = [], []
    for rise in rises:
        for direction in directions:
            p, q, _ = sample(position, attitude, position + rise * direction, attitude, .005)
            lines.append((np.asarray(p), np.asarray(q)))
            heights.append(rise)
    return lines, heights


def solve_egress(solve, lines, reference):
    """Solve pose samples in original order, then split by trajectory."""
    if not lines:
        return []
    if os.environ.get('LITEARM_BATCH_RELEASE_EGRESS', '0') != '1':
        return [solve(p, q, reference) for p, q in lines]
    lengths = [len(p) for p, _ in lines]
    positions = np.concatenate([p for p, _ in lines])
    attitudes = np.concatenate([q for _, q in lines])
    groups = None
    if os.environ.get('LITEARM_DEDUP_RELEASE_EGRESS', '0') == '1':
        groups = unique_pose_solutions(solve, positions, attitudes, reference)
    if groups is None:
        groups = solve(positions, attitudes, reference)
    if len(groups) != sum(lengths):
        raise RuntimeError('Incomplete release egress IK batch')
    offsets = np.r_[0, np.cumsum(lengths)]
    return [groups[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


def unique_pose_solutions(solve, positions, attitudes, reference):
    # LiteArmBatchIK transfers the position to float32. Keep input quaternion
    # bytes exact, since its conversion to a rotation matrix occurs first.
    seen, first, restore = {}, [], []
    for i, (position, quaternion) in enumerate(zip(
            np.ascontiguousarray(positions, dtype='<f4'),
            np.ascontiguousarray(attitudes, dtype='<f8'))):
        key = (position.tobytes(), quaternion.tobytes())
        if key not in seen:
            seen[key] = len(first)
            first.append(i)
        restore.append(seen[key])
    if len(first) == len(positions):
        return None
    groups = solve(positions[first], attitudes[first], reference)
    if len(groups) != len(first):
        raise RuntimeError('Incomplete unique release egress IK batch')
    if any(not len(group) for group in groups):
        # No solutions from one seed bank does not establish infeasibility.
        return None
    return [groups[i] for i in restore]
