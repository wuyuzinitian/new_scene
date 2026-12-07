"""Batch insertion-depth IK without changing ordered contact validation."""
import os

import numpy as np


def depth_solutions(planner, names, reference, quaternion, pose, contact, depth_limit, depths):
    requests = []
    for depth in depths:
        if depth >= depth_limit:
            break
        shifted = pose.copy()
        shifted[:3, 3] = contact - depth * pose[:3, 2]
        requests.append((depth, shifted))
    if not requests:
        return
    if os.environ.get('LITEARM_BATCH_INSERTION_IK', '0') == '1':
        groups = planner.analytic_batch_goal_candidates(
            names, reference, [shifted[:3, 3] for _, shifted in requests],
            [quaternion] * len(requests))
        if len(groups) != len(requests):
            raise RuntimeError('Incomplete insertion-depth IK batch')
        for (depth, shifted), group in zip(requests, groups):
            yield depth, shifted, [np.asarray(row['joint_positions'], dtype=float) for row in group]
    else:
        for depth, shifted in requests:
            group = planner.analytic_goal_candidates(names, reference, shifted[:3, 3], quaternion)
            yield depth, shifted, [np.asarray(row['joint_positions'], dtype=float) for row in group]
