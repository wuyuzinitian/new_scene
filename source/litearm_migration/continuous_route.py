"""Vectorized V2 branch matching with the original costs and tie order."""
import math

import numpy as np


def continuous_route(solution_sets, start_joint_positions, joint_names, joint_limits,
                     *, maximum_step_rad=.40):
    start = np.asarray(start_joint_positions, dtype=np.float64)
    count = len(joint_names)
    if start.shape != (count,):
        raise ValueError('start_joint_positions has the wrong shape')
    bounds = np.asarray([joint_limits[name] for name in joint_names])
    lower, upper = bounds[:, 0], bounds[:, 1]
    offsets = 2. * math.pi * np.arange(-2, 3)
    layers = [(0., start, [start])]
    for raw_solutions in solution_sets:
        raw = np.asarray(raw_solutions, dtype=np.float64).reshape(-1, count)
        if not len(raw):
            return None
        previous = np.asarray([row[1] for row in layers])
        angles = raw[:, None, :, None] + offsets
        feasible = (angles >= lower[None, None, :, None]) & (angles <= upper[None, None, :, None])
        distances = np.where(feasible, abs(angles - previous[None, :, :, None]), np.inf)
        best_offset = distances.argmin(axis=-1)
        choices = np.broadcast_to(angles, distances.shape)
        candidates = np.take_along_axis(choices, best_offset[..., None], axis=-1)[..., 0]
        candidates = np.where(feasible.any(axis=-1), candidates, np.clip(raw[:, None, :], lower, upper))
        delta = candidates - previous
        valid = ((candidates >= lower - 1e-9) & (candidates <= upper + 1e-9)).all(axis=-1)
        valid &= np.max(abs(delta), axis=-1) <= float(maximum_step_rad)
        margin = np.minimum(candidates - lower, upper - candidates).min(axis=-1)
        costs = (np.asarray([row[0] for row in layers])[None, :]
                 + np.sum(np.square(delta), axis=-1) + 10. * np.maximum(0., .04 - margin))
        costs = np.where(valid, costs, np.inf)
        parents = costs.argmin(axis=1)
        next_layers = []
        for index, parent in enumerate(parents):
            if not valid[index, parent]:
                continue
            candidate = candidates[index, parent]
            next_layers.append((float(costs[index, parent]), candidate,
                                [*layers[parent][2], candidate]))
        if not next_layers:
            return None
        layers = []
        for row in sorted(next_layers, key=lambda value: value[0]):
            if not any(np.max(abs(row[1] - kept[1])) <= 1e-7 for kept in layers):
                layers.append(row)
    return np.asarray(min(layers, key=lambda row: row[0])[2], dtype=np.float64)
