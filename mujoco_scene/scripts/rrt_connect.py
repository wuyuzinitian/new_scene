"""Bidirectional RRT-Connect in joint space.

The collision oracle is supplied by the caller as ``feasible_batch(q)``:
it receives an ``(N, dof)`` float array and returns ``(N,)`` booleans.  The
planner never assumes a particular collision backend, which lets the cuRobo
planner reuse the same GPU sphere/self-collision check used by its PRM graph.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class RRTConnectResult:
    success: bool
    status: str
    path: np.ndarray | None = None
    goal: np.ndarray | None = None
    tree_sizes: tuple[int, int] = (0, 0)
    iterations: int = 0
    path_length: float = 0.0
    wall_s: float = 0.0
    diagnostics: dict = field(default_factory=dict)


class _Tree:
    def __init__(self, root: np.ndarray):
        self.nodes = [np.asarray(root, dtype=np.float64).copy()]
        self.parents = [-1]

    def append(self, node: np.ndarray, parent: int) -> int:
        self.nodes.append(np.asarray(node, dtype=np.float64).copy())
        self.parents.append(int(parent))
        return len(self.nodes) - 1

    def nearest(self, target: np.ndarray) -> int:
        diffs = np.asarray(self.nodes) - target[None, :]
        return int(np.argmin(np.einsum('ij,ij->i', diffs, diffs)))

    def path_to(self, index: int) -> list[np.ndarray]:
        path = []
        while index >= 0:
            path.append(self.nodes[index])
            index = self.parents[index]
        return path[::-1]


def _edge_free(feasible_batch, start, end, resolution):
    span = float(np.max(np.abs(end - start)))
    count = max(2, int(np.ceil(span / resolution)) + 1)
    samples = start[None, :] + np.linspace(0.0, 1.0, count)[:, None] * (end - start)[None, :]
    return bool(feasible_batch(samples).all())


def _extend(tree, target, *, step_size, edge_resolution, feasible_batch):
    parent = tree.nearest(target)
    node = tree.nodes[parent]
    delta = target - node
    distance = float(np.linalg.norm(delta))
    if distance <= 1e-9:
        return parent, True
    reached = distance <= step_size
    new_node = target.copy() if reached else node + (delta / distance) * step_size
    if not _edge_free(feasible_batch, node, new_node, edge_resolution):
        return None, False
    return tree.append(new_node, parent), reached


def _connect(tree, target, *, step_size, edge_resolution, feasible_batch, max_steps):
    last = None
    for _ in range(max_steps):
        index, reached = _extend(
            tree,
            target,
            step_size=step_size,
            edge_resolution=edge_resolution,
            feasible_batch=feasible_batch,
        )
        if index is None:
            return last, False
        last = index
        if reached:
            return index, True
    return last, False


def _join_trees(tree_a, index_a, tree_b, index_b):
    path_a = tree_a.path_to(index_a)
    path_b = tree_b.path_to(index_b)
    return np.asarray(path_a + path_b[-2::-1], dtype=np.float64)


def _prune_duplicates(path):
    keep = [path[0]]
    for node in path[1:]:
        if float(np.linalg.norm(node - keep[-1])) > 1e-9:
            keep.append(node)
    return np.asarray(keep, dtype=np.float64)


def _greedy_shortcut(path, feasible_batch, resolution):
    """Replace each segment with the farthest collision-free jump."""
    result = [path[0]]
    index = 0
    last = len(path) - 1
    while index < last:
        candidate = last
        while candidate > index + 1:
            if _edge_free(feasible_batch, path[index], path[candidate], resolution):
                break
            candidate -= 1
        if candidate == index + 1 and not _edge_free(
                feasible_batch, path[index], path[candidate], resolution):
            return None
        result.append(path[candidate])
        index = candidate
    return np.asarray(result, dtype=np.float64)


def _random_shortcut(path, feasible_batch, resolution, iterations, rng):
    result = path
    for _ in range(iterations):
        if len(result) <= 2:
            break
        first, second = np.sort(rng.choice(len(result), 2, replace=False))
        if second <= first + 1:
            continue
        if _edge_free(feasible_batch, result[first], result[second], resolution):
            result = np.vstack((result[: first + 1], result[second:]))
    return result


def _densify(path, resolution):
    samples = [path[0]]
    for start, end in zip(path[:-1], path[1:]):
        count = max(1, int(np.ceil(float(np.max(np.abs(end - start))) / resolution)))
        for index in range(1, count + 1):
            samples.append(start + (end - start) * (index / count))
    return np.asarray(samples, dtype=np.float64)


def plan_rrt_connect(
    feasible_batch,
    start,
    goals,
    lower,
    upper,
    *,
    max_iterations=5000,
    max_connect_steps=200,
    step_size=0.25,
    edge_resolution=0.05,
    goal_bias=0.05,
    shortcut_iterations=150,
    densify_resolution=0.02,
    timeout=5.0,
    seed=0,
):
    """Plan a collision-free joint-space path with bidirectional RRT-Connect.

    ``goals`` is an iterable of candidate goal configurations (e.g. IK
    branches); the first reachable one is returned.  Sampling is uniform
    inside ``[lower, upper]``.
    """
    began = time.perf_counter()
    lower = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper = np.asarray(upper, dtype=np.float64).reshape(-1)
    start = np.asarray(start, dtype=np.float64).reshape(-1)
    goals = [np.asarray(goal, dtype=np.float64).reshape(-1) for goal in goals]
    if not goals:
        return RRTConnectResult(False, 'NO_GOAL_CANDIDATES')

    start_mask = feasible_batch(start[None, :])
    if not bool(start_mask[0]):
        return RRTConnectResult(False, 'START_IN_COLLISION')

    status = 'NO_PATH'
    last_tree_sizes = (0, 0)
    last_iterations = 0
    for goal_index, goal in enumerate(goals):
        if time.perf_counter() - began > timeout:
            status = 'TIMEOUT'
            break
        if bool(np.any(goal < lower - 1e-9) or np.any(goal > upper + 1e-9)):
            status = 'GOAL_OUT_OF_BOUNDS'
            continue
        goal_mask = feasible_batch(goal[None, :])
        if not bool(goal_mask[0]):
            status = 'GOAL_IN_COLLISION'
            continue

        rng = np.random.default_rng(int(seed) + goal_index)
        start_tree = _Tree(start)
        goal_tree = _Tree(goal)
        trees = (start_tree, goal_tree)
        iterations = 0
        last_tree_sizes = (len(start_tree.nodes), len(goal_tree.nodes))
        while iterations < max_iterations:
            iterations += 1
            if time.perf_counter() - began > timeout:
                status = 'TIMEOUT'
                break
            if rng.random() < goal_bias:
                sample = goal.copy()
            else:
                sample = rng.uniform(lower, upper)

            index_a, _ = _extend(
                trees[0],
                sample,
                step_size=step_size,
                edge_resolution=edge_resolution,
                feasible_batch=feasible_batch,
            )
            if index_a is not None:
                index_b, reached = _connect(
                    trees[1],
                    trees[0].nodes[index_a],
                    step_size=step_size,
                    edge_resolution=edge_resolution,
                    feasible_batch=feasible_batch,
                    max_steps=max_connect_steps,
                )
                if reached:
                    start_tree_is_a = trees[0] is start_tree
                    if start_tree_is_a:
                        joined = _join_trees(start_tree, index_a, goal_tree, index_b)
                    else:
                        joined = _join_trees(start_tree, index_b, goal_tree, index_a)
                    joined = _prune_duplicates(joined)
                    path = _greedy_shortcut(joined, feasible_batch, edge_resolution)
                    if path is None:
                        path = joined
                    path = _random_shortcut(
                        path, feasible_batch, edge_resolution, shortcut_iterations, rng)
                    dense = _densify(path, densify_resolution)
                    length = float(np.sum(np.linalg.norm(np.diff(dense, axis=0), axis=1)))
                    return RRTConnectResult(
                        True,
                        'RRT_CONNECT',
                        path=dense,
                        goal=goal,
                        tree_sizes=(len(start_tree.nodes), len(goal_tree.nodes)),
                        iterations=iterations,
                        path_length=length,
                        wall_s=time.perf_counter() - began,
                    )
            trees = (trees[1], trees[0])
        last_tree_sizes = (len(start_tree.nodes), len(goal_tree.nodes))
        last_iterations = iterations
        if status == 'TIMEOUT':
            break

    return RRTConnectResult(
        False,
        status,
        tree_sizes=last_tree_sizes,
        iterations=last_iterations,
        wall_s=time.perf_counter() - began,
    )
