"""Compare eager and CUDA Graph TrajOpt on recorded approach inputs, without execution."""
import argparse
import json
from pathlib import Path
import time

import numpy as np


def replay(files, graph, repeats, pad_to=0):
    from .planner import LiteArmPlanner
    from isaaclab_pipeline.grasp_batch_approach import batch_joint_trajopt, check_paths

    planner = LiteArmPlanner(warmup=False)
    solver = planner.motion_gen.js_trajopt_solver
    gradient = solver.solver.newton_optimizer
    gradient.use_cuda_graph = graph
    rows = []
    for filename in files:
        with np.load(filename, allow_pickle=False) as data:
            boxes = json.loads(data['enabled_boxes'].item())
            names = tuple(data['joint_names'])
            start = data['start']
            goals = data['goals']
            transforms = data['fixed_transforms']
        if names != planner.joint_names:
            raise RuntimeError(f'Replay joint order mismatch: {filename}')
        planner.update_world(boxes)
        native = planner.motion_gen.kinematics.kinematics_config.fixed_transforms
        native.copy_(planner.tensor_args.to_device(transforms))
        batch = np.concatenate([goals, np.repeat(goals[-1:], max(0, pad_to - len(goals)), axis=0)])
        for attempt in range(repeats):
            begin = time.perf_counter()
            plans = batch_joint_trajopt(planner, names, start, batch)[:len(goals)]
            wall = time.perf_counter() - begin
            paths = [plan.positions if plan.success else None for plan in plans]
            clear = check_paths(planner, names, paths)
            rows.append(dict(file=str(filename), attempt=attempt, batch=len(goals),
                padded_batch=len(batch), seconds=wall,
                solver_passed=[plan.success for plan in plans], sampled_collision_clear=clear.tolist(),
                max_endpoint_error_rad=[float(np.max(np.abs(path[-1]-goal))) if path is not None
                                        else None for path, goal in zip(paths, goals)]))
            print(json.dumps(rows[-1]), flush=True)
    return dict(graph=graph, repeats=repeats, pad_to=pad_to, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--graph', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--pad-to', type=int, default=0)
    args = parser.parse_args()
    if args.repeats < 1 or args.pad_to < 0:
        parser.error('--repeats must be positive and --pad-to nonnegative')
    from .bootstrap import install
    install()
    report = replay(args.files, args.graph, args.repeats, args.pad_to)
    args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
