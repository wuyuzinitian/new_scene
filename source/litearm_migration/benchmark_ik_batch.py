"""Compare kinematic GPU batch sizes on archived measured robot poses."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .ik_compat import forward_suction
from .native_ik import LiteArmBatchIK
from .runtime_assets import CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    joints = np.load(args.trajectory)['positions']
    # Distinct, known reachable poses; no simulator state or GT perception.
    indices = np.linspace(0, len(joints)-1, 512).astype(int)
    references = joints[indices]
    poses = np.asarray([forward_suction(q) for q in references])
    reports = []
    for size in (32, 64, 128, 256):
        solver = LiteArmBatchIK(CONFIG, collision_checks=False, use_cuda_graph=True,
                                kinematic_batch_size=size)
        solver.solve(poses[:size], references[:size], return_seeds=8)
        durations = []
        results = []
        for _ in range(4):
            started = time.perf_counter()
            result = solver.solve(poses, references, return_seeds=8)
            durations.append(time.perf_counter()-started)
            results.append(int(result['success'].any(axis=-1).sum()))
        reports.append(dict(batch_size=size, latency_s=durations,
            median_s=float(np.median(durations)), reachable_counts=results,
            pose_count=len(poses)))
        del solver
    args.out.write_text(json.dumps(dict(reports=reports,
        scope='Warm kinematics only, FK reachable queries, not a complete grasp or timing certificate'), indent=2)+'\n')
    print(json.dumps(reports))


if __name__ == '__main__':
    main()
