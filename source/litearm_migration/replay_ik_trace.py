"""Compare solver batch sizes on identical recorded LiteArm requests."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .native_ik import LiteArmBatchIK
from .runtime_assets import CONFIG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=48)
    parser.add_argument('--batches', type=int, nargs='+', default=(32, 64, 128))
    args = parser.parse_args()
    files = sorted(args.directory.glob('ik_*.npz'))
    if not files or args.limit < 1:
        parser.error('Need recorded IK requests and a positive limit')
    indices = np.linspace(0, len(files) - 1, min(len(files), args.limit), dtype=int)
    requests = []
    for index in indices:
        with np.load(files[index], allow_pickle=False) as data:
            requests.append((files[index].name, data['poses'], data['references'],
                             data['success'].any(axis=-1)))
    reports = {}
    for batch_size in args.batches:
        solver = LiteArmBatchIK(CONFIG, collision_checks=False, use_cuda_graph=True,
                                kinematic_batch_size=batch_size)
        _, poses, references, _ = requests[0]
        solver.solve(poses, references, return_seeds=8)
        rows = []
        for name, poses, references, recorded in requests:
            timings = []
            for _ in range(3):
                began = time.perf_counter()
                result = solver.solve(poses, references, return_seeds=8)
                timings.append(time.perf_counter() - began)
            reachable = result['success'].any(axis=-1)
            rows.append(dict(request=name, goals=len(poses), median_s=float(np.median(timings)),
                             reachable=reachable.tolist(),
                             recorded_reachability_changes=int(np.count_nonzero(reachable != recorded))))
        reports[batch_size] = rows
        del solver
    args.out.write_text(json.dumps(dict(scope='Recorded kinematic requests only; no collision or path acceptance',
                                        trace_count=len(files), reports=reports), indent=2) + '\n')


if __name__ == '__main__':
    main()
