"""Measure fixed-shape numerical IK graph replay on archived Cartesian targets."""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from .bootstrap import install
    install()
    from .native_ik import LiteArmBatchIK
    from .runtime_assets import CONFIG
    from .ik_compat import forward_suction
    world = json.loads((args.directory/'source_loaded_failure_world.json').read_text())
    details = json.loads((args.directory/'source_loaded_failure_details.json').read_text())
    origin = forward_suction(world['arm_q'])
    poses = []
    for row in details['extraction_attempts']:
        if not row.get('position_m'):
            continue
        target = np.asarray(row['position_m'])
        count = max(1, int(np.ceil(np.linalg.norm(target-origin[:3, 3])/.005)))
        for alpha in np.linspace(0., 1., count+1)[1:]:
            pose = origin.copy()
            pose[:3, 3] = origin[:3, 3]*(1-alpha)+target*alpha
            poses.append(pose)
    poses = np.asarray(poses)
    rows = []
    for graph in (False, True):
        solver = LiteArmBatchIK(CONFIG, collision_checks=False, use_cuda_graph=graph)
        for repeat in range(4):
            started = time.perf_counter()
            result = solver.solve(poses, np.asarray(world['arm_q']), return_seeds=8)
            seconds = time.perf_counter()-started
            passed = result['success']
            rows.append(dict(cuda_graph=graph, repeat=repeat, warmup=repeat == 0,
                seconds=seconds, pose_count=len(poses), reachable_count=int(passed.any(axis=1).sum()),
                max_success_position_error=float(result['position_error'][passed].max()),
                max_success_rotation_error=float(result['rotation_error'][passed].max())))
        del solver
    args.out.write_text(json.dumps(rows, indent=2)+'\n')
    print(json.dumps(rows))


if __name__ == '__main__':
    main()
