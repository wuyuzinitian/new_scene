"""Replay failed kinematic endpoints with independent retract references."""
import argparse
import json
from pathlib import Path

import numpy as np

from .kinematics import LiteArmKinematics
from .native_ik import LiteArmBatchIK
from .runtime_assets import CONFIG, URDF
from .scene import HOME


def radial_bound(chain, poses):
    first = next(i for i, (_, joint, _) in enumerate(chain) if joint is not None)
    shoulder = np.eye(4)
    for transform, _, _ in chain[:first + 1]:
        shoulder = shoulder @ transform
    radius = sum(np.linalg.norm(t[:3, 3]) for t, _, _ in chain[first + 1:])
    distances = np.linalg.norm(poses[:, :3, 3] - shoulder[:3, 3], axis=1)
    return dict(shoulder_position_m=shoulder[:3, 3].tolist(),
                radius_upper_bound_m=float(radius), distances_m=distances.tolist(),
                outside_count=int(np.count_nonzero(distances > radius + 1e-9)),
                scope='Necessary position bound only; inside does not prove IK or collision feasibility')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    data = np.load(args.input)
    poses = data['poses']
    chain = LiteArmKinematics(URDF)
    solver = LiteArmBatchIK(CONFIG, collision_checks=False, use_cuda_graph=True)
    references = dict(original=data['references'], home=np.asarray(HOME),
                      limits_midpoint=(chain.lower + chain.upper) / 2.)
    report = dict(input=str(args.input), pose_count=len(poses), collision_checked=False,
                  pose_positions_m=poses[:, :3, 3].tolist(), results={},
                  reach_bound=radial_bound(chain.chain, poses))
    for name, reference in references.items():
        result = solver.solve(poses, reference, return_seeds=8)
        ok = result['success'].any(axis=-1)
        report['results'][name] = dict(reachable_count=int(ok.sum()),
            reachable=ok.tolist(),
            paired_reachable_count=int((ok[::2] & ok[1::2]).sum()),
            minimum_position_error_m=result['position_error'].min(axis=-1).tolist(),
            minimum_rotation_error_rad=result['rotation_error'].min(axis=-1).tolist())
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({name: value['reachable_count']
                      for name, value in report['results'].items()}))


if __name__ == '__main__':
    main()
