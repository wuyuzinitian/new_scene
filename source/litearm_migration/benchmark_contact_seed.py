"""Compare numerical contact IK references on one archived pregrasp/contact pair."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    parser.add_argument('--boundary', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from .bootstrap import install
    install()
    from .ik_compat import forward_suction, inverse_suction_batch
    from .runtime_assets import joint_limits
    from .assets import JOINT_NAMES
    from isaaclab_pipeline.cartesian_batch import cartesian_pose_samples
    from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
    from isaaclab_pipeline.curobo_planner import continuous_analytic_route
    q = np.load(args.trajectory)['positions']
    pre = q[args.boundary]
    start, end = forward_suction(pre), forward_suction(q[-1])
    positions, quaternions, _ = cartesian_pose_samples(start[:3, 3],
        matrix_to_quat_wxyz(start[:3, :3]), end[:3, 3], matrix_to_quat_wxyz(end[:3, :3]), .005)
    reports = []
    for mode, reference in [('release_reference', q[0]), ('pregrasp_reference', pre)]:
        groups = inverse_suction_batch(positions, quaternions, reference)
        route = continuous_analytic_route(groups, pre, JOINT_NAMES, joint_limits())
        if route is None:
            reports.append(dict(mode=mode, success=False))
            continue
        route = np.asarray(route)
        difference = np.diff(route, axis=0)
        reports.append(dict(mode=mode, success=True, ik_pose_count=len(positions),
            total_joint_travel_rad=abs(difference).sum(axis=0).tolist(),
            maximum_joint_step_rad=float(abs(difference).max()),
            final_position_error_m=float(np.linalg.norm(forward_suction(route[-1])[:3, 3]-end[:3, 3]))))
    result = dict(trajectory=str(args.trajectory), reports=reports,
        scope='Identical Cartesian requests, different numerical seeds; not a collision or timing certificate')
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
