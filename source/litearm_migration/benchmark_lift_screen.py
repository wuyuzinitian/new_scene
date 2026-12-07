"""Compare archived-target serial full screening with V2 batch IK screening."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    os.environ['LITEARM_BATCH_LIFT_SCREEN'] = '1'
    from .bootstrap import install
    install()
    from .planner import LiteArmPlanner
    from .assets import JOINT_NAMES
    from isaaclab_pipeline.grasp_kinematics import GraspHandKinematics
    from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
    world = json.loads((args.directory/'source_loaded_failure_world.json').read_text())
    details = json.loads((args.directory/'source_loaded_failure_details.json').read_text())
    targets = [r['position_m'] for r in details['extraction_attempts'] if r.get('position_m')]
    planner = LiteArmPlanner(warmup=False)
    hand = GraspHandKinematics(planner)
    hand.set_angle(world['hand_joints_rad'][0])
    planner.update_world(world['static_boxes']+world['parcel_collision_boxes'])
    q, target = world['arm_q'], world['target']['name']
    assert planner.attach_object(list(JOINT_NAMES), q, target)
    quat = matrix_to_quat_wxyz(np.asarray(world['lift_choice']['pose'])[:3, :3])
    rows = []
    # Warm both implementations; initialization is reported separately.
    for repeat in range(args.repeats+1):
        for mode in ('serial_full_screen', 'batch_ik_screen'):
            started = time.perf_counter()
            if mode == 'serial_full_screen':
                mask = [planner.plan_cartesian_line_interpolated(
                    list(JOINT_NAMES), q, t, quat, sample_spacing_m=.005).success for t in targets]
            else:
                mask, _ = planner.analytic_constant_attitude_lines(list(JOINT_NAMES), q, targets, quat)
            rows.append(dict(repeat=repeat, warmup=repeat == 0, mode=mode,
                             seconds=time.perf_counter()-started, passed=sum(mask), mask=mask))
    result = dict(target_count=len(targets), measurements=rows,
        scope='Same frozen targets. Batch screen is kinematic only; subsequent full '
              'collision checks are mandatory. More passing screen targets are not certified paths.')
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
