"""Offline endpoint IK scan; never treat it as collision/path acceptance."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from .assets import OUTPUT
from .kinematics import LiteArmKinematics
from .scene import HOME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.preview.read_text())
    solver = LiteArmKinematics(OUTPUT / 'litearm_robotiq.urdf')
    # Center positions are only diagnostic targets, NOT model predictions.
    points = np.asarray(source['parcel_positions'])
    targets = np.vstack((points + [0, 0, .08], [2.38, 0, 1.43]))
    rows = []
    for base in ((1.65, -.30, 1.20), (1.65, -.15, 1.35), (1.55, 0., 1.2), (1.8, 0., 1.3)):
        started = time.perf_counter()
        reached = []
        for point in targets:
            success = False
            for yaw in (0., np.pi / 2):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0, yaw]).as_matrix()
                pose[:3, 3] = point - base - pose[:3, 2] * .195
                if solver.solve(pose, np.asarray(HOME), seeds=3):
                    success = True
                    break
            reached.append(success)
        rows.append(dict(base_position_world_m=base, reachable_targets=reached,
            reachable_count=sum(reached), seconds=time.perf_counter() - started))
    report = dict(mode='bounded_numeric_endpoint_diagnostic',
        targets_world_m=targets.tolist(), installations=rows,
        collision_checked=False, model_grasps_used=False,
        note='Failures mean no solution found in this bounded search, not a proof of unreachable space.')
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
