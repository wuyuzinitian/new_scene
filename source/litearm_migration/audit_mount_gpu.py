"""Native endpoint mount scan; diagnostic targets never enter perception."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .assets import OUTPUT
from .assets import frames
import xml.etree.ElementTree as ET
from .scene import HOME
from .kinematics import LiteArmKinematics
from .native_ik import LiteArmBatchIK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    observation = json.loads(args.preview.read_text())
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    belt = frames(ET.parse(manifest['scene_urdf']).getroot())['placement_belt']
    drop = belt[:3, 3] + [-.197298, 0., .116265]
    target_points = np.vstack((np.asarray(observation['parcel_positions']) + [0., 0., .08],
        drop))
    poses = []
    for point in target_points:
        for yaw in (0., np.pi / 2, np.pi, -np.pi / 2):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
            pose[:3, 3] = point - pose[:3, 2] * .195
            poses.append(pose)
    solver = LiteArmBatchIK(OUTPUT / 'litearm_grasp.yml')
    rows = []
    for x, pitch in itertools.product((1.1, 1.3, 1.5, 1.7), (0., np.pi / 2, np.pi)):
        world_from_base = np.eye(4)
        world_from_base[:3, :3] = Rotation.from_euler('y', pitch).as_matrix()
        world_from_base[:3, 3] = [x, -.15, 1.35]
        solver.update_world(manifest['static_cuboids'], world_from_base)
        start = time.perf_counter()
        result = solver.solve(np.linalg.inv(world_from_base) @ np.asarray(poses), np.asarray(HOME))
        success = result['success'].reshape(len(target_points), 4, -1).any(axis=(1, 2))
        rows.append(dict(base_position_m=world_from_base[:3, 3].tolist(), pitch_rad=pitch,
            success_per_target=success.tolist(), reachable_count=int(success.sum()),
            both_source_and_destination=bool(success[:-1].any() and success[-1]),
            all_targets=bool(success.all()), batch_wall_s=time.perf_counter() - start))
    cpu = LiteArmKinematics(OUTPUT / 'litearm_robotiq.urdf')
    # J1 rotates about a fixed shoulder location. Translation after that
    # location is bounded by the sum of all remaining joint-origin lengths.
    radius = sum(np.linalg.norm(t[:3, 3]) for t, _, _ in cpu.chain[1:])
    separations = np.linalg.norm(np.asarray(poses).reshape(9, 4, 4, 4)[:-1, 0, :3, 3]
        - poses[-4][:3, 3], axis=1)
    report = dict(destination='right_independent_horizontal_belt', closed_loop=False,
        diagnostic_targets_world_m=target_points.tolist(), installations=rows,
        self_collision_checked=True, static_world_collision_checked=True,
        full_paths_checked=False, parcel_collisions_checked=False,
        graspgen_candidates_used=False,
        fixed_shoulder_grasp_base_radius_upper_bound_m=float(radius),
        fixed_shoulder_grasp_base_diameter_upper_bound_m=float(2 * radius),
        source_to_drop_grasp_base_separations_m=separations.tolist(),
        target_pairs_outside_any_fixed_mount_bound=(separations > 2 * radius).tolist(),
        bound_scope='These specific diagnostic top-grasp poses; not a proof about all grasps on an object',
        v2_contract=solver.v2_contract)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(installations=len(rows), all_targets=sum(r['all_targets'] for r in rows),
        any_source_and_drop=sum(r['both_source_and_destination'] for r in rows),
        diameter_bound_m=2 * radius, report=str(args.out)), indent=2))


if __name__ == '__main__':
    main()
