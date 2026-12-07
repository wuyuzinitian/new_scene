"""Current-mount endpoint diagnostics, not model grasps or path acceptance."""
import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .assets import OUTPUT, frames, transform
from .native_ik import LiteArmBatchIK
from .scene import BASE_POSITION, BASE_QUATERNION_WXYZ, world_from_base, support_cuboid


def diagnostic_goals(observation, scene_root):
    goals, labels = [], []
    dimensions = np.asarray(observation['parcel_dimensions_m'])
    positions = np.asarray(observation['parcel_positions'])
    quats = np.asarray(observation['parcel_quaternions_wxyz'])
    if positions.shape != (8, 3) or dimensions.shape != (8, 3) or quats.shape != (8, 4):
        raise ValueError('Expected eight measured parcel poses and dimensions')
    if not all(np.isfinite(v).all() for v in (positions, dimensions, quats)):
        raise ValueError('Nonfinite physical scene state')
    for i, (position, size, quat) in enumerate(zip(positions, dimensions, quats)):
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        axis = int(np.argmax(np.abs(rotation[2])))
        normal = rotation[:, axis] * np.sign(rotation[2, axis])
        top = position + normal * size[axis] / 2
        tangent = rotation[:, (axis + 1) % 3]
        top_rotation = np.column_stack((tangent, np.cross(normal, tangent), normal))
        for yaw in (0., np.pi / 2, np.pi, -np.pi / 2):
            attitude = top_rotation @ Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
            for stage, distance in (('contact', 0.), ('pregrasp', .12), ('lift', .10)):
                pose = np.eye(4)
                pose[:3, :3] = attitude
                pose[:3, 3] = top + distance * normal - attitude[:, 2] * .195
                goals.append(pose)
                labels.append(dict(parcel=i, stage=stage, yaw_rad=yaw))
    belt = scene_root.find('link[@name="placement_belt"]')
    visual = belt.find('visual')
    size = np.fromstring(visual.find('geometry/box').get('size'), sep=' ')
    world_from_surface = frames(scene_root)['placement_belt'] @ transform(visual.find('origin'))
    # Search actual belt area at a fixed diagnostic tool clearance, not old offsets.
    for along in (-.3, 0., .3):
        for across in (-.05, .05):
            point = world_from_surface @ np.array([along, across, size[2] / 2 + .15, 1.])
            for yaw in (0., np.pi / 2, np.pi, -np.pi / 2):
                pose = np.eye(4)
                pose[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0., yaw]).as_matrix()
                pose[:3, 3] = point[:3] - pose[:3, 2] * .195
                goals.append(pose)
                labels.append(dict(parcel=None, stage='release', yaw_rad=yaw,
                                   tcp_world_m=point[:3].tolist()))
    return np.asarray(goals), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    observation = json.loads(args.preview.read_text())
    if not np.allclose(observation['robot_base_position_m'], BASE_POSITION):
        raise ValueError('Preview does not match current robot installation')
    observed_quat = np.asarray(observation['robot_base_quaternion_wxyz'])
    if not np.isclose(abs(np.dot(observed_quat, BASE_QUATERNION_WXYZ)), 1.):
        raise ValueError('Preview does not match current robot installation rotation')
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    root = ET.parse(manifest['scene_urdf']).getroot()
    goals, labels = diagnostic_goals(observation, root)
    base = world_from_base()
    solver = LiteArmBatchIK(OUTPUT / 'litearm_grasp.yml')
    support = support_cuboid()
    modes = {}
    for name, boxes in (('self_collision_only', []),
                        ('static_scene', manifest['static_cuboids']),
                        ('static_scene_and_support', [*manifest['static_cuboids'], support])):
        solver.update_world(boxes, base)
        start = time.perf_counter()
        result = solver.solve(np.linalg.inv(base) @ goals, np.asarray(observation['actual_arm_positions']))
        success = result['success'].reshape(len(goals), -1).any(axis=1)
        modes[name] = dict(success=success.tolist(), batch_wall_s=time.perf_counter() - start,
            contact_parcels=[i for i in range(8) if any(success[j] for j, v in enumerate(labels)
                if v['parcel'] == i and v['stage'] == 'contact')],
            release_endpoints_passed=sum(bool(success[j]) for j, v in enumerate(labels) if v['stage'] == 'release'))
    elapsed = modes['static_scene_and_support']['batch_wall_s']
    state = solver.solver.kinematics.get_state(solver.tensor_args.to_device([observation['actual_arm_positions']]))
    spheres = state.link_spheres_tensor[0].cpu().numpy()
    config = solver.solver.kinematics.kinematics_config
    names = {v: k for k, v in config.link_name_to_idx_map.items()}
    links = [names[int(i)] for i in config.link_sphere_idx_map.cpu().numpy()]
    overlaps = []
    for box in [*manifest['static_cuboids'], support]:
        quat = np.asarray(box['quaternion_wxyz'])
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        local = (spheres[:, :3] @ base[:3, :3].T + base[:3, 3] - box['position_m']) @ rotation
        q = np.abs(local) - np.asarray(box['dimensions_m']) / 2
        clearance = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(q.max(axis=1), 0.) - spheres[:, 3]
        for link in sorted(set(links)):
            mask = np.array([n == link for n in links]) & (spheres[:, 3] > 0)
            if mask.any() and clearance[mask].min() < 0:
                overlaps.append(dict(link=link, obstacle=box['name'], sphere_penetration_m=float(-clearance[mask].min())))
    rows = []
    for i in range(8):
        row = dict(parcel=f'parcel_{i:02d}')
        for stage in ('contact', 'pregrasp', 'lift'):
            indices = [j for j, v in enumerate(labels) if v['parcel'] == i and v['stage'] == stage]
            row[stage + '_yaw_count'] = int(success[indices].sum())
        row['common_yaw_all_three'] = sum(all(success[j] for j, v in enumerate(labels)
            if v['parcel'] == i and v['yaw_rad'] == yaw)
            for yaw in (0., np.pi / 2, np.pi, -np.pi / 2))
        rows.append(row)
    report = dict(robot_base_position_m=list(BASE_POSITION),
        robot_base_quaternion_wxyz=list(BASE_QUATERNION_WXYZ), scene_scale=manifest['scene_scale'],
        parcels=rows, release_endpoints_passed=sum(bool(success[j]) for j, v in enumerate(labels)
            if v['stage'] == 'release'), release_endpoints_tested=24,
        batch_wall_s=elapsed, diagnostic_modes=modes, home_sphere_world_overlaps=overlaps,
        self_collision_checked=True, static_world_collision_checked=True,
        support_collision_checked=True, parcel_collisions_checked=False,
        graspgen_candidates_used=False, full_paths_checked=False, closed_loop=False,
        hand_model='V2 fixed open-hand collision cover',
        scope='Diagnostic box top faces from measured simulation poses; not perception or a proof of reachability for all grasps',
        labels=labels, success=success.tolist(), joints=result['joints'].tolist(),
        v2_contract=solver.v2_contract)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('labels', 'success', 'joints')}, indent=2))


if __name__ == '__main__':
    main()
