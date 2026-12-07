"""Check ER7 joint/FK parity and diagnose collision rejects on archived endpoints."""

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
from litearm_migration.assets import frames, transform
from .preview import ARM_JOINTS
from .reachability import ArmIK


def sphere_pairs(values, link_ids, link_names, ignored):
    active = values[:, 3] > 0.
    values, link_ids = values[active], link_ids[active]
    first, second = np.triu_indices(len(values), 1)
    keep = link_ids[first] != link_ids[second]
    first, second = first[keep], second[keep]
    overlaps = values[first, 3] + values[second, 3] - np.linalg.norm(
        values[first, :3] - values[second, :3], axis=1)
    reports = {}
    for index in np.flatnonzero(overlaps > 0.):
        a, b = sorted((link_names[link_ids[first[index]]], link_names[link_ids[second[index]]]))
        if b in ignored.get(a, ()) or a in ignored.get(b, ()):
            continue
        reports[(a, b)] = max(float(overlaps[index]), reports.get((a, b), 0.))
    return [dict(links=list(pair), max_sphere_overlap_m=depth)
            for pair, depth in sorted(reports.items(), key=lambda row: -row[1])]


def source_shapes(link):
    for collision in link.findall('collision'):
        geometry, = collision.find('geometry')
        exact_mesh = None
        if geometry.tag == 'mesh':
            exact_mesh = trimesh.load_mesh(geometry.get('filename'), process=True)
            exact_mesh.apply_scale(np.fromstring(geometry.get('scale', '1 1 1'), sep=' '))
            vertices = exact_mesh.vertices
        elif geometry.tag == 'box':
            size = np.fromstring(geometry.get('size'), sep=' ')
            exact_mesh = trimesh.creation.box(extents=size)
            vertices = exact_mesh.vertices
        elif geometry.tag == 'cylinder':
            sides = 32
            # A circumscribed polygon makes a positive gap a valid certificate.
            vertices = trimesh.creation.cylinder(
                radius=float(geometry.get('radius')) / np.cos(np.pi / sides),
                height=float(geometry.get('length')), sections=sides).vertices
        else:
            raise ValueError(f'Unsupported collision geometry: {geometry.tag}')
        yield ConvexSeparationProbe(vertices), transform(collision.find('origin')), exact_mesh


def refine_pairs(urdf, probes, pairs):
    root = ET.parse(urdf).getroot()
    names = {name for items in pairs.values() for item in items for name in item['links']}
    shapes = {name: list(source_shapes(root.find(f'link[@name="{name}"]'))) for name in names}
    for state, q in probes:
        poses = frames(root, dict(zip(ARM_JOINTS, q)))
        for item in pairs[state]:
            a, b = item['links']
            gaps = []
            mesh_hits = []
            for hull_a, local_a, mesh_a in shapes[a]:
                for hull_b, local_b, mesh_b in shapes[b]:
                    relative = np.linalg.solve(poses[a] @ local_a, poses[b] @ local_b)
                    gap = hull_a.sufficient_convex_gap(
                        hull_b, relative[:3, 3], relative[:3, :3], minimum_gap_m=1e-6)
                    gaps.append(gap)
                    if gap < 1e-6:
                        if mesh_a is None or mesh_b is None:
                            mesh_hits.append(None)
                        else:
                            manager = trimesh.collision.CollisionManager()
                            manager.add_object(a, mesh_a)
                            mesh_hits.append(bool(manager.in_collision_single(mesh_b, transform=relative)))
            item['source_hull_gap_witness_m'] = float(min(gaps)) if gaps else None
            item['source_hulls_certified_separate'] = bool(gaps and min(gaps) >= 1e-6)
            item['source_triangle_intersection'] = (
                True if True in mesh_hits else None if not mesh_hits or None in mesh_hits else False)


def run(directory):
    from isaaclab_pipeline.curobo_planner import ensure_curobo_path
    from isaaclab_pipeline.grasp_native_self_collision import install_self_collision_buffer_guard

    ensure_curobo_path()
    install_self_collision_buffer_guard()
    from curobo.geom.sdf.world import CollisionCheckerType
    from curobo.geom.types import Cuboid, WorldConfig
    from curobo.types.base import TensorDeviceType
    from curobo.types.robot import RobotConfig
    from curobo.types.state import JointState
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig

    config = yaml.safe_load((directory / 'er7_curobo.yml').read_text())['robot_cfg']
    world = json.loads((directory / 'planning_world.json').read_text())
    reach = json.loads((directory / 'reachability.json').read_text())['results']
    probes = [('home', [0.] * 6)]
    for i, row in enumerate(reach):
        if row['reachable']:
            probes.extend((f'{row["zone"]}_{i}_{kind}', row[f'{kind}_joints_rad'])
                          for kind in ('pregrasp', 'contact'))
    rows = np.asarray([q for _, q in probes])
    arm = ArmIK(directory / 'er7_910_robotiq_sim.urdf')
    rng = np.random.default_rng(42)
    fk_rows = np.vstack([rows, rng.uniform(*arm.bounds, (32, 6))])
    tensor = TensorDeviceType()
    solver = IKSolver(IKSolverConfig.load_from_robot_config(
        RobotConfig.from_dict(config, tensor), WorldConfig(cuboid=[]), tensor_args=tensor,
        collision_checker_type=CollisionCheckerType.PRIMITIVE, collision_cache={'obb': 96},
        self_collision_check=True, self_collision_opt=True, use_cuda_graph=False))
    if tuple(solver.kinematics.joint_names) != ARM_JOINTS:
        raise ValueError(f'Unexpected cuRobo joint order: {solver.kinematics.joint_names}')
    measured = solver.fk(tensor.to_device(fk_rows))
    quat = measured.ee_quaternion.cpu().numpy()[:, [1, 2, 3, 0]]
    expected = np.stack([arm.fk(q) for q in fk_rows])
    pos_err = np.linalg.norm(measured.ee_position.cpu().numpy() - expected[:, :3, 3], axis=1)
    rot_err = (Rotation.from_matrix(expected[:, :3, :3]).inv() * Rotation.from_quat(quat)).magnitude()
    if pos_err.max() >= .002 or rot_err.max() >= .01:
        raise RuntimeError('ER7 URDF and cuRobo TCP frames disagree')
    joint_state = JointState.from_position(tensor.to_device(rows), joint_names=list(ARM_JOINTS))
    kinematics = solver.kinematics.kinematics_config
    link_ids = kinematics.link_sphere_idx_map.detach().cpu().numpy()
    link_names = {int(index): name for name, index in kinematics.link_name_to_idx_map.items()}
    ignored = config['kinematics']['self_collision_ignore']
    sphere_rows = solver.fk(tensor.to_device(rows)).get_link_spheres().detach().cpu().numpy()
    pairs = {name: sphere_pairs(spheres, link_ids, link_names, ignored)
             for (name, _), spheres in zip(probes, sphere_rows)}
    refine_pairs(directory / 'er7_910_robotiq_sim.urdf', probes, pairs)
    checks = {}
    for label, obstacles in (
        ('self_only', []),
        ('all_authored_world', world),
    ):
        solver.update_world(WorldConfig(cuboid=[Cuboid(
            name=b['name'], pose=[*b['center'], *b['quaternion_wxyz']], dims=b['dimensions'])
            for b in obstacles]))
        timings = []
        for _ in range(8):
            start = time.perf_counter()
            feasible = solver.check_constraints(joint_state).feasible.detach().cpu().numpy().reshape(-1)
            timings.append(time.perf_counter() - start)
        checks[label] = dict(valid=dict(zip((name for name, _ in probes), feasible.tolist())),
                             steady_median_wall_s=float(np.median(timings[2:])))
    return dict(fk_state_count=len(fk_rows), max_position_error_m=float(pos_err.max()),
                max_rotation_error_rad=float(rot_err.max()), collision_checks=checks,
                sphere_pairs=pairs,
                scope='Static endpoint diagnostic, not a planned trajectory or grasp trial')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight_dir', type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.preflight_dir), indent=2)
    (args.preflight_dir / 'native_planner_probe.json').write_text(result + '\n')
    print(result)


if __name__ == '__main__':
    main()
