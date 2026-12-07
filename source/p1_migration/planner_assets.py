"""Build ER7 cuRobo inputs from the supplied robot and scene assets."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from .motion_limits import ARM_ACCELERATION_RAD_S2
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from isaaclab_pipeline.grasp_robot_collision_cover import convex_cell_spheres
from litearm_migration.assets import transform
from .preview import ARM_JOINTS, COLLECTED_ARM, COLLECTED_SCENE, ROOT


def build_config(urdf, output):
    source = yaml.safe_load((ROOT / 'isaaclab_pipeline/config/piper_grasp_convex_clipped.yml')
                            .read_text())['robot_cfg']['kinematics']
    hand = yaml.safe_load(Path(source['collision_spheres']).read_text())['collision_spheres']
    spheres = {name: rows for name, rows in hand.items() if not name.startswith('link')}
    robot = ET.parse(urdf).getroot()
    seat = robot.find("link[@name='adapter_link']/collision[@name='er7_flange_seat']")
    if seat is not None:
        cylinder = seat.find('geometry/cylinder')
        center = transform(seat.find('origin'))[:3, 3]
        radius = np.hypot(float(cylinder.get('radius')), float(cylinder.get('length')) * .5)
        spheres['adapter_link'].append(dict(center=center.tolist(), radius=float(radius)))
    arm_names = ('base_link', *(f'link_{i}' for i in range(1, 7)))
    covers = []
    for name in arm_names:
        cells = []
        for collision in robot.find(f'link[@name="{name}"]').findall('collision'):
            mesh = collision.find('geometry/mesh')
            mesh_file = Path(mesh.attrib['filename'])
            vertices = trimesh.load_mesh(mesh_file, process=False).vertices
            vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            local = transform(collision.find('origin'))
            vertices = vertices @ local[:3, :3].T + local[:3, 3]
            # Preserve the tool cover and 128 payload slots under the native
            # capacity. Larger cells still enclose the entire source hull.
            cover, proof = convex_cell_spheres(vertices, spacing=.115)
            cells.extend(cover)
            covers.append(dict(link=name, **proof))
        if not cells:
            raise ValueError(f'No collision geometry for ER7 link {name}')
        spheres[name] = cells

    rigid_groups = {link.attrib['name']: link.attrib['name'] for link in robot.findall('link')}
    for joint in robot.findall('joint'):
        if joint.get('type') == 'fixed':
            parent, child = (rigid_groups[joint.find(t).get('link')] for t in ('parent', 'child'))
            rigid_groups = {name: parent if group == child else group
                            for name, group in rigid_groups.items()}
    adjacent_arm = {frozenset(pair) for pair in zip(arm_names, arm_names[1:])}
    ignore = {}
    for a in spheres:
        ignore[a] = sorted(b for b in spheres if a != b and (
            (a != 'graspgen_base' and b != 'graspgen_base' and rigid_groups[a] == rigid_groups[b])
            or frozenset((a, b)) in adjacent_arm
            or b in source['self_collision_ignore'].get(a, ())))
    count = sum(map(len, spheres.values())) + 127
    if count >= 1024:
        raise ValueError(f'ER7 cover exceeds native sphere capacity: {count}')
    sphere_path = output / 'er7_spheres.yml'
    sphere_path.write_text(yaml.safe_dump(dict(collision_spheres=spheres), sort_keys=False))
    kin = dict(use_usd_kinematics=False, urdf_path=str(urdf), base_link='base_link',
        ee_link='graspgen_base', asset_root_path=str(urdf.parent),
        collision_link_names=list(spheres), link_names=list(spheres), collision_spheres=str(sphere_path),
        collision_sphere_buffer=0., extra_collision_spheres={'graspgen_base': 128},
        self_collision_ignore=ignore, self_collision_buffer={n: 0. for n in spheres},
        lock_joints={'rq_finger_joint': 0.},
        cspace=dict(joint_names=list(ARM_JOINTS), retract_config=[0.] * 6,
                    null_space_weight=[1.] * 6, cspace_distance_weight=[1.] * 6,
                    max_acceleration=ARM_ACCELERATION_RAD_S2, max_jerk=500., position_limit_clip=0.))
    path = output / 'er7_curobo.yml'
    path.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=kin)), sort_keys=False))
    return path, dict(spheres_with_payload=count, arm_covers=covers,
                      acceleration_scope='Simulation starting value; not manufacturer verified')


def collision_world(scene):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(scene))
    if errors := stage.GetCompositionErrors():
        raise RuntimeError(str(errors[0]))
    cache = UsdGeom.XformCache()
    base = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(COLLECTED_ARM + '/base_link')))
    boxes = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/World'), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if path.startswith(COLLECTED_ARM + '/') or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        kind = prim.GetTypeName()
        cylinder_axis = None
        if kind == 'Cube':
            dimensions = np.full(3, UsdGeom.Cube(prim).GetSizeAttr().Get())
        elif kind == 'Cylinder':
            cylinder = UsdGeom.Cylinder(prim)
            dimensions = np.full(3, 2. * cylinder.GetRadiusAttr().Get())
            cylinder_axis = 'XYZ'.index(cylinder.GetAxisAttr().Get())
            dimensions[cylinder_axis] = cylinder.GetHeightAttr().Get()
        elif prim.IsA(UsdGeom.Gprim):
            raise ValueError(f'Unsupported authored collision primitive: {path}: {kind}')
        else:
            continue
        relative = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(base)
        scales = np.linalg.norm(relative[:3, :3], axis=1)
        axes = relative[:3, :3] / scales[:, None]
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6) or np.linalg.det(axes) < 0.:
            raise ValueError(f'Sheared or reflected collision pose: {path}')
        quat = Rotation.from_matrix(axes.T).as_quat()[[3, 0, 1, 2]]
        boxes.append(dict(name=path, center=relative[3, :3].tolist(), quaternion_wxyz=quat.tolist(),
                          dimensions=(dimensions * scales).tolist(),
                          representation='box' if kind == 'Cube' else 'cylinder_bounding_box',
                          cylinder_axis=cylinder_axis))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight_dir', type=Path)
    args = parser.parse_args()
    root = args.preflight_dir.resolve()
    path, report = build_config(root / 'er7_910_robotiq_sim.urdf', root)
    world = collision_world(root / COLLECTED_SCENE)
    (root / 'planning_world.json').write_text(json.dumps(world, indent=2) + '\n')
    report.update(config=str(path), world_collision_bodies=len(world))
    (root / 'planner_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'arm_covers'}))


if __name__ == '__main__':
    main()
