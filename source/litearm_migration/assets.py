"""Build local assets without editing the supplied URDFs or Piper assembly."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / 'generated'
ARM_SOURCE = ROOT / 'robot_assets/litearm/urdf/litearm.urdf'
TOOL_SOURCE = ROOT / 'robot_assets/tool_yaw_variants/plus90/piper_robotiq_2f140.urdf'
JOINT_NAMES = tuple(f'joint{i}' for i in range(1, 8))
PLACEMENT_OFFSET_M = (-.45, 0., 0.)
SCENE_SCALE = .5


def acceleration_limits(root=None):
    """Local URDF extension; explicitly consumed by planning and retiming."""
    root = ET.parse(ARM_SOURCE).getroot() if root is None else root
    values = [float(root.find(f'joint[@name="{name}"]/limit').get('acceleration'))
              for name in JOINT_NAMES]
    if not np.isfinite(values).all() or np.any(np.asarray(values) <= 0.):
        raise ValueError('LiteArm acceleration limits must be positive and finite')
    return values


def scale_scene(root, scale):
    """Uniformly scale only the imported scene, including collision geometry."""
    for origin in root.iter('origin'):
        if origin.get('xyz') is not None:
            values = np.fromstring(origin.get('xyz'), sep=' ') * scale
            origin.set('xyz', ' '.join(format(v, '.12g') for v in values))
    for geometry in root.iter('geometry'):
        for shape in geometry:
            if shape.tag in ('box', 'mesh'):
                key = 'size' if shape.tag == 'box' else 'scale'
                values = np.fromstring(shape.get(key, '1 1 1'), sep=' ') * scale
                shape.set(key, ' '.join(format(v, '.12g') for v in values))
            elif shape.tag in ('cylinder', 'sphere'):
                for key in ('radius', 'length'):
                    if shape.get(key) is not None:
                        shape.set(key, format(float(shape.get(key)) * scale, '.12g'))
            else:
                raise ValueError('Unsupported scene geometry: ' + shape.tag)
    for inertial in root.iter('inertial'):
        mass = inertial.find('mass')
        if mass is not None:
            mass.set('value', format(float(mass.get('value')) * scale ** 3, '.12g'))
        inertia = inertial.find('inertia')
        if inertia is not None:
            for key, value in list(inertia.attrib.items()):
                inertia.set(key, format(float(value) * scale ** 5, '.12g'))


def transform(origin):
    result = np.eye(4)
    if origin is not None:
        result[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        result[:3, :3] = Rotation.from_euler(
            'xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return result


def frames(root, values=None):
    values = dict(values or {})
    joints = list(root.findall('joint'))
    children = {j.find('child').get('link') for j in joints}
    bases = {n.get('name') for n in root.findall('link')} - children
    if len(bases) != 1:
        raise ValueError('Asset must have exactly one root')
    result = {bases.pop(): np.eye(4)}
    while joints:
        ready = [j for j in joints if j.find('parent').get('link') in result]
        if not ready:
            raise ValueError('Disconnected asset')
        for j in ready:
            t = transform(j.find('origin'))
            angle = values.get(j.get('name'), 0.)
            mimic = j.find('mimic')
            if mimic is not None:
                angle = values.get(mimic.get('joint'), 0.) * float(mimic.get('multiplier', 1)) + float(mimic.get('offset', 0))
            if j.get('type') in ('revolute', 'continuous'):
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(
                    np.fromstring(j.find('axis').get('xyz'), sep=' ') * angle).as_matrix()
                t = t @ motion
            elif j.get('type') != 'fixed':
                raise ValueError('Unsupported joint type')
            result[j.find('child').get('link')] = result[j.find('parent').get('link')] @ t
            joints.remove(j)
    return result


def write_xml(root, path):
    ET.indent(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    if not path.exists() or path.read_bytes() != payload:
        path.write_bytes(payload)


def build_robot(destination):
    arm = ET.parse(ARM_SOURCE).getroot()
    override = os.environ.get('LITEARM_TEST_ACCELERATION_RAD_S2')
    if override is not None:
        for name in JOINT_NAMES:
            arm.find(f'joint[@name="{name}"]/limit').set('acceleration', override)
        acceleration_limits(arm)
    tool = ET.parse(TOOL_SOURCE).getroot()
    arm.set('name', 'litearm_robotiq_2f140')
    selected = {'adapter_link'}
    joints = []
    # Copy the complete existing tool subtree, including TCP and mimic joints.
    pending = list(tool.findall('joint'))
    while True:
        ready = [j for j in pending if j.find('parent').get('link') in selected]
        if not ready:
            break
        for joint in ready:
            selected.add(joint.find('child').get('link'))
            joints.append(deepcopy(joint))
            pending.remove(joint)
    for link in tool.findall('link'):
        if link.get('name') in selected:
            arm.append(deepcopy(link))
    mount = deepcopy(tool.find('joint[@name="adapter_fixed"]'))
    mount.find('parent').set('link', 'ee_link')
    arm.append(mount)
    arm.extend(joints)
    for mesh in arm.iter('mesh'):
        name = mesh.get('filename')
        if name.startswith('package://litearm/'):
            mesh.set('filename', str((ROOT / 'robot_assets/litearm' / name.removeprefix('package://litearm/')).resolve()))
    for mesh in arm.iter('mesh'):
        path = Path(mesh.get('filename').removeprefix('file://'))
        if not path.is_file():
            raise FileNotFoundError(path)
    frames(arm)
    write_xml(arm, destination)
    return arm


def build_scene(directory):
    archive = ROOT / 'urdf.zip'
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            target = (directory / info.filename).resolve()
            if not target.is_relative_to(directory.resolve()):
                raise ValueError('Unsafe archive member')
            if not info.is_dir():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
    scene = ET.parse(directory / 'urdf/conveyor_module.urdf').getroot()
    # Move the whole independent belt, including its supports and markers.
    mount = scene.find('joint[@name="world_to_placement_frame"]/origin')
    position = np.fromstring(mount.get('xyz'), sep=' ') + PLACEMENT_OFFSET_M
    mount.set('xyz', ' '.join(format(v, '.9g') for v in position))
    removed = {n.get('name') for n in scene.findall('link') if n.get('name').startswith('parcel_')}
    for n in list(scene):
        if ((n.tag == 'link' and n.get('name') in removed) or
                (n.tag == 'joint' and n.find('child').get('link') in removed) or
                (n.tag == 'gazebo' and n.get('reference') in removed)):
            scene.remove(n)
    for texture in scene.iter('texture'):
        texture.set('filename', str((directory / 'urdf' / texture.get('filename')).resolve()))
    # Remove the three placement markings, preserving the conveyor geometry.
    for name in ('placement_zone_1', 'placement_zone_2', 'placement_zone_3'):
        marker = scene.find(f'link[@name="{name}"]')
        for geometry in list(marker.findall('collision')) + list(marker.findall('visual')):
            marker.remove(geometry)
    scale_scene(scene, SCENE_SCALE)
    path = directory / 'urdf/conveyor_scene.urdf'
    write_xml(scene, path)
    return scene, path, sorted(removed)


def scene_boxes(root):
    poses = frames(root)
    boxes = []
    for link in root.findall('link'):
        for index, collision in enumerate(link.findall('collision')):
            shape = collision.find('geometry')
            if shape.find('box') is not None:
                size = np.fromstring(shape.find('box').get('size'), sep=' ')
                kind = 'exact_box'
            elif shape.find('cylinder') is not None:
                c = shape.find('cylinder')
                size = [2 * float(c.get('radius'))] * 2 + [float(c.get('length'))]
                kind = 'cylinder_bounding_box'
            else:
                raise ValueError('Unsupported scene collision primitive')
            t = poses[link.get('name')] @ transform(collision.find('origin'))
            xyzw = Rotation.from_matrix(t[:3, :3]).as_quat()
            boxes.append(dict(name=f'{link.get("name")}_{index}', dimensions_m=list(size),
                position_m=t[:3, 3].tolist(), quaternion_wxyz=xyzw[[3, 0, 1, 2]].tolist(),
                representation=kind))
    return boxes


def prepare(directory=OUTPUT):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    robot_path = directory / 'litearm_robotiq.urdf'
    robot = build_robot(robot_path)
    scene, scene_path, removed = build_scene(directory)
    from .surface_belt import split_surface
    physics_scene = directory/'urdf/conveyor_physical.urdf'
    placement_surface = split_surface(scene, physics_scene)
    limits = {name: {key: float(robot.find(f'joint[@name="{name}"]/limit').get(key))
                     for key in ('lower', 'upper', 'velocity', 'effort', 'acceleration')} for name in JOINT_NAMES}
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (ARM_SOURCE, TOOL_SOURCE, ROOT / 'urdf.zip')}
    report = dict(robot_urdf=str(robot_path), scene_urdf=str(scene_path),
        scene_physics_urdf=str(physics_scene), placement_surface=placement_surface,
        scene_scale=SCENE_SCALE,
        placement_offset_m=(np.asarray(PLACEMENT_OFFSET_M) * SCENE_SCALE).tolist(),
        source_sha256=hashes, arm_joint_names=JOINT_NAMES, urdf_limits=limits,
        removed_fixed_demo_parcels=removed, static_cuboids=scene_boxes(scene),
        flange_to_graspgen_base=(np.linalg.inv(frames(robot)['ee_link']) @ frames(robot)['graspgen_base']).tolist(),
        status='assets_prepared_not_closed_loop',
        limits_note='Velocity 5rad/s; baseline acceleration 5rad/s2 restored on 2026-11-15 after test-target correction; vendor effort/position limits retained; not certified hardware limits.')
    (directory / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    print(json.dumps(prepare(), indent=2))
