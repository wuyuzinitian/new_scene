"""Robot-only derived assets for the unchanged world-up V2 task conventions."""
import json
import xml.etree.ElementTree as ET

import numpy as np

from .assets import OUTPUT, JOINT_NAMES, frames, write_xml
from .scene import BASE_POSITION, support_cuboid

RUNTIME = OUTPUT / 'runtime_robot'
URDF = RUNTIME / 'litearm.urdf'
DYNAMICS_URDF = RUNTIME / 'litearm_dynamics.urdf'
CONFIG = RUNTIME / 'litearm.yml'


def build():
    import yaml
    from .planner_config import build as build_config
    from .v2_contract import verify
    verify()
    source_config = build_config()
    root = ET.parse(OUTPUT / 'litearm_robotiq.urdf').getroot()
    root.insert(0, ET.Element('link', name='world_up_base'))
    mount = ET.SubElement(root, 'joint', name='litearm_side_mount', type='fixed')
    ET.SubElement(mount, 'parent', link='world_up_base')
    ET.SubElement(mount, 'child', link='base_link')
    ET.SubElement(mount, 'origin', xyz='0 0 0', rpy=f'{-np.pi/2:.16g} 0 0')
    write_xml(root, URDF)
    poses = frames(root)
    manifest = dict(flange_to_graspgen_base=(np.linalg.inv(poses['joint7']) @ poses['graspgen_base']).tolist(),
        flange_body='joint7', world_up_root=True, original_assembly=str(OUTPUT / 'litearm_robotiq.urdf'))
    (RUNTIME / 'assembly_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Pinocchio rejects reduction when body and joint names are identical.
    names = {j.get('name') for j in root.findall('joint')}
    aliases = {link.get('name'): 'body_' + link.get('name') for link in root.findall('link')
               if link.get('name') in names}
    for link in root.findall('link'):
        if link.get('name') in aliases:
            link.set('name', aliases[link.get('name')])
    for joint in root.findall('joint'):
        for key in ('parent', 'child'):
            e = joint.find(key)
            e.set('link', aliases.get(e.get('link'), e.get('link')))
    write_xml(root, DYNAMICS_URDF)
    config = yaml.safe_load(source_config.read_text())
    kin = config['robot_cfg']['kinematics']
    spheres = yaml.safe_load((OUTPUT / 'litearm_spheres.yml').read_text())
    # Retain the fixed base in self collision. fixed_mount validates its
    # source AABB against world geometry separately from moving spheres.
    sphere_path = RUNTIME / 'litearm_spheres.yml'
    sphere_path.write_text(yaml.safe_dump(spheres, sort_keys=False))
    kin.update(urdf_path=str(URDF), base_link='world_up_base', collision_spheres=str(sphere_path))
    CONFIG.write_text(yaml.safe_dump(config, sort_keys=False))
    return CONFIG


def static_boxes():
    """World geometry in a translated, world-up planning root."""
    from scipy.spatial.transform import Rotation
    manifest = json.loads((OUTPUT / 'manifest.json').read_text())
    boxes = [*manifest['static_cuboids'], support_cuboid()]
    adapted = []
    for box in boxes:
        if box['name'] == 'conveyor_belt_0':
            adapted.append(dict(box, name='feed_slope'))
        elif box['name'] == 'placement_belt_0':
            q = np.asarray(box['quaternion_wxyz'])
            axis = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()[:, 0]
            dimensions = np.asarray(box['dimensions_m'])
            for suffix, sign in (('a', -1), ('b', 1)):
                adapted.append(dict(box, name='conveyor_section_'+suffix,
                    dimensions_m=(dimensions*np.array([.5, 1., 1.])).tolist(),
                    position_m=(np.asarray(box['position_m'])+sign*axis*dimensions[0]/4).tolist()))
        else:
            adapted.append(box)
    return [dict(name=b['name'], dimensions=b['dimensions_m'],
        center=(np.asarray(b['position_m']) - BASE_POSITION).tolist(),
        quaternion_wxyz=b['quaternion_wxyz']) for b in adapted]


def parameters():
    from .dynamics import parameters as source_parameters
    from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS
    # The fixed side-mount transform is inside the runtime URDF.
    return source_parameters(dict.fromkeys(GRIPPER_JOINTS, 0.), np.eye(4))


def joint_limits():
    root = ET.parse(URDF).getroot()
    return {name: tuple(float(root.find(f'joint[@name="{name}"]/limit').get(k))
                       for k in ('lower', 'upper')) for name in JOINT_NAMES}


if __name__ == '__main__':
    print(build())
