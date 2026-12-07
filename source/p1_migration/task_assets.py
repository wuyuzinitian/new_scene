"""Derived ER7 tool assembly and P1 asset checks for grasp migration."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from litearm_migration.assets import TOOL_SOURCE, frames, write_xml
from .preview import (ARM_JOINTS, COLLECTED_ARM, ROOT, extract_assets, extract_collected,
                      repair_collected_reference)

ADAPTER_OFFSET_M = .008
ADAPTER_SEAT_M = .0064
ADAPTER_SEAT_RADIUS_M = .018


def build_assembly(source, destination, tool_source=TOOL_SOURCE):
    arm = ET.parse(source).getroot()
    arm.set('name', 'er7_910_robotiq_2f140_simulation')
    tool = ET.parse(tool_source).getroot()
    joints, links = [], {'adapter_link'}
    for mesh in arm.iter('mesh'):
        mesh.set('filename', str((source.parent / mesh.attrib['filename']).resolve(strict=True)))
    pending = list(tool.findall('joint'))
    while children := [joint for joint in pending if joint.find('parent').get('link') in links]:
        for joint in children:
            links.add(joint.find('child').get('link'))
            joints.append(deepcopy(joint))
            pending.remove(joint)
    adapter = deepcopy(tool.find("joint[@name='adapter_fixed']"))
    adapter.find('parent').set('link', 'flange')
    origin = adapter.find('origin')
    if not np.array_equal(np.fromstring(origin.get('xyz'), sep=' '), np.zeros(3)) or not np.array_equal(
            np.fromstring(origin.get('rpy'), sep=' '), np.zeros(3)):
        raise ValueError('Expected untranslated, aligned source adapter mount')
    origin.set('xyz', f'0 0 {ADAPTER_OFFSET_M}')
    arm.extend(deepcopy(link) for link in tool.findall('link') if link.attrib['name'] in links)
    plate = arm.find("link[@name='adapter_link']")
    length = ADAPTER_OFFSET_M - ADAPTER_SEAT_M
    # Seat on the rotating flange face, not on the URDF frame origin inside the wrist.
    for role in ('visual', 'collision'):
        seat = ET.SubElement(plate, role, name='er7_flange_seat')
        ET.SubElement(seat, 'origin', xyz=f'0 0 {-length / 2}')
        ET.SubElement(ET.SubElement(seat, 'geometry'), 'cylinder',
                      radius=str(ADAPTER_SEAT_RADIUS_M), length=str(length))
    arm.append(adapter)
    arm.extend(joints)
    for mesh in arm.iter('mesh'):
        path = Path(mesh.attrib['filename'].removeprefix('file://'))
        if not path.is_absolute():
            path = tool_source.parent / path
        mesh.set('filename', str(path.resolve(strict=True)))
    poses = frames(arm)
    if 'graspgen_base' not in poses or not links.issuperset({'rq_left_inner_finger_pad',
                                                          'rq_right_inner_finger_pad'}):
        raise ValueError('Missing tool TCP or contact pads')
    write_xml(arm, destination)
    return np.linalg.solve(poses['flange'], poses['graspgen_base'])


def scene_report(scene, urdf):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(scene))
    if errors := getattr(stage, 'GetCompositionErrors', tuple)():
        raise RuntimeError(str(errors[0]))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('Expected a meter-scale Z-up P1 scene')
    cache = UsdGeom.XformCache()

    def box(path):
        cube = UsdGeom.Cube.Get(stage, path)
        if not cube:
            raise ValueError(f'Missing authored collision box: {path}')
        matrix = np.asarray(cache.GetLocalToWorldTransform(cube.GetPrim()))
        axes = matrix[:3, :3]
        dimensions = np.linalg.norm(axes, axis=1) * cube.GetSizeAttr().Get()
        return dimensions, matrix[3, :3], axes / np.linalg.norm(axes, axis=1)[:, None]

    prefix = '/World/conveyor_module/'
    dimensions, center, axes = box(prefix + 'conveyor_belt/collisions/mesh_0/box')
    parcels = []
    for name in ('parcel_1', 'parcel_2'):
        size, position, rotation = box(prefix + name + '/collisions/mesh_0/box')
        top = np.argmax(np.abs(rotation[:, 2]))
        span = float(np.min(np.delete(size, top)))
        local = (position - center) @ axes.T
        parcels.append(dict(name=name, center_m=position.tolist(), dimensions_m=size.tolist(),
                            minimum_top_opposed_span_m=span, within_aperture=span <= .128,
                            over_feed_footprint=bool(np.all(np.abs(local[:2]) <= dimensions[:2] / 2))))
    base = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(COLLECTED_ARM + '/base_link')))
    limits = []
    root = ET.parse(urdf).getroot()
    for name in ARM_JOINTS:
        joint = UsdPhysics.RevoluteJoint.Get(stage, COLLECTED_ARM + '/joints/' + name)
        limit = root.find(f'joint[@name="{name}"]/limit')
        authored = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
        source = np.rad2deg([float(limit.get('lower')), float(limit.get('upper'))]).tolist()
        if not np.allclose(authored, source, atol=.01, rtol=0.):
            limits.append(dict(joint=name, scene_deg=authored, urdf_deg=source))
    place_size, place_center, place_axes = box(prefix + 'placement_belt/collisions/mesh_0/box')
    return dict(robot_base_m=base[3, :3].tolist(), robot_axes_world=base[:3, :3].tolist(),
                feed_dimensions_m=dimensions.tolist(), feed_center_m=center.tolist(),
                feed_axes_world=axes.tolist(),
                placement_belt=dict(center_m=place_center.tolist(), dimensions_m=place_size.tolist(),
                                    axes_world=place_axes.tolist()),
                authored_rgbd_camera_count=sum(p.IsA(UsdGeom.Camera) for p in stage.Traverse()),
                gripper_aperture_m=.128, parcels=parcels, joint_limit_differences=limits,
                source='Asset geometry only, not runtime perception or collision proof')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.out_dir.resolve()
    arm = extract_assets(ROOT / 'p1.zip', out)
    scene = extract_collected(ROOT / 'Collected_all.zip', out)
    repair_collected_reference(scene)
    urdf = out / 'er7_910_robotiq_sim.urdf'
    flange_to_tcp = build_assembly(arm, urdf)
    report = scene_report(scene, arm)
    report.update(assembly_urdf=str(urdf), flange_to_graspgen_base=flange_to_tcp.tolist(),
                  adapter_offset_m=ADAPTER_OFFSET_M, adapter_seat_m=ADAPTER_SEAT_M,
                  assembly_scope='Simulation prototype, not a verified physical adapter')
    (out / 'asset_preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
