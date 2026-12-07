"""Export a portable, base-rooted Piper tool description for integration."""
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET
import zipfile

from isaaclab_pipeline.piper_asset import (
    PIPER_SOURCE_URDF, PIPER_TOOL_DIR, REPO_DIR, ensure_piper_scene2_urdf,
)


def export(output_dir=None):
    output = Path(output_dir or REPO_DIR / 'exports/piper_hpe4_130mm')
    output.mkdir(parents=True, exist_ok=True)
    source = ensure_piper_scene2_urdf()
    root = ET.parse(source).getroot()
    root.set('name', 'piper_hpe4_130mm')
    # Hardware installation belongs in the application's world-to-base TF,
    # never in the robot's intrinsic kinematic chain.
    for node in list(root):
        if node.get('name') in ('base_footprint', 'piper_mount_joint'):
            root.remove(node)
    omitted_inertials = []
    for name in ('ee_link', 'ee_suction_link'):
        link = root.find(f"./link[@name='{name}']")
        inertial = link.find('inertial')
        if inertial is not None:
            omitted_inertials.append(name)
            link.remove(inertial)

    files = set()
    for element in root.iter('mesh'):
        path = Path(unquote(urlparse(element.get('filename')).path))
        group = 'tool' if path.parent == PIPER_TOOL_DIR else 'arm'
        relative = Path('meshes') / group / path.name
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        element.set('filename', relative.as_posix())
        files.add(relative.as_posix())
    urdf = output / 'piper_hpe4_130mm.urdf'
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(urdf, encoding='utf-8', xml_declaration=True)
    files.add(urdf.name)

    # Check exact source joint contracts and a connected tree, not just XML.
    reference = ET.parse(PIPER_SOURCE_URDF).getroot()
    for index in range(1, 7):
        name = f'joint{index}'
        actual = root.find(f"./joint[@name='{name}']")
        original = reference.find(f"./joint[@name='{name}']")
        assert actual.attrib == original.attrib
        for field in ('origin', 'parent', 'child', 'axis', 'limit'):
            assert actual.find(field).attrib == original.find(field).attrib, (name, field)
    links = {link.get('name') for link in root.findall('link')}
    children = [joint.find('child').get('link') for joint in root.findall('joint')]
    assert len(children) == len(set(children))
    assert links - set(children) == {'base_link'}
    reached = {'base_link'}
    while True:
        expanded = reached | {j.find('child').get('link') for j in root.findall('joint')
                              if j.find('parent').get('link') in reached}
        if expanded == reached:
            break
        reached = expanded
    assert reached == links
    assert len(root.findall("./joint[@type='revolute']")) == 6
    assert all((output / m.get('filename')).is_file() for m in root.iter('mesh'))

    for src, name in [(PIPER_TOOL_DIR / 'manifest.json', 'tool_geometry_manifest.json'),
                      (PIPER_SOURCE_URDF.parent / 'SOURCE.md', 'ARM_SOURCE.md'),
                      (PIPER_TOOL_DIR / 'piper_complete_assembly.png', 'assembly_preview.png')]:
        shutil.copy2(src, output / name)
        files.add(name)
    readme = '''# Piper + L bracket + exposed rod + HPE4 suction cup

Entry: `piper_hpe4_130mm.urdf`. All required meshes are bundled with relative
paths; resolve them relative to this directory, not the caller's working
directory. Units: metres, radians, kilograms. Root: `base_link`.

## Frames and geometry

- `joint1`..`joint6`: original supplied Piper origins, axes and limits, unchanged.
- `link6`: original robot terminal flange frame.
- `ee_link`: bracket/tool reference, 25 mm along flange +Z, approximately
  identity rotation relative to link6 (original convention retained).
- `ee_suction_link`: visual suction lip centre, +155 mm along ee_link +X.
  Tool +X points toward the contact surface; its outward surface normal is -X.
- Chain: flange -> L bracket clamped between two simplified 7 mm nuts ->
  42 mm visible cylinder, diameter 20 mm -> cup. User dimension: bracket outer
  face to suction lip is exactly 130 mm. Thread hidden inside the bracket and
  nuts is not rendered. Spring travel and thread detail are not modeled. This is a simplified
  assembly interpretation, NOT a measurement of actual installed engagement.
- No world frame, table, 220 mm simulation mount offset, camera, or gripper
  controller. Supply measured world/base and camera/base calibration separately.
- Tool components share a rigid ee_link; they are not actuated joints.

## Integration limits

This is a geometry/kinematics description, not a ready-to-run robot driver.
No ROS control transmissions, controller configuration or vacuum I/O is included.
Tool inertials have been omitted because previous values were simulation
assumptions. Measure combined payload mass, centre of mass and inertia before
dynamics/control use; omission must NOT be interpreted as zero physical payload.
Arm inertials and speed/effort limits are copied from the supplied URDF, not
independently certified limits for your hardware or payload.
Collision geometry is conservative (rigid cup hull and bracket plates), not
a compliant suction seal model. Calibrate actual flange-to-TCP, joint zero
offsets and mounting before using it for hardware motion. This tool revision
has not passed complete eight-parcel sorting acceptance.

Validation: XML/tree, six source joint contracts and all mesh references checked.
The accompanying checksum manifest identifies the exported files.
'''
    (output / 'README.md').write_text(readme)
    files.add('README.md')
    manifest = {
        'source_generated_urdf_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'root_link': 'base_link', 'tcp_link': 'ee_suction_link',
        'simulation_mount_removed_m': .220,
        'uncalibrated_tool_inertials_omitted': omitted_inertials,
        'validation': {'connected_tree': True, 'source_joint_contracts_unchanged': True,
                       'mesh_references_resolve': True, 'hardware_motion_validated': False},
        'sha256': {f: hashlib.sha256((output / f).read_bytes()).hexdigest() for f in sorted(files)},
    }
    (output / 'export_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    files.add('export_manifest.json')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as handle:
        for name in sorted(files):
            handle.write(output / name, f'{output.name}/{name}')
    print(json.dumps({'urdf': str(urdf), 'archive': str(archive),
                      'mesh_count': len(list(output.glob('meshes/*/*.stl'))),
                      'validation': manifest['validation']}, indent=2))
    return output


if __name__ == '__main__':
    export()
