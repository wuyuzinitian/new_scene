"""Separate seven-axis cuRobo asset; source hand covers are reused unchanged."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlparse

import numpy as np
import trimesh
import yaml

from .assets import ROOT, OUTPUT, JOINT_NAMES, prepare, transform, frames, acceleration_limits
from .scene import HOME


def build(directory=OUTPUT):
    directory = Path(directory).resolve()
    manifest = prepare(directory)
    root = ET.parse(manifest['robot_urdf']).getroot()
    reference = ROOT / 'isaaclab_pipeline/config/piper_grasp_convex_clipped.yml'
    source = yaml.safe_load(reference.read_text())['robot_cfg']['kinematics']
    source_spheres = yaml.safe_load(Path(source['collision_spheres']).read_text())['collision_spheres']
    spheres = {name: rows for name, rows in source_spheres.items() if not name.startswith('link')}
    from isaaclab_pipeline.grasp_robot_collision_cover import convex_cell_spheres
    reports = []
    wrist_geometry = {}
    for name in ('base_link', *JOINT_NAMES, 'ee_link'):
        link = root.find(f'link[@name="{name}"]')
        cells = []
        for collision in link.findall('collision'):
            mesh = collision.find('geometry/mesh')
            path = unquote(urlparse(mesh.get('filename')).path)
            vertices = trimesh.load_mesh(path).vertices * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            cover, report = convex_cell_spheres(vertices, spacing=.08)
            t = transform(collision.find('origin'))
            if name in ('base_link', 'joint2', 'joint5', 'joint7'):
                wrist_geometry[name] = (vertices, t)
            for cell in cover:
                cell['center'] = (t[:3, :3] @ cell['center'] + t[:3, 3]).tolist()
            cells.extend(cover)
            reports.append(dict(link=name, **report))
        spheres[name] = cells

    from .collision_cover import refine_wrist_pair
    regression = json.loads(Path(__file__).with_name('collision_regression.json').read_text())
    refinements = {}
    for pair in (('joint5', 'joint7'), ('base_link', 'joint2')):
        states = [HOME] + [row['joints'] for row in regression['cases'] if tuple(row['links']) == pair]
        poses = [frames(root, dict(zip(JOINT_NAMES, q))) for q in states]
        budget = 1023 - 127 - sum(len(v) for k, v in spheres.items() if k not in pair)
        covers, refinement = refine_wrist_pair([wrist_geometry[n][0] for n in pair],
            [np.asarray([p[n] @ wrist_geometry[n][1] for p in poses]) for n in pair], budget)
        refinements['/'.join(pair)] = refinement
        for name, cells in zip(pair, covers):
            t = wrist_geometry[name][1]
            for cell in cells:
                cell['center'] = (t[:3, :3] @ cell['center'] + t[:3, 3]).tolist()
            spheres[name] = cells

    # Welded bodies are one rigid body; adjacent articulated bodies meet at
    # their common bearing. Other arm pairs remain collision checked.
    links = [n.get('name') for n in root.findall('link')]
    group = {name: name for name in links}
    for joint in root.findall('joint'):
        if joint.get('type') != 'fixed':
            continue
        parent, child = [joint.find(tag).get('link') for tag in ('parent', 'child')]
        old, new = group[child], group[parent]
        group = {name: new if value == old else value for name, value in group.items()}
    adjacent = set()
    for joint in root.findall('joint'):
        a, b = [group[joint.find(tag).get('link')] for tag in ('parent', 'child')]
        adjacent.add(frozenset((a, b)))
    ignored = {name: set() for name in spheres}
    for a in spheres:
        for b in spheres:
            if a != b and (group[a] == group[b] or frozenset((group[a], group[b])) in adjacent):
                ignored[a].add(b)
        # Keep the stable hand's internal and distal payload contact policy.
        ignored[a].update(b for b in source['self_collision_ignore'].get(a, []) if b in spheres)
    # The payload is not welded metal; do not inherit arm/mount exclusions.
    for name in ignored:
        if not name.startswith('rq_'):
            ignored[name].discard('graspgen_base')
    ignored['graspgen_base'] = {n for n in source['self_collision_ignore']['graspgen_base'] if n in spheres}

    sphere_count = sum(map(len, spheres.values())) + 127
    if sphere_count >= 1024:
        raise ValueError(f'Native sphere capacity exceeded: {sphere_count}')
    spheres_path = directory / 'litearm_spheres.yml'
    spheres_path.write_text(yaml.safe_dump(dict(collision_spheres=spheres), sort_keys=False))
    cspace = dict(joint_names=list(JOINT_NAMES), retract_config=list(HOME),
        null_space_weight=[1.] * 7, cspace_distance_weight=[2., 2., 1.5, 1.5, 1., .7, .5],
        max_acceleration=min(acceleration_limits(root)), max_jerk=500., position_limit_clip=0.)
    kinematics = dict(use_usd_kinematics=False, urdf_path=manifest['robot_urdf'],
        asset_root_path=str(ROOT / 'robot_assets'), base_link='base_link', ee_link='graspgen_base',
        collision_link_names=list(spheres), link_names=list(spheres),
        collision_spheres=str(spheres_path), collision_sphere_buffer=0.,
        extra_collision_spheres={'graspgen_base': 128},
        self_collision_ignore={n: sorted(v) for n, v in ignored.items()},
        self_collision_buffer={n: 0. for n in spheres},
        lock_joints={'rq_finger_joint': 0.}, cspace=cspace)
    path = directory / 'litearm_grasp.yml'
    path.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=kinematics)), sort_keys=False))
    report = dict(config=str(path), sphere_count_with_payload=sphere_count,
        wrist_refinement=refinements['joint5/joint7'], arm_pair_refinements=refinements,
        arm_covers=reports, tool_spheres_source=source['collision_spheres'],
        acceleration_note='Local URDF acceleration extension used as simulation command cap, not a LiteArm hardware rating',
        joint_acceleration_limits_rad_s2=acceleration_limits(root),
        collision_status='configuration generated; native verification required')
    (directory / 'planner_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return path


if __name__ == '__main__':
    print(build())
