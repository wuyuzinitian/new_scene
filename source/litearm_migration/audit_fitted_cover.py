"""Replay archived self-overlap states against the current fitted spheres."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .assets import JOINT_NAMES, frames
from .runtime_assets import CONFIG, URDF


def audit(path):
    config = yaml.safe_load(CONFIG.read_text())['robot_cfg']['kinematics']
    cells = yaml.safe_load(Path(config['collision_spheres']).read_text())['collision_spheres']
    root = ET.parse(URDF).getroot()
    rows = []
    for record in json.loads(Path(path).read_text())['records']:
        a, b = record['links']
        assert b not in config['self_collision_ignore'][a]
        pose = frames(root, dict(zip(JOINT_NAMES, record['joints'])))
        xyz = [np.asarray([s['center'] for s in cells[n]])@pose[n][:3, :3].T+pose[n][:3, 3] for n in (a, b)]
        radius = [np.asarray([s['radius'] for s in cells[n]]) for n in (a, b)]
        gap = float((np.linalg.norm(xyz[0][:, None]-xyz[1][None], axis=-1)
                     -radius[0][:, None]-radius[1][None]).min())
        rows.append(dict(links=[a, b], joints=record['joints'], sphere_gap_m=gap,
                         previous_overlap_m=record['sphere_overlap_m']))
    return dict(total=len(rows), remaining_overlaps=sum(r['sphere_gap_m'] < 0 for r in rows),
                minimum_gap_m=min(r['sphere_gap_m'] for r in rows), records=rows,
                scope='Archived pair regression only, not all joint space or full task acceptance.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = audit(args.input)
    Path(args.out).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}))
    if result['remaining_overlaps']:
        raise SystemExit(1)
