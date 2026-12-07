"""Certify separation of recorded arm self-collision pairs using source hulls."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlparse

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
import trimesh

from .assets import frames, transform
from .runtime_assets import URDF


def separation(a, b):
    # A positive support-plane gap proves disjoint source convex hulls.
    matrix = np.vstack([np.c_[-a, np.ones(len(a)), np.ones(len(a))],
                        np.c_[b, -np.ones(len(b)), np.ones(len(b))]])
    result = linprog([0., 0., 0., 0., -1.], A_ub=matrix, b_ub=np.zeros(len(matrix)),
                     bounds=[(-1., 1.)]*3+[(None, None), (0., None)], method='highs')
    if not result.success or np.linalg.norm(result.x[:3]) < 1e-10:
        return 0.
    normal = result.x[:3]/np.linalg.norm(result.x[:3])
    return float(np.min(a@normal)-np.max(b@normal))


def audit(path):
    root = ET.parse(URDF).getroot()
    cache = {}
    def vertices(name):
        if name not in cache:
            rows = []
            for collision in root.find(f'link[@name="{name}"]').findall('collision'):
                mesh = collision.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Arm diagnostic requires source mesh')
                points = trimesh.load_mesh(unquote(urlparse(mesh.get('filename')).path)).vertices
                points = points*np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                pose = transform(collision.find('origin'))
                rows.extend(points@pose[:3, :3].T+pose[:3, 3])
            values = np.asarray(rows)
            cache[name] = values[ConvexHull(values).vertices]
        return cache[name]
    records, seen = [], set()
    for line in Path(path).read_text().splitlines():
        for sample in json.loads(line)['samples']:
            poses = frames(root, dict(zip(sample['joint_names'], sample['joints'])))
            for pair in sample['self_overlaps']:
                key = (tuple(pair['links']), tuple(sample['joints']))
                if key in seen:
                    continue
                seen.add(key)
                shapes = [vertices(n)@poses[n][:3, :3].T+poses[n][:3, 3] for n in pair['links']]
                gap = separation(*shapes)
                records.append(dict(**pair, joints=sample['joints'], source_hull_gap_m=gap,
                                    certified_false_sphere_overlap=gap > 1e-7))
    return dict(input=str(path), robot_urdf=str(URDF), records=records,
                policy='Positive gap certifies separation; zero does not prove real mesh collision.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    result = audit(args.input)
    Path(args.out).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(samples=len(result['records']),
        certified_false_overlaps=sum(r['certified_false_sphere_overlap'] for r in result['records']))))
