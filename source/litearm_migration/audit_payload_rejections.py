"""Offline source-convex intersection audit of recorded payload rejections."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from .kinematics import LiteArmKinematics
from .runtime_assets import URDF


def pose(box):
    result = np.eye(4)
    w, x, y, z = box['quaternion_wxyz']
    result[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
    result[:3, 3] = box['center']
    return result


def intersection_radius(a, b):
    planes = np.concatenate([ConvexHull(a).equations, ConvexHull(b).equations])
    normals, offsets = planes[:, :3], planes[:, 3]
    result = linprog([0., 0., 0., -1.],
        A_ub=np.c_[normals, np.linalg.norm(normals, axis=1)], b_ub=-offsets,
        bounds=[(None, None)]*4, method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x[3])


def audit(directory, rejected):
    world = json.loads((directory/'source_loaded_failure_world.json').read_text())
    covers = json.loads((directory.parents[1]/'parcel_collision_covers.json').read_text())['covers']
    boxes = {b['name']: b for b in world['boxes']}
    shapes = {}
    for name, box in boxes.items():
        vertices = np.asarray(trimesh.load_mesh(covers[str(box['index'])]['source_obj']).vertices)*.001
        scale = np.asarray(box['dimensions'])/np.ptp(vertices, axis=0)
        centered = (vertices-(vertices.min(0)+vertices.max(0))*.5)*scale
        shapes[name] = centered[ConvexHull(centered).vertices]
    fk = LiteArmKinematics(URDF)
    target = world['target']['name']
    local = np.linalg.inv(fk.fk(world['arm_q']))@pose(world['target'])
    results = []
    for line in rejected.read_text().splitlines():
        for sample in json.loads(line)['samples']:
            carried = fk.fk(sample['joints'])@local
            a = shapes[target]@carried[:3, :3].T+carried[:3, 3]
            for pair in sample['world_overlaps']:
                other = pair['obstacle']
                if pair['link'] != 'graspgen_base' or other not in boxes:
                    continue
                transform = pose(boxes[other])
                b = shapes[other]@transform[:3, :3].T+transform[:3, 3]
                radius = intersection_radius(a, b)
                results.append(dict(**pair, intersection_ball_radius_m=radius,
                    source_convex_intersection=radius > 1e-7,
                    source_convex_disjoint=radius < -1e-7))
    return dict(records=results, scope='Source convex hulls at archived measured attachment; '
        'positive radius proves convex intersection, not arbitrary nonconvex mesh overlap.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('rejected', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.directory, args.rejected)
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))
