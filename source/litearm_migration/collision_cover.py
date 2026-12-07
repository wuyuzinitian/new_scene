"""Refine coarse arm cells across poses; keep the source hull fully covered."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from isaaclab_pipeline.grasp_robot_collision_cover import convex_cell_spheres


def clipped_vertices(vertices, center, half):
    planes = ConvexHull(vertices).equations
    matrix = np.vstack((planes[:, :3], np.eye(3), -np.eye(3)))
    offset = np.r_[planes[:, :3] @ center + planes[:, 3], -half, -half]
    fit = linprog([0., 0., 0., -1.],
        A_ub=np.c_[matrix, np.linalg.norm(matrix, axis=1)], b_ub=-offset,
        bounds=[(None, None)] * 3 + [(0., None)], method='highs')
    if not fit.success or fit.x[3] < 1e-10:
        raise ValueError('Cannot certify arm-cell subdivision')
    return HalfspaceIntersection(np.c_[matrix, offset], fit.x[:3]).intersections + center


def refine_wrist_pair(vertices, world_frames, sphere_budget):
    """Only fitting changes; no radius shrinking or link-pair exclusions."""
    covers, regions = [], []
    for points in vertices:
        cells, report = convex_cell_spheres(points, spacing=.08, include_certificates=True)
        covers.append(cells)
        regions.append([clipped_vertices(points, np.asarray(c['cell_center']),
            np.asarray(c['cell_half_width'])) for c in report['certificates']])
    iterations = 0
    while True:
        transforms = [np.asarray(t).reshape(-1, 4, 4) for t in world_frames]
        centers = [np.einsum('pj,nij->npi', np.asarray([c['center'] for c in cells]), t[:, :3, :3])
                   + t[:, None, :3, 3] for cells, t in zip(covers, transforms)]
        radii = [np.asarray([c['radius'] for c in cells]) for cells in covers]
        penetration = radii[0][None, :, None] + radii[1][None, None, :] - np.linalg.norm(
            centers[0][:, :, None] - centers[1][:, None, :], axis=-1)
        if penetration.max() <= 0.:
            return covers, dict(refinement_steps=iterations,
                home_pair_sphere_gap_m=float(-penetration[0].max()),
                fitted_pose_count=len(transforms[0]),
                minimum_fitted_pose_gap_m=float(-penetration.max()),
                sphere_count=sum(map(len, covers)),
                coverage='Exact convex-hull/cell subdivision; each child has a conservative enclosing sphere')
        _, i, j = np.unravel_index(np.argmax(penetration), penetration.shape)
        if iterations >= 100:
            raise ValueError('Arm cover refinement did not converge')
        candidates = []
        # Split the cell along the axis that most reduces its worst overlap.
        # A longest-axis split can waste the sphere budget away from the gap.
        for side, index in ((0, i), (1, j)):
            region = regions[side][index]
            widths = np.ptp(region, axis=0)
            for axis in range(3):
                spacing = widths*(1.+1e-9)
                spacing[axis] *= .5
                if np.min(spacing) <= 1e-7:
                    continue
                children, report = convex_cell_spheres(region, spacing=spacing, include_certificates=True)
                if sum(map(len, covers))-1+len(children) > sphere_budget:
                    continue
                t = transforms[side]
                xyz = np.einsum('pj,nij->npi', np.asarray([c['center'] for c in children]), t[:, :3, :3])+t[:, None, :3, 3]
                r = np.asarray([c['radius'] for c in children])
                other = 1-side
                overlap = r[None, :, None]+radii[other][None, None, :]-np.linalg.norm(
                    xyz[:, :, None]-centers[other][:, None, :], axis=-1)
                candidates.append((float(overlap.max()), len(children), side, index, children, report))
        if not candidates:
            raise ValueError('Arm refinement cannot fit native sphere budget')
        _, _, side, index, children, report = min(candidates, key=lambda row: row[:2])
        region = regions[side][index]
        regions[side][index:index + 1] = [clipped_vertices(region,
            np.asarray(c['cell_center']), np.asarray(c['cell_half_width']))
            for c in report['certificates']]
        covers[side][index:index + 1] = children
        iterations += 1
