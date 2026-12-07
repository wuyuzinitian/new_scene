"""Conservative grid-cell sphere cover of a source convex collision hull."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull,HalfspaceIntersection,QhullError
from trimesh.nsphere import minimum_nsphere


def convex_cell_spheres(points,spacing=.018,padding_m=.001,include_certificates=False):
    points=np.asarray(points,dtype=np.float64)
    spacing=np.broadcast_to(np.asarray(spacing,dtype=np.float64),(3,))
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or not np.isfinite(points).all() or
            not np.isfinite(spacing).all() or np.min(spacing)<=0. or
            not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Expected finite collision vertices, positive grid spacing and nonnegative padding')
    low,high=points.min(0),points.max(0)
    ratio=(high-low)/spacing
    ratio=np.where(np.isclose(ratio,np.rint(ratio),rtol=0.,atol=1e-12),np.rint(ratio),ratio)
    counts=np.maximum(1,np.ceil(ratio).astype(int))
    widths=(high-low)/counts;half=widths/2
    axes=[np.linspace(a+w/2,b-w/2,n) for a,b,w,n in zip(low,high,widths,counts)]
    centers=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    original_radius=float(np.linalg.norm(half)+padding_m)
    report=dict(protocol='convex_clipped_grid_spheres_v1',grid_cells=len(centers),
        spacing_m=spacing.tolist(),padding_m=float(padding_m),pruned_cells=0,clipped_cells=0,
        fallback_cells=0,unchanged_cells=0,
        coverage='Every source hull/cell intersection is enclosed; only separating-halfspace empty cells are pruned')
    try:
        planes=ConvexHull(points).equations.copy()
    except QhullError:
        report.update(fallback_cells=len(centers),degenerate_hull_aabb_fallback=True)
        return [dict(center=center.tolist(),radius=original_radius) for center in centers],report
    planes/=np.linalg.norm(planes[:,:3],axis=1)[:,None]
    normals=planes[:,:3];span=abs(normals)@half
    cells=[];certificates=[]
    for center in centers:
        distances=normals@center+planes[:,3]
        if np.max(distances-span)>1e-9:
            report['pruned_cells']+=1
            continue
        active=distances+span>=-1e-10
        fitted_center=center;radius=original_radius;vertices=None;fallback=False
        if np.any(active):
            # Clip in cell-local coordinates to keep the LP and hull arithmetic
            # well conditioned for metre-scale assets with millimetre features.
            matrix=np.vstack((normals[active],np.eye(3),-np.eye(3)))
            offset=np.r_[distances[active],-half,-half]
            try:
                result=linprog([0.,0.,0.,-1.],A_ub=np.column_stack((matrix,np.linalg.norm(matrix,axis=1))),
                    b_ub=-offset,bounds=[(None,None)]*3+[(0.,None)],method='highs')
                if not result.success or result.x[3]<=1e-9:
                    raise ValueError('Degenerate clipped cell')
                vertices=HalfspaceIntersection(np.column_stack((matrix,offset)),result.x[:3]).intersections
                if (len(vertices)<4 or not np.isfinite(vertices).all() or
                        np.max(vertices@matrix.T+offset)>1e-8):
                    raise ValueError('Clipped-cell reconstruction failed')
                try:
                    candidate,_=minimum_nsphere(vertices)
                except (ValueError,QhullError,np.linalg.LinAlgError):
                    candidate=vertices.mean(0)
                if not np.isfinite(candidate).all():
                    raise ValueError('Nonfinite fitted sphere')
                required=float(np.linalg.norm(vertices-candidate,axis=1).max()+padding_m)
                if required<original_radius:
                    fitted_center=center+candidate;radius=required
                    report['clipped_cells']+=1
                else:
                    report['unchanged_cells']+=1
            except (ValueError,QhullError):
                # Never drop a numerically difficult cell or shrink its cover.
                fallback=True;vertices=None;report['fallback_cells']+=1
        else:
            report['unchanged_cells']+=1
        cells.append(dict(center=fitted_center.tolist(),radius=radius))
        if include_certificates:
            certificates.append(dict(cell_center=center.tolist(),cell_half_width=half.tolist(),
                sphere_center=fitted_center.tolist(),sphere_radius=radius,fallback=fallback,
                clipped_vertices=None if vertices is None else (vertices+center).tolist()))
    report.update(sphere_count=len(cells),original_radius_m=original_radius,
        summed_sphere_volume_m3=float(sum(4*np.pi/3*cell['radius']**3 for cell in cells)))
    if include_certificates:report['certificates']=certificates
    return cells,report
