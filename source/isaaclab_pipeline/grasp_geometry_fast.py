"""Conservative spatial broad phase for the unchanged RGB-D OBB predicate."""
import numpy as np

from .perception_geometry import points_inside_oriented_boxes as exact_inside


def points_inside_oriented_boxes(points_robot_m, boxes, margin_m=0.0):
    points=np.asarray(points_robot_m,dtype=np.float64)
    margin=float(margin_m)
    # Keep legacy validation/NaN behavior outside the finite deployment domain.
    if (points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all() or
            not np.isfinite(margin) or margin<0.):
        return exact_inside(points,boxes,margin)
    inside=np.zeros(len(points),dtype=bool)
    order=np.argsort(points[:,0],kind='stable')
    x=points[order,0]
    for box in boxes:
        center=np.asarray(box['center'],dtype=float)
        dims=np.asarray(box['dimensions'],dtype=float)
        quat=np.asarray(box['quaternion_wxyz'],dtype=float)
        if (center.shape!=(3,) or dims.shape!=(3,) or quat.shape!=(4,) or
                not np.isfinite(center).all() or not np.isfinite(dims).all() or
                not np.isfinite(quat).all() or np.any(dims<=0.) or np.linalg.norm(quat)==0.):
            inside|=exact_inside(points,[box],margin)
            continue
        # The OBB is contained in this orientation-independent cube. Inflate
        # only the broad phase for roundoff; the final gap is unchanged.
        radius=np.linalg.norm(dims*.5+margin)
        pad=64*np.finfo(float).eps*max(1.,radius,float(np.max(abs(center))))
        low=center-radius-pad;high=center+radius+pad
        first,last=np.searchsorted(x,[low[0],high[0]],side='left')
        ids=order[first:last]
        if not len(ids):continue
        selected=points[ids]
        keep=(~inside[ids]) & (selected[:,1]>=low[1]) & (selected[:,1]<=high[1])
        keep&=(selected[:,2]>=low[2]) & (selected[:,2]<=high[2])
        ids=ids[keep]
        if len(ids):inside[ids]|=exact_inside(points[ids],[box],margin)
    return inside
