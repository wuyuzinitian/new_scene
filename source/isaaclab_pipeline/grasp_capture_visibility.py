"""Camera-ray clearance against the calibrated static pickup footprint."""
import numpy as np


def clear_of_pickup_view(points_world, camera_world, slope_x, half_width,
                         belt_top, slope_angle, margin=.02, observed_bounds=None):
    points=np.asarray(points_world,dtype=float)
    camera=np.asarray(camera_world,dtype=float)
    if points.shape!=(8,3) or camera.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(camera).all():
        return False
    # Project the convex box along camera rays onto the inclined support plane.
    # This is geometry arithmetic, not a simulator raycast or GT parcel query.
    normal=np.array([np.tan(slope_angle),0.,1.])
    rays=points-camera
    denominator=rays@normal
    if np.any(abs(denominator)<1e-9):return False
    t=(belt_top-camera@normal)/denominator
    if np.all(t<1.):return True
    if np.any(t<=0.):return False
    projected=camera+t[:,None]*rays
    low=projected[:,:2].min(0);high=projected[:,:2].max(0)
    if observed_bounds is not None:
        bounds=np.asarray(observed_bounds,dtype=float)
        if bounds.shape!=(2,2) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]):
            return False
        return bool(np.any(high<bounds[0]-margin) or np.any(low>bounds[1]+margin))
    return bool(high[0]<slope_x[0]-margin or low[0]>slope_x[1]+margin or
                high[1]<-half_width-margin or low[1]>half_width+margin)


def observed_pickup_bounds(points_world,camera_world,belt_top,slope_angle):
    """Support-plane envelope of ALL observed objects, including held occluder."""
    points=np.asarray(points_world,dtype=float);camera=np.asarray(camera_world,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<8 or camera.shape!=(3,) or
            not np.isfinite(points).all() or not np.isfinite(camera).all()):return None
    normal=np.array([np.tan(slope_angle),0.,1.]);rays=points-camera
    denominator=rays@normal
    if np.any(abs(denominator)<1e-9):return None
    scale=(belt_top-camera@normal)/denominator
    if np.any(scale<=0.):return None
    projected=camera+scale[:,None]*rays
    bounds=np.stack([projected[:,:2].min(0),projected[:,:2].max(0)])
    return bounds if np.all(bounds[1]>bounds[0]) else None
