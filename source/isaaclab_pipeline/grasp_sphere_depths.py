"""Fuse distance arithmetic without changing the shared Piper collision module."""
import os
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from .contact_escape import obstacle_sphere_penetrations

try:
    from numba import njit
except ImportError:
    njit=None


def _distance_depths(local,radii,half):
    result=np.empty(radii.shape,dtype=np.float64)
    for state in range(local.shape[0]):
        for sphere in range(local.shape[1]):
            if radii[state,sphere]<=0.:
                result[state,sphere]=-np.inf
                continue
            x=abs(local[state,sphere,0])-half[0]
            y=abs(local[state,sphere,1])-half[1]
            z=abs(local[state,sphere,2])-half[2]
            a=max(x,0.);b=max(y,0.);c=max(z,0.)
            outside=np.sqrt((a*a+b*b)+c*c)
            inside=min(max(max(x,y),z),0.)
            result[state,sphere]=radii[state,sphere]-(outside+inside)
    return result


try:
    _kernel=None if njit is None else njit(cache=True,nogil=True,fastmath=False)(_distance_depths)
except (RuntimeError,OSError):
    _kernel=None


def sphere_box_depths(spheres,inverse_pose,dimensions):
    if _kernel is None or os.environ.get('GRASP_FUSED_SPHERE_DEPTHS','1')!='1':
        return obstacle_sphere_penetrations(spheres,inverse_pose,dimensions)
    spheres=np.asarray(spheres,dtype=np.float64)
    if spheres.ndim!=3 or not np.isfinite(spheres).all():
        return obstacle_sphere_penetrations(spheres,inverse_pose,dimensions)
    inverse=np.asarray(inverse_pose,dtype=np.float64)
    # Keep the exact original NumPy transform; do not fuse/reassociate its dot.
    rotation=Rotation.from_quat(inverse[[4,5,6,3]]).as_matrix()
    local=spheres[...,:3]@rotation.T+inverse[:3]
    half=np.asarray(dimensions[:3],dtype=np.float64)/2
    if not np.isfinite(local).all() or not np.isfinite(half).all():
        return obstacle_sphere_penetrations(spheres,inverse_pose,dimensions)
    return _kernel(local,spheres[...,3],half)


def warm_sphere_depths():
    global _kernel
    if _kernel is not None and os.environ.get('GRASP_FUSED_SPHERE_DEPTHS','1')=='1':
        # Match the strided radius view of real (states,spheres,4) batches.
        try:
            sphere_box_depths(np.ones((2,2,4)),[0.,0.,0.,1.,0.,0.,0.],[1.,1.,1.])
        except Exception as error:
            _kernel=None
            warnings.warn(f'Optional sphere-depth JIT unavailable; using original collision arithmetic: {error}',
                RuntimeWarning)
