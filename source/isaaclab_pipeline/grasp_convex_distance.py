"""Native GJK proposes an axis; source support projections certify clearance."""
from threading import RLock
from weakref import WeakKeyDictionary

import numpy as np

try:
    import fcl
except ImportError:
    fcl=None

_GEOMETRIES=WeakKeyDictionary()
_LOCK=RLock()
# No projected gap exceeds the true hull distance; GJK's distance is trusted
# only to rule out certification, never to certify clearance.
NATIVE_DISTANCE_TOLERANCE_M=1e-5


def native_support_gap(first,second,center,rotation):
    result=native_distance_and_support_gap(first,second,center,rotation)
    return None if result is None else result[1]


def native_distance_and_support_gap(first,second,center,rotation):
    if fcl is None:return None
    def geometry(probe):
        with _LOCK:
            cached=_GEOMETRIES.get(probe)
            if cached is None:
                faces=np.c_[np.full(len(probe.triangles),3,dtype=np.int64),probe.triangles].ravel()
                cached=fcl.Convex(probe.vertices,len(probe.triangles),faces)
                _GEOMETRIES[probe]=cached
            return cached
    a=fcl.CollisionObject(geometry(first))
    b=fcl.CollisionObject(geometry(second),fcl.Transform(rotation,center))
    result=fcl.DistanceResult()
    distance=fcl.distance(a,b,fcl.DistanceRequest(enable_nearest_points=True),result)
    if not np.isfinite(distance):return np.inf,-np.inf
    if distance<=0.:return float(distance),-np.inf
    nearest=np.asarray(result.nearest_points,dtype=float)
    if nearest.shape!=(2,3) or not np.isfinite(nearest).all():return float(distance),-np.inf
    axis=nearest[1]-nearest[0];length=float(np.linalg.norm(axis))
    if length<=1e-12:return float(distance),-np.inf
    axis/=length
    low=first.vertices@axis
    high=(second.vertices@rotation.T+center)@axis
    return float(distance),float(max(low.min()-high.max(),high.min()-low.max()))
