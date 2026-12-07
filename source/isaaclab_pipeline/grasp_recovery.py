"""Local recovery pose proposals, with no collision exemptions or execution."""
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import matrix_to_quat_wxyz


def oriented_recovery_goals(position,rotation,world_up_robot):
    position=np.asarray(position,dtype=float);rotation=np.asarray(rotation,dtype=float)
    up=np.asarray(world_up_robot,dtype=float)
    if (position.shape!=(3,) or rotation.shape!=(3,3) or up.shape!=(3,) or
            not all(np.isfinite(value).all() for value in (position,rotation,up)) or
            np.linalg.norm(up)<1e-12 or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-8) or
            not np.isclose(np.linalg.det(rotation),1.,atol=1e-8)):
        raise ValueError('Recovery proposals require a finite pose and world-up direction')
    up=up/np.linalg.norm(up)
    directions=[-rotation[:,2],up,rotation[:,1],-rotation[:,1]]
    for vector in (-rotation[:,2]+up,np.r_[-position[:2],0.]):
        if np.linalg.norm(vector)>1e-8:
            directions.append(vector/np.linalg.norm(vector))
    inward=np.r_[-position[:2],0.]
    if np.linalg.norm(inward)>1e-8:
        inward=inward/np.linalg.norm(inward)
        if np.linalg.norm(inward+up)>1e-8:
            directions.append((inward+up)/np.linalg.norm(inward+up))
    offsets=[np.zeros(3)]+[distance*direction for distance in (.005,.01,.015,.02,.03,.04,.06,.10,.15)
        for direction in directions]
    goals=[]
    for degrees in (5.,-5.,10.,-10.):
        for axis in ('x','y','z'):
            attitude=rotation@Rotation.from_euler(axis,degrees,degrees=True).as_matrix()
            quat=matrix_to_quat_wxyz(attitude)
            for offset in offsets:
                goals.append(dict(position_robot_m=position+offset,quaternion_wxyz=quat,
                    rotation_axis_tool=axis,rotation_delta_deg=degrees,offset_robot_m=offset))
    return goals
