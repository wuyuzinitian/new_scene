"""Explicit sensor/model/robot frame conversions, without grasp pose refinement."""
import numpy as np

from .geometry import invert_transform


def model_frame_to_robot(frame,camera_to_robot,robot_to_world):
    camera_to_robot=np.asarray(camera_to_robot,dtype=float)
    robot_to_world=np.asarray(robot_to_world,dtype=float)
    for pose in (camera_to_robot,robot_to_world):
        if (pose.shape!=(4,4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3],[0.,0.,0.,1.],atol=1e-8,rtol=0.) or
                not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-6,rtol=0.) or
                not np.isclose(np.linalg.det(pose[:3,:3]),1.,atol=1e-6,rtol=0.)):
            raise ValueError('Model frame conversion requires calibrated rigid transforms')
    if frame=='camera':return camera_to_robot.copy()
    if frame=='robot':return np.eye(4)
    if frame=='world':return invert_transform(robot_to_world)
    raise ValueError('Unknown GraspGen model input frame')


def transform_points(points,pose):
    points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Expected finite model points in metres')
    return points@pose[:3,:3].T+pose[:3,3]
