"""Payload/hand state shared by predicted and measured dynamics requests."""
import numpy as np
from .grasp_asset import GRIPPER_JOINTS


def payload_parameters(parameters,hand_joints,tool_from_object,mass,dimensions):
    local=np.asarray(tool_from_object);size=np.asarray(dimensions)
    inertia=np.diag([size[1]**2+size[2]**2,size[0]**2+size[2]**2,
        size[0]**2+size[1]**2])*mass/12.
    result=dict(parameters)
    result['locked_gripper_joint_positions']=dict(zip(GRIPPER_JOINTS,
        np.asarray(hand_joints,dtype=float).tolist()))
    result['payload']=dict(mass_kg=float(mass),tool_frame='graspgen_base',
        com_tool_m=local[:3,3].tolist(),
        inertia_com_tool_kg_m2=(local[:3,:3]@inertia@local[:3,:3].T).tolist())
    return result
