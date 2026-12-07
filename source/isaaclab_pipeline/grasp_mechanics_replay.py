"""Recorded geometry for an isolated hand test, never a task control input."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .geometry import pose_matrix
from .grasp_asset import URDF,link_poses
from .piper_asset import PIPER_ARM_JOINT_NAMES


def recorded_hand_context(cycle):
    cycle=Path(cycle).resolve()
    paths={name:cycle/name for name in ('selected_grasp.json','planning_world.json','closure.json')}
    records={name:json.loads(path.read_text()) for name,path in paths.items()}
    selected=records['selected_grasp.json'];world=records['planning_world.json']
    closure=records['closure.json'];target=selected['target']
    names={box['name']:box for box in world['boxes']}
    if target['name'] not in names or names[target['name']]['index']!=target['index']:
        raise ValueError('Selected target does not bind the recorded scene')
    q=np.asarray(closure['arm_before_close']['measured_joints_rad'],dtype=float)
    if q.shape!=(6,) or not np.isfinite(q).all():
        raise ValueError('Finite measured pre-closure arm state required')
    frame=np.asarray(world['robot_frame_world_m'],dtype=float)
    local=link_poses(ET.parse(URDF).getroot(),dict(zip(PIPER_ARM_JOINT_NAMES,q)))
    palm=frame@local['rq_robotiq_140_base_link']
    grasp=frame@local['graspgen_base']
    objects=[]
    for box in world['boxes']:
        pose=frame@pose_matrix(box['center'],box['quaternion_wxyz'])
        if box['name']==target['name']:
            pose[:3,3]=closure['initial_target_position_world_m']
        objects.append(dict(box,pose_world_m=pose))
    static=[dict(box,pose_world_m=frame@pose_matrix(box['center'],box['quaternion_wxyz']))
        for box in world['static_boxes'] if box['name']!='ground']
    return dict(cycle_dir=str(cycle),target_name=target['name'],target_index=target['index'],
        palm_world_m=palm,grasp_world_m=grasp,objects=objects,static=static,
        provenance={name:dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for name,path in paths.items()},
        limitations=['Recorded target translation is measured immediately before closure; '
            'target orientation and neighbouring geometry are from the planning snapshot',
            'Neighbours are frozen fixture supports, not a dynamic eight-parcel replay',
            'Slider mount and official fixture drives are not the Piper arm/controller'])


def translate_context_pose(pose,palm_world,new_palm_world):
    """Preserve gravity and attitude: fixture copies may only translate."""
    pose=np.asarray(pose,dtype=float);old=np.asarray(palm_world,dtype=float)
    new=np.asarray(new_palm_world,dtype=float)
    if not np.allclose(old[:3,:3],new[:3,:3],rtol=0.,atol=1e-6):
        raise ValueError('A recorded gravity fixture must retain its world attitude')
    result=pose.copy();result[:3,3]+=new[:3,3]-old[:3,3]
    return result
