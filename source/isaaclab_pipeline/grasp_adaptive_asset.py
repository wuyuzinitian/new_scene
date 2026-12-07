"""Official adaptive-hand reference and isolated rigid-hand comparison asset."""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .grasp_asset import URDF

OFFICIAL_HAND_URI=('https://omniverse-content-production.s3-us-west-2.amazonaws.com/'
    'Assets/Isaac/5.1/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd')


def evaluate_lift_fixture(trace,name):
    """Require unsupported physical lift/hold and a real post-opening drop."""
    before=[row[name] for row in trace if 2.3<row['time_s']<2.8]
    hold=[row[name] for row in trace if 4.<row['time_s']<4.7]
    after=[row[name] for row in trace if row['time_s']>5.8]
    if not before or not hold or not after:
        raise ValueError('Incomplete lift fixture trace')
    fields=('object_position_world_m','palm_position_world_m','object_quaternion_wxyz',
        'palm_quaternion_wxyz','distal_normal_forces_world_n','normal_forces_world_n','support_force_world_n')
    if any(not np.isfinite(row[field]).all() for row in before+hold+after for field in fields):
        raise ValueError('Nonfinite lift fixture evidence')
    def relative(row):
        palm=Rotation.from_quat(np.roll(row['palm_quaternion_wxyz'],-1))
        obj=Rotation.from_quat(np.roll(row['object_quaternion_wxyz'],-1))
        delta=np.asarray(row['object_position_world_m'])-row['palm_position_world_m']
        return palm.inv().apply(delta),palm.inv()*obj
    reference,orientation=relative(before[-1])
    offsets=[relative(row) for row in hold]
    slip=max(np.linalg.norm(position-reference) for position,_ in offsets)
    angle=max((orientation.inv()*rotation).magnitude() for _,rotation in offsets)
    initial=np.mean([row['object_position_world_m'] for row in before],axis=0)
    heights=np.asarray([row['object_position_world_m'][2] for row in hold])
    palm_initial=np.mean([row['palm_position_world_m'][2] for row in before])
    palm_rise=float(min(row['palm_position_world_m'][2] for row in hold)-palm_initial)
    bilateral=np.asarray([np.all(np.linalg.norm(row['distal_normal_forces_world_n'],axis=1)>.1) for row in hold])
    support=max(np.linalg.norm(row['support_force_world_n']) for row in hold)
    rise=float(heights.min()-initial[2])
    drop=float(heights.mean()-np.mean([row['object_position_world_m'][2] for row in after]))
    released=max(np.linalg.norm(row['normal_forces_world_n'],axis=1).max() for row in after)
    return dict(minimum_object_rise_m=rise,minimum_palm_rise_m=palm_rise,
        maximum_relative_position_slip_m=float(slip),maximum_relative_rotation_slip_rad=float(angle),
        held_distal_bilateral_fraction=float(bilateral.mean()),maximum_hold_support_force_n=float(support),
        release_drop_m=drop,maximum_released_contact_force_n=float(released),
        lift_hold_release_pass=bool(rise>=.10 and palm_rise>=.10 and slip<=.035 and angle<=.35 and
            bilateral.mean()>=.9 and support<=.1 and drop>=.08 and released<=.5))


def write_parallel_hand_fixture(destination):
    """Copy the current hand only; never alter the task assembly or source meshes."""
    source=ET.parse(URDF).getroot();root=ET.Element('robot',name='rigid_robotiq_comparison_fixture')
    links={'rq_robotiq_140_base_link'}
    pending=True
    while pending:
        pending=False
        for joint in source.findall('joint'):
            child=joint.find('child').get('link')
            if joint.find('parent').get('link') in links and child.startswith('rq_') and child not in links:
                links.add(child);pending=True
    for node in source:
        if node.tag=='link' and node.get('name') in links:
            root.append(deepcopy(node))
        elif node.tag=='joint' and node.find('parent').get('link') in links and node.find('child').get('link') in links:
            root.append(deepcopy(node))
    children={node.find('child').get('link') for node in root.findall('joint')}
    if links-children!={'rq_robotiq_140_base_link'}:
        raise ValueError('Fixture extraction lost the current hand root')
    ET.indent(root);destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    ET.ElementTree(root).write(destination,encoding='utf-8',xml_declaration=True)
    return destination
