"""Separate wall-mounted URDF while retaining a world-up virtual planning root."""
import hashlib
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

BASE_MOUNTS=('tabletop','wall-toward-belt')

def initial_arm_joints(default):
    mode=os.environ.get('GRASP_INITIAL_POSTURE','existing')
    if mode=='existing':return tuple(default)
    if mode!='extended':raise ValueError('Unknown GRASP_INITIAL_POSTURE')
    # The actual joint3 lower bound nearly aligns upper arm and forearm.
    # Keep a small elbow bend rather than initialize at exact singularity.
    first=0. if base_mount_mode()=='wall-toward-belt' else -math.pi/2
    # At wall J1=0, a horizontal extended arm needs16.54Nm at the shoulder
    # for this assembly. Tilt it up to stay below the existing16Nm limit.
    shoulder=2.0 if base_mount_mode()=='wall-toward-belt' else 1.57
    return (first,shoulder,-2.90,0.,0.,0.)


def base_mount_mode():
    mode=os.environ.get('GRASP_BASE_MOUNT','tabletop')
    if mode not in BASE_MOUNTS:raise ValueError('Unknown GRASP_BASE_MOUNT')
    return mode


def mounted_urdf(source):
    source=Path(source)
    if base_mount_mode()=='tabletop':return source
    contents=source.read_bytes();root=ET.fromstring(contents)
    joint=root.find('joint[@name="piper_mount_joint"]')
    if joint is None or joint.get('type')!='fixed':raise ValueError('Fixed arm mounting joint required')
    # Connector/front -X points down; do not counter-rotate initial J1 to
    # preserve the old whole-arm orientation after correcting the housing.
    joint.find('origin').set('rpy',f'{math.pi} {-math.pi/2} 0')
    # Keep the220mm root->mounting-point translation. Only the actual arm
    # mounting axes rotate; all scene/controller base-Z conventions stay up.
    data=ET.tostring(root,encoding='utf-8',xml_declaration=True)
    directory=source.parent/'base_mount_variants'/'wall_toward_belt'
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/source.name
    if not destination.exists() or destination.read_bytes()!=data:destination.write_bytes(data)
    manifest=json.loads((source.parent/'assembly_manifest.json').read_text())
    manifest.update(base_mount_configuration='wall-toward-belt',connector_face_axis='-X',
        connector_face_direction_world=[0.,0.,-1.],source_assembly=str(source),
        source_assembly_sha256=hashlib.sha256(contents).hexdigest(),
        planning_root='world-up virtual root; arm pitch encoded in fixed mounting joint')
    manifest_path=directory/'assembly_manifest.json'
    encoded=json.dumps(manifest,indent=2)+'\n'
    if not manifest_path.exists() or manifest_path.read_text()!=encoded:manifest_path.write_text(encoded)
    return destination


def wall_support(root_position,yaw,mount_height,width):
    """World-axis-aligned support for the existing90deg-yaw scene."""
    if not math.isclose(yaw,math.pi/2,abs_tol=1e-9):raise ValueError('Wall support requires scene90deg yaw')
    anchor=np.asarray(root_position,dtype=float)+[0.,0.,mount_height]
    height=float(anchor[2]-.15)
    if height<=0.:raise ValueError('Wall support must fit above ground')
    return dict(anchor_world_m=anchor.tolist(),plate_center=anchor+[0.,-.02,0.],
        plate_size=np.asarray([width,.04,.30]),
        pedestal_center=np.asarray([anchor[0],anchor[1]-.08,height/2]),
        pedestal_size=np.asarray([width,.16,height]))
