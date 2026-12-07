"""Seven-axis model parameters for the unchanged V2 dynamics implementation."""
import copy
import json
import xml.etree.ElementTree as ET
import numpy as np

from .assets import ROOT, OUTPUT, JOINT_NAMES, write_xml, acceleration_limits
from .v2_contract import verify


def dynamics_urdf():
    """Disambiguate vendor joint/body names for Pinocchio model reduction."""
    root = ET.parse(OUTPUT / 'litearm_robotiq.urdf').getroot()
    joint_names = {j.get('name') for j in root.findall('joint')}
    aliases = {n.get('name'): 'litearm_body_' + n.get('name')
        for n in root.findall('link') if n.get('name') in joint_names}
    for link in root.findall('link'):
        if link.get('name') in aliases:
            link.set('name', aliases[link.get('name')])
    for joint in root.findall('joint'):
        for tag in ('parent', 'child'):
            element = joint.find(tag)
            if element.get('link') in aliases:
                element.set('link', aliases[element.get('link')])
    path = OUTPUT / 'litearm_dynamics.urdf'
    write_xml(root, path)
    return path


def parameters(hand_positions, world_from_base=None, payload=None):
    verify()
    source = ROOT / 'isaaclab_pipeline/config/piper_grasp_dynamics_simulation.json'
    result = json.loads(source.read_text())
    root = ET.parse(OUTPUT / 'litearm_robotiq.urdf').getroot()
    limits = [root.find(f'joint[@name="{name}"]/limit') for name in JOINT_NAMES]
    rotation = np.eye(3) if world_from_base is None else np.asarray(world_from_base, dtype=float)[:3, :3]
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all() or not np.allclose(rotation.T @ rotation, np.eye(3)) or np.linalg.det(rotation) < .999:
        raise ValueError('Expected proper base installation rotation')
    hand_names = [j.get('name') for j in root.findall('joint')
        if j.get('type') == 'revolute' and j.get('name') not in JOINT_NAMES]
    if set(hand_positions) != set(hand_names) or not all(np.isfinite(v) for v in hand_positions.values()):
        raise ValueError('All six measured hand joints must be supplied')
    result.update(joint_names=list(JOINT_NAMES),
        effort_limits_nm=[float(n.get('effort')) for n in limits],
        velocity_limits_rad_s=[float(n.get('velocity')) for n in limits],
        velocity_limits_source='User simulation override 5rad/s (2026-11-14); not hardware certified',
        joint_acceleration_limits_rad_s2=acceleration_limits(root),
        # Scene preview has no extra rotor inertia; do not silently reuse Piper's.
        armature_kg_m2=[0.] * 7,
        gravity_base_m_s2=(rotation.T @ np.array([0., 0., -9.81])).tolist(),
        locked_gripper_joint_positions=dict(hand_positions), payload=copy.deepcopy(payload))
    result['sources']['arm_limits'] = 'LiteArm URDF velocity/effort and local acceleration extension; baseline acceleration 5rad/s2 restored after test-target correction (2026-11-15); not hardware certified'
    return result
