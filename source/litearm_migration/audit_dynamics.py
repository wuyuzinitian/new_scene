"""Run the unchanged V2 RNEA/TOPPRA routines on the seven-axis assembly."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from .assets import OUTPUT, JOINT_NAMES, frames
from .scene import HOME
from .dynamics import parameters, dynamics_urdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    from isaaclab_pipeline.dynamic_retiming import RobotDynamics, retime
    from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS
    urdf = OUTPUT / 'litearm_robotiq.urdf'
    root = ET.parse(urdf).getroot()
    path = np.linspace(np.array(HOME), np.array(HOME) + [.08, .04, -.03, .05, .04, -.03, .06], 8)
    sides = np.array([.12, .10, .08])
    mass = .5
    payload = dict(tool_frame='graspgen_base', mass_kg=mass, com_tool_m=[0., 0., .195],
        inertia_com_tool_kg_m2=np.diag(mass / 12 * (np.sum(sides ** 2) - sides ** 2)).tolist())
    reports = []
    for label, carried in (('empty', None), ('loaded_fixture', payload)):
        params = parameters(dict.fromkeys(GRIPPER_JOINTS, 0.), payload=carried)
        model = RobotDynamics(dynamics_urdf(), params)
        assert model.model.nv == 7
        state = model.tool_kinematics_batch(path)
        expected = np.asarray([frames(root, dict(zip(JOINT_NAMES, q)))['graspgen_base'] for q in path])
        error = float(np.max(np.abs(state['tool_poses_base_m'] - expected)))
        if error > 1e-8:
            raise RuntimeError('Pinocchio seven-axis FK differs from URDF')
        values, report = retime(path, model)
        if values['positions'].shape[1] != 7:
            raise RuntimeError('Timing output dropped a joint')
        reports.append(dict(label=label, fk_max_component_error=error, timing=report,
            max_speed_rad_s=np.abs(values['velocities']).max(0).tolist(),
            max_acceleration_rad_s2=np.abs(values['accelerations']).max(0).tolist(),
            max_torque_nm=np.abs(values['torques']).max(0).tolist()))
    result = dict(kind='seven_axis_v2_dynamics_reuse', closed_loop=False,
        collision_checked=False, executed=False, reports=reports)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
