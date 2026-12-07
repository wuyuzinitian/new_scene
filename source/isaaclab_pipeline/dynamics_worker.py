"""Isolated Pinocchio/TOPPRA service. JSONL stdout is protocol-only."""
import contextlib
import json
from pathlib import Path
import sys
import numpy as np

from .dynamic_retiming import RobotDynamics, retime
from .dynamics_client import DynamicsRetimingError
from .grasp_asset import URDF

ROOT = Path(__file__).resolve().parents[1]


def main():
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                robot = RobotDynamics(URDF, request['parameters'])
                if request['joint_names'] != robot.names:
                    raise ValueError('Execution joint ordering differs from dynamics')
                positions = np.asarray(request['positions'])
                operation=request.get('operation','retime')
                if operation=='static_torque':
                    zeros=np.zeros_like(positions)
                    torques=robot.inverse_dynamics_batch(positions,zeros,zeros)
                    response={'ok':True,'static_torques_nm':torques.tolist()}
                elif operation=='tool_kinematics':
                    values=robot.tool_kinematics_batch(positions)
                    response={'ok':True,**{key:value.tolist() if isinstance(value,np.ndarray) else value
                        for key,value in values.items()}}
                elif operation=='retime':
                    values, report = retime(
                        positions, robot, export_wrench_diagnostics=False,
                        export_trajectory_samples=False, validate_intervals=True)
                    response={'ok': True, 'values': {k: v.tolist() for k, v in values.items()},'report': report}
                else:
                    raise ValueError('Unknown dynamics operation')
            print(json.dumps(response), flush=True)
        except Exception as exc:
            print(json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}',
                'error_kind': 'retiming_failed' if isinstance(exc,DynamicsRetimingError) else 'invalid_request_or_worker_error'}), flush=True)


if __name__ == '__main__':
    main()
