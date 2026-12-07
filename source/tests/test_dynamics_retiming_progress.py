"""Regression: interval refinement must fail closed instead of hanging the worker."""
import json
import time
import unittest
from pathlib import Path

import numpy as np

from isaaclab_pipeline.dynamic_retiming import DynamicsRetimingError, RobotDynamics, retime
from isaaclab_pipeline.dynamics_client import DynamicsClient
from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS, URDF

ROOT = Path(__file__).resolve().parents[1]
STUCK_CURVE = Path(
    '/data2/grasp_migration_runs/graspgen_wall_gui_20261105_220736'
    '/cycle_002/next_plan_cycle_002_capture_12/prepared_unloaded_curves.npz')


def _simulation_parameters():
    params = json.loads(
        (ROOT / 'isaaclab_pipeline/config/piper_grasp_dynamics_simulation.json').read_text())
    params.update(
        joint_names=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'],
        velocity_limits_rad_s=[5.] * 6,
        acceleration_limits_rad_s2=[5.] * 6,
        effort_limits_nm=[16.] * 6,
        path_interpolation='natural',
        robot_gravity_enabled=True,
        locked_gripper_joint_positions={name: 0. for name in GRIPPER_JOINTS},
    )
    return params


class DynamicsRetimingProgress(unittest.TestCase):
    def test_gui_stuck_approach_fails_fast_instead_of_hanging(self):
        if not STUCK_CURVE.is_file():
            self.skipTest(f'missing recorded stuck curve: {STUCK_CURVE}')
        robot = RobotDynamics(URDF, _simulation_parameters())
        with np.load(STUCK_CURVE) as data:
            positions = np.vstack([data['pregrasp'], data['contact'][1:]])
        started = time.perf_counter()
        with self.assertRaises(DynamicsRetimingError) as caught:
            retime(positions, robot, export_wrench_diagnostics=False,
                   export_trajectory_samples=False)
        self.assertLess(time.perf_counter() - started, 5.)
        self.assertIn('cannot refine further', str(caught.exception))

    def test_client_respawns_after_worker_kill(self):
        client = DynamicsClient()
        try:
            params = _simulation_parameters()
            positions = np.zeros((2, 6))
            positions[1] = 0.01
            client.compute(positions, params['joint_names'], params)
            client._kill_worker()
            self.assertIsNone(client.process)
            _, report = client.compute(positions, params['joint_names'], params)
            self.assertFalse(report['prepared_dynamics_reused'])
            self.assertIsNotNone(client.process)
        finally:
            client.close()


if __name__ == '__main__':
    unittest.main()
