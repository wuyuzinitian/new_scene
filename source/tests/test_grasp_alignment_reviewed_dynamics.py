"""Exact inventory mutations and mocked transport/playback, without simulation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import tempfile

import numpy as np

from isaaclab_pipeline.dynamics_client import DynamicsClient, DynamicsRetimingError
from scripts.audit_grasp_piper_alignment import audit_all_shared_functions


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path('/data1/Diffusion_Suction_piper')
CLIENT = 'isaaclab_pipeline/dynamics_client.py'
RETIMING = 'isaaclab_pipeline/dynamic_retiming.py'


class ReviewedDynamicsInventoryTests(unittest.TestCase):
    def audit_mutation(self, relative, before, after):
        path = ROOT / relative
        source = path.read_text()
        self.assertIn(before, source)
        modified = source.replace(before, after, 1)
        read_text = Path.read_text

        def read(candidate, *args, **kwargs):
            return modified if candidate == path else read_text(candidate, *args, **kwargs)

        with patch.object(Path, 'read_text', read):
            return audit_all_shared_functions(UPSTREAM, ROOT)

    def test_init_whitelist_rejects_timeout_validation_and_worker_launch_mutations(self):
        mutations = [
            ("'PIPER_DYNAMICS_REQUEST_TIMEOUT_S', '60'", "'PIPER_DYNAMICS_REQUEST_TIMEOUT_S', '600'"),
            ('not np.isfinite(timeout) or timeout <= 0.', 'timeout <= 0.'),
            ('timeout <= 0.', 'timeout < 0.'),
            ("raise ValueError('PIPER_DYNAMICS_REQUEST_TIMEOUT_S must be a positive finite timeout')", 'pass'),
            ('self.request_timeout_s = timeout', 'self.request_timeout_s = 600.'),
            ('self.process = None\n        self._start_worker()',
             'self.process = None\n        self._start_worker()\n        self.unsafe = True'),
            ("[self._python, '-m', 'isaaclab_pipeline.dynamics_worker']",
             "[self._python, '-m', 'unreviewed_worker']"),
            ('text=True, bufsize=1', 'text=True, bufsize=0'),
        ]
        for before, after in mutations:
            with self.subTest(before=before):
                report = self.audit_mutation(CLIENT, before, after)['dynamics_client']
                self.assertIn('DynamicsClient.__init__', report['unreviewed_differences'])
                self.assertNotIn('DynamicsClient.__init__', report['reviewed_failure_diagnostics'])

    def test_retime_whitelist_rejects_relaxed_limits_and_unverified_returns(self):
        mutations = [
            ('constraint.JointVelocityConstraint(dynamics.speed)',
             'constraint.JointVelocityConstraint(dynamics.speed * 2.)'),
            ('torque_constraint = BatchedJointTorqueConstraint(dynamics)',
             'torque_constraint = None'),
            ('dynamics.acceleration_limits * (1.0 - 1e-3)', 'dynamics.acceleration_limits * 2.'),
            ('validate_intervals=True', 'validate_intervals=False'),
            ('if validate_intervals:', 'if False:'),
            ('if not len(bad):', 'if True:'),
            ('output_ratio > 1.001', 'output_ratio > 2.'),
            ('collision_revalidation_required=True', 'collision_revalidation_required=False'),
            ('execution_validated=False', 'execution_validated=True'),
            ('hardware_parameters_verified=False', 'hardware_parameters_verified=True'),
            ('max(32, min(512, maximum_gridpoints))', 'max(32, min(1024, maximum_gridpoints))'),
            ('and iterations < maximum_refinement_iterations', 'or iterations < maximum_refinement_iterations'),
            ('maximum_refinement_iterations = max(32, min(512, maximum_gridpoints))\n'
             '    while len(grid) <= maximum_gridpoints and iterations < maximum_refinement_iterations:',
             'while len(grid) <= maximum_gridpoints and iterations < maximum_refinement_iterations:\n'
             '        maximum_refinement_iterations = max(32, min(512, maximum_gridpoints))'),
            ('if len(next_grid) <= len(grid):', 'if len(next_grid) < len(grid):'),
            ('if len(next_grid) <= len(grid):', 'if len(next_grid) == len(grid):'),
            ("raise DynamicsRetimingError(\n                        'Time-sampled validation cannot refine further; do not execute')",
             'return None'),
            ("raise DynamicsRetimingError(\n                f'Interval validation cannot refine further (gridpoints={len(grid)}, '",
             "return dict(\n                message=f'Interval validation cannot refine further (gridpoints={len(grid)}, '"),
            ('raise DynamicsRetimingError(\n        f\'Interval validation did not converge',
             'return dict(\n        message=f\'Interval validation did not converge'),
            ('mandatory=arc', 'mandatory=grid'),
            ('mandatory=path.cspl.x', 'mandatory=path.cspl.x[::2]'),
            ('grid = _distinct_grid(grid, mandatory=path.cspl.x)',
             'grid = _distinct_grid(grid, mandatory=path.cspl.x)\n                grid = grid[::2]'),
            ('path = path_in_coordinates(path_scale)\n                grid = _distinct_grid(grid, mandatory=path.cspl.x)',
             'grid = _distinct_grid(grid, mandatory=path.cspl.x)\n                path = path_in_coordinates(path_scale)'),
        ]
        for before, after in mutations:
            with self.subTest(before=before):
                report = self.audit_mutation(RETIMING, before, after)['dynamic_retiming']
                self.assertIn('retime', report['unreviewed_differences'])
                self.assertNotIn('retime', report['reviewed_tool_adapters'])
                self.assertNotIn('retime', report['reviewed_numerical_fixes'])


class ReviewedTimeoutTests(unittest.TestCase):
    def test_default_and_configured_timeout_are_used_without_a_timing_fallback(self):
        for configured, expected in ((None, 60.), ('12.5', 12.5)):
            with self.subTest(configured=configured), patch.dict(os.environ, {}, clear=True), \
                    patch('isaaclab_pipeline.dynamics_client.dynamics_model_signature', return_value='same'), \
                    patch.object(DynamicsClient, '_start_worker') as start:
                if configured is not None:
                    os.environ['PIPER_DYNAMICS_REQUEST_TIMEOUT_S'] = configured
                client = DynamicsClient()
                self.assertEqual(client.request_timeout_s, expected)
                start.assert_called_once_with()
                process = Mock(stdin=Mock(closed=False), stdout=Mock(closed=False))
                process.poll.return_value = None
                client.process = process
                parameters = dict(velocity_limits_rad_s=[5.] * 6,
                                  joint_acceleration_limits_rad_s2=[5.] * 6,
                                  effort_limits_nm=[16.] * 6)
                with patch('isaaclab_pipeline.dynamics_client.select.select', return_value=([], [], [])) as select, \
                        patch('isaaclab_pipeline.dynamics_client.DynamicsCurve') as curve:
                    with self.assertRaisesRegex(RuntimeError, 'timed out; no old-timing fallback'):
                        client.compute(np.zeros((2, 6)), list('abcdef'), parameters)
                    select.assert_called_once_with([process.stdout], [], [], expected)
                    curve.assert_not_called()
                request = json.loads(process.stdin.write.call_args.args[0])
                self.assertEqual(request['parameters'], parameters)
                self.assertEqual(request['operation'], 'retime')
                self.assertIsNone(client.process)
                process.kill.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5.)

    def test_invalid_timeout_is_rejected_before_starting_any_worker(self):
        for timeout in ('0', '-1', 'nan', 'inf', '-inf', 'invalid'):
            with self.subTest(timeout=timeout), \
                    patch.dict(os.environ, {'PIPER_DYNAMICS_REQUEST_TIMEOUT_S': timeout}), \
                    patch('isaaclab_pipeline.dynamics_client.dynamics_model_signature', return_value='same'), \
                    patch.object(DynamicsClient, '_start_worker') as start:
                with self.assertRaises(ValueError):
                    DynamicsClient()
                start.assert_not_called()


class UnverifiedPlaybackTests(unittest.TestCase):
    def test_failed_timing_or_collision_proof_never_issues_robot_commands(self):
        import torch
        from isaaclab_pipeline.curobo_planner import PlannedTrajectory
        from isaaclab_pipeline.piper_task_runtime import PiperTaskRuntime, PIPER_RUNTIME_ARGUMENT_DEFAULTS

        for failure in ('timeout', 'nonconvergence', 'collision'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                parameters = dict(velocity_limits_rad_s=[5.] * 6)
                robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1, 6))),
                                        set_joint_position_target=Mock(), set_joint_velocity_target=Mock())
                planner = SimpleNamespace(robot_family='piper',
                    joint_path_tcp_metrics=Mock(return_value={'peak_speed_m_s': 0.}),
                    check_execution_curve=Mock(return_value={'passed': False}))
                client = Mock()
                if failure == 'collision':
                    curve = SimpleNamespace(collision_samples=lambda: np.zeros((2, 6)))
                    client.compute.return_value = curve, {}
                else:
                    client.compute.side_effect = (DynamicsRetimingError('did not converge; do not execute')
                        if failure == 'nonconvergence' else RuntimeError('timed out; no old-timing fallback'))
                args = SimpleNamespace(**PIPER_RUNTIME_ARGUMENT_DEFAULTS)
                args.dynamics_timing = True
                runtime = SimpleNamespace(args=args, arm_joint_ids=list(range(6)), robot=robot,
                    planner=planner, dt=1. / 240., stage_timings=[], trajectories=[], step=Mock(),
                    dynamics_client=client, execution_dynamics_parameters=lambda _: parameters)
                plan = PlannedTrajectory(True, 'checked', tuple('abcdef'),
                    positions=np.array([np.zeros(6), np.full(6, .01)]), velocities=np.zeros((2, 6)))
                expected = 'failed collision validation' if failure == 'collision' else 'unconstrained timing is disabled'
                with self.assertRaisesRegex(RuntimeError, expected):
                    PiperTaskRuntime.execute_trajectory(runtime, 'pregrasp', plan, Path(directory))
                sent = client.compute.call_args.args[2]
                self.assertEqual(sent['velocity_limits_rad_s'], [5.] * 6)
                self.assertEqual(sent['joint_acceleration_limits_rad_s2'], [5.] * 6)
                self.assertEqual(sent['effort_limits_nm'], [16.] * 6)
                robot.set_joint_position_target.assert_not_called()
                robot.set_joint_velocity_target.assert_not_called()
                runtime.step.assert_not_called()
                self.assertFalse(runtime.trajectories)


if __name__ == '__main__':
    unittest.main()
