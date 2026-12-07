"""Offline retime control-flow tests with synthetic dynamics; no simulator/worker."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from isaaclab_pipeline import dynamic_retiming as timing


def dynamics(torque=0.):
    return SimpleNamespace(
        model=SimpleNamespace(nq=6, nv=6, lowerPositionLimit=np.full(6, -10.),
                              upperPositionLimit=np.full(6, 10.)),
        parameters={'path_interpolation': 'natural'}, speed=np.full(6, 5.),
        effort=np.full(6, 16.), acceleration_limits=np.full(6, 5.),
        payload=None, wrench_limits=None, robot_gravity_enabled=True,
        inverse_dynamics_batch=lambda q, v, a: np.full_like(q, torque))


class Trajectory:
    duration = 1.

    def __call__(self, times, order=0):
        return np.zeros((len(times), 6))


class ReviewedRefinementTests(unittest.TestCase):
    positions = np.array([np.zeros(6), np.full(6, .01)])

    def solver(self, constraints, path, gridpoints, **kwargs):
        # Every solve/retry must receive the original 5/5/16 envelope.
        np.testing.assert_array_equal(constraints[0].vlim, np.tile([-5., 5.], (6, 1)))
        np.testing.assert_array_equal(constraints[1].dynamics.effort, np.full(6, 16.))
        np.testing.assert_array_equal(constraints[2].limits, np.full(6, 5. * (1. - 1e-3)))
        return SimpleNamespace(compute_trajectory=lambda *boundary: Trajectory(),
            problem_data=SimpleNamespace(sd_vec=np.ones(len(gridpoints)), return_code='mocked'))

    def run_stuck_grid(self, shrink, robot, bad, message, export_samples=False):
        original = timing._distinct_grid
        initial = []

        def stuck(values, mandatory=()):
            if not initial:
                initial.append(original(values, mandatory=mandatory))
                return initial[0]
            return initial[0][:-1] if shrink else initial[0]

        with patch.object(timing, '_distinct_grid', side_effect=stuck) as mocked, \
                patch.object(timing.algo, 'TOPPRA', side_effect=self.solver) as solve, \
                patch.object(timing, 'validate_nested_path_intervals', return_value=({}, bad)) as validate:
            with self.assertRaisesRegex(timing.DynamicsRetimingError, message):
                timing.retime(self.positions, robot, export_wrench_diagnostics=False,
                              export_trajectory_samples=export_samples)
            self.assertEqual(mocked.call_count, 2)
            self.assertEqual(solve.call_count, 1)
            self.assertEqual(validate.call_count, 1)
        np.testing.assert_array_equal(robot.speed, np.full(6, 5.))
        np.testing.assert_array_equal(robot.acceleration_limits, np.full(6, 5.))
        np.testing.assert_array_equal(robot.effort, np.full(6, 16.))

    def test_interval_non_growth_and_shrink_raise_instead_of_returning_timing(self):
        for shrink in (False, True):
            with self.subTest(shrink=shrink):
                self.run_stuck_grid(shrink, dynamics(), np.array([0]),
                                    'Interval validation cannot refine further')

    def test_time_sampled_non_growth_and_shrink_raise_even_after_interval_pass(self):
        for shrink in (False, True):
            with self.subTest(shrink=shrink):
                self.run_stuck_grid(shrink, dynamics(torque=17.), np.array([], dtype=int),
                                    'Time-sampled validation cannot refine further', export_samples=True)

    def test_iteration_cap_stops_continuously_growing_invalid_grids(self):
        calls = []

        def slow_growth(values, mandatory=()):
            calls.append(True)
            return np.linspace(0., mandatory[-1], len(calls) + 1)

        with patch.object(timing, '_distinct_grid', side_effect=slow_growth), \
                patch.object(timing.algo, 'TOPPRA', side_effect=self.solver) as solve, \
                patch.object(timing, 'validate_nested_path_intervals', return_value=({}, np.array([0]))) as validate:
            with self.assertRaisesRegex(timing.DynamicsRetimingError, 'after 512 refinements; do not execute'):
                timing.retime(self.positions, dynamics(), maximum_gridpoints=600,
                              export_wrench_diagnostics=False, export_trajectory_samples=False)
            self.assertEqual(solve.call_count, 512)
            self.assertEqual(validate.call_count, 512)
            self.assertEqual(len(calls), 513)

    def test_solver_failure_retries_coordinates_and_grid_without_relaxing_limits(self):
        def infeasible(*args, **kwargs):
            solver = self.solver(*args, **kwargs)
            solver.compute_trajectory = lambda *boundary: None
            return solver

        with patch.object(timing.algo, 'TOPPRA', side_effect=infeasible) as solve, \
                patch.object(timing, 'validate_nested_path_intervals') as validate:
            with self.assertRaisesRegex(timing.DynamicsRetimingError, 'No torque-feasible trajectory'):
                timing.retime(self.positions, dynamics(), export_trajectory_samples=False)
            self.assertEqual(solve.call_count, 6)
            validate.assert_not_called()

    def test_success_still_requires_collision_revalidation_and_is_not_execution_certification(self):
        checks = dict(maximum_speed_utilization=0., maximum_torque_utilization=0.,
                      max_joint_acceleration_rad_s2=[0.] * 6, validation_samples=33)
        with patch.object(timing.algo, 'TOPPRA', side_effect=self.solver), \
                patch.object(timing, 'validate_nested_path_intervals',
                             return_value=(checks, np.array([], dtype=int))) as validate:
            values, report = timing.retime(self.positions, dynamics(), export_trajectory_samples=False)
        validate.assert_called_once()
        np.testing.assert_array_equal(values['path_positions'], self.positions)
        self.assertTrue(report['interval_resampling_enabled'])
        self.assertTrue(report['collision_revalidation_required'])
        self.assertFalse(report['execution_validated'])
        self.assertFalse(report['hardware_parameters_verified'])
        self.assertEqual(report['joint_speed_limits_rad_s'], [5.] * 6)
        self.assertEqual(report['joint_acceleration_limits_rad_s2'], [5.] * 6)
        self.assertEqual(report['joint_effort_limits_nm'], [16.] * 6)


class FiveFiveSixteenValidationTests(unittest.TestCase):
    def test_actual_interval_validator_rejects_each_over_limit_quantity(self):
        def path(tangent):
            return lambda s, order=0: np.full((len(s), 6), tangent if order == 1 else 0.)

        cases = [
            ('at_limits', 1., np.array([5., 5.]), 16., False),
            ('speed', 5.1, np.ones(2), 0., True),
            ('acceleration', 1., np.sqrt([0., 10.2]), 0., True),
            ('torque', 0., np.ones(2), 16.1, True),
        ]
        for name, tangent, speeds, torque, rejected in cases:
            with self.subTest(name=name):
                _, bad = timing.validate_nested_path_intervals(
                    path(tangent), np.array([0., 1.]), speeds, dynamics(torque))
                self.assertEqual(bool(len(bad)), rejected)


if __name__ == '__main__':
    unittest.main()
