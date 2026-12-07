import unittest

import numpy as np
try:
    import toppra as ta
    from isaaclab_pipeline.dynamic_retiming import (
        CubicIntervalAccelerationConstraint, _distinct_grid,
    )
except ModuleNotFoundError:
    ta = None


@unittest.skipIf(ta is None, 'Run separately in piper_dynamics_py311')
class MandatorySplineGrid(unittest.TestCase):
    def check_grid(self, optional, knots):
        grid = _distinct_grid(optional, mandatory=knots)
        self.assertTrue(np.all(np.diff(grid) > 0.))
        self.assertTrue(np.isin(knots, grid).all())
        path = ta.SplineInterpolator(knots, np.column_stack([knots, knots**2]))
        CubicIntervalAccelerationConstraint([5., 5.]).compute_constraint_params(path, grid)
        return grid

    def test_near_uniform_point_cannot_replace_required_knot(self):
        self.check_grid([0., .5 - 5e-11, 1.], np.array([0., .5, 1.]))

    def test_refinement_chain_cannot_delete_required_knot(self):
        self.check_grid([0., .5 - 1.5e-10, .5 - .75e-10, .5 + .75e-10, 1.],
                        np.array([0., .5, 1.]))

    def test_close_distinct_source_knots_are_both_preserved(self):
        self.check_grid([0., .5 - 1e-11, .75, 1.],
                        np.array([0., .5, .5 + 5e-11, 1.]))

    def test_coordinate_rescaling_and_repeated_refinement_preserve_exact_knots(self):
        source = np.array([0., .3333333333, .5, 1.])
        grid = _distinct_grid(np.linspace(0., 1., 257), mandatory=source)
        previous = 1.
        for scale in (.5, 2., 1.):
            grid = self.check_grid(grid * (scale / previous), source * scale)
            grid = self.check_grid(np.r_[grid, (grid[:-1] + grid[1:]) * .5], source * scale)
            previous = scale

    def test_no_mandatory_nodes_retains_legacy_result(self):
        np.testing.assert_array_equal(_distinct_grid([0., .5, .5 + 1e-11, 1.]), [0., .5, 1.])


if __name__ == '__main__':
    unittest.main()
