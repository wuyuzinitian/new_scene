import unittest
import numpy as np
from isaaclab_pipeline.dynamics_client import distinct_source_positions, source_cubic_path


class FloatSolverVertices(unittest.TestCase):
    def test_one_ulp_plateau_does_not_create_false_turn(self):
        anchor = np.array([-.8799144, 3.0219674, -2.250897, -.41747066, .6910125, .983537], dtype=np.float32)
        noise = anchor.copy()
        noise[0] = np.nextafter(noise[0], np.float32(0.))
        q = np.array([anchor, noise, anchor, anchor + .01, anchor + .02], dtype=float)
        np.testing.assert_array_equal(distinct_source_positions(q), q[[0, 3, 4]])
        _, _, spline = source_cubic_path(q, 'natural')
        self.assertLess(abs(spline(spline.x, 2)).max(), .001)

    def test_small_real_motion_cannot_drift_through_pairwise_coalescing(self):
        q = np.zeros((10, 6)) + 1.
        q[:, 0] += np.arange(10) * np.spacing(np.float32(1.))
        clean = distinct_source_positions(q)
        self.assertGreater(len(clean), 3)
        np.testing.assert_array_equal(clean[[0, -1]], q[[0, -1]])

    def test_contact_endpoint_is_exact_even_if_last_step_is_float_noise(self):
        q = np.array([[0.] * 6, [1.] * 6, [1.] * 6])
        q[-1, 2] = np.nextafter(np.float32(1.), np.float32(2.))
        clean = distinct_source_positions(q)
        self.assertEqual(len(clean), 2)
        np.testing.assert_array_equal(clean[-1], q[-1])

    def test_representable_short_motion_is_not_deleted_by_absolute_epsilon(self):
        q = np.array([[1e-4] * 6, [1.001e-4] * 6, [1.002e-4] * 6])
        np.testing.assert_array_equal(distinct_source_positions(q), q)


if __name__ == '__main__':
    unittest.main()
