import unittest
import numpy as np
from isaaclab_pipeline.grasp_contact_feasibility import gravity_contact_feasibility


class GravityEquilibriumAuditContract(unittest.TestCase):
    def test_patch_torsion_can_support_off_axis_gravity_but_point_model_cannot(self):
        args = ([[1., 0., 0.], [-1., 0., 0.]],
                [[-.04, 0., 0.], [.04, 0., 0.]], [0., .03, 0.], 1., .5)
        self.assertFalse(gravity_contact_feasibility(*args)['feasible'])
        soft = gravity_contact_feasibility(*args, torsional_patch_radius_m=.015)
        self.assertTrue(soft['feasible'])
        self.assertIn('Optimistic', soft['model'])

    def test_side_pinch_supports_centered_gravity(self):
        report = gravity_contact_feasibility([[1., 0., 0.], [-1., 0., 0.]],
            [[-.04, 0., 0.], [.04, 0., 0.]], [0., 0., 0.], 1., .5)
        self.assertTrue(report['feasible'])
        self.assertLess(report['moment_balance_residual_nm'], 1.e-7)
        self.assertFalse(report['used_for_acceptance'])

    def test_pressing_two_spots_on_top_is_not_lifting(self):
        report = gravity_contact_feasibility([[0., 0., 1.], [0., 0., 1.]],
            [[-.04, 0., .05], [.04, 0., .05]], [0., 0., 0.], 1., 1.)
        self.assertFalse(report['feasible'])

    def test_supported_from_below_need_not_be_antipodal(self):
        report = gravity_contact_feasibility([[0., 0., -1.], [0., 0., -1.]],
            [[-.04, 0., -.05], [.04, 0., -.05]], [0., 0., 0.], 1., .5)
        self.assertTrue(report['feasible'])

    def test_load_is_not_supported_by_unbounded_force(self):
        report = gravity_contact_feasibility([[1., 0., 0.], [-1., 0., 0.]],
            [[-.04, 0., 0.], [.04, 0., 0.]], [0., 0., 0.], 100., .5)
        self.assertFalse(report['feasible'])

    def test_single_contact_and_invalid_data_never_pass(self):
        report = gravity_contact_feasibility([[1., 0., 0.], [0., 0., 0.]],
            [[-.04, 0., 0.], [.04, 0., 0.]], [0., 0., 0.], 1., .5)
        self.assertFalse(report['available'])
        with self.assertRaises(ValueError):
            gravity_contact_feasibility(np.full((2, 3), np.nan), np.zeros((2, 3)),
                                       np.zeros(3), 1., .5)
