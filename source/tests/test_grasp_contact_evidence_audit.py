import unittest

import numpy as np

from scripts.audit_grasp_contact_evidence import audit_pose


class ContactEvidenceAuditContract(unittest.TestCase):
    def test_two_top_surface_patches_do_not_prove_opposing_normals(self):
        x, y = np.meshgrid(np.linspace(-.04, .04, 81), np.linspace(-.012, .012, 25))
        points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .195)))
        lookup = (np.array([0., .7]), np.array([.128, .0]),
                  np.array([.195, .195]), np.array([.00375, .015, .035]))
        pose = np.eye(4)
        saved = points.copy()
        report = audit_pose(pose, points, lookup, np.array([0., 0., 1.]), .128)
        self.assertTrue(report['bilateral_visible_patch'])
        self.assertFalse(report['bilateral_outward_normal_evidence'])
        np.testing.assert_array_equal(points, saved)
        np.testing.assert_array_equal(pose, np.eye(4))

    def test_empty_contact_region_is_not_hidden_contact_evidence(self):
        lookup = (np.array([0., .7]), np.array([.128, .0]),
                  np.array([.195, .195]), np.array([.00375, .015, .035]))
        report = audit_pose(np.eye(4), np.zeros((20, 3)), lookup,
                            np.array([0., 0., 1.]), .128)
        self.assertEqual(report, dict(contact_geometry_available=False))
