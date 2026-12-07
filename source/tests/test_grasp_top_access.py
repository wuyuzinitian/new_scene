import itertools
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from scripts.audit_grasp_top_access import top_plane_width,model_net_opening


class TopAccessDiagnosticContract(unittest.TestCase):
    def setUp(self):
        self.vertices=np.asarray(list(itertools.product((-.06,.06),(-.04,.04),(-.03,.03))))

    def test_exact_polygon_width_for_flat_box(self):
        result=top_plane_width(self.vertices,np.eye(3))
        self.assertEqual(result['source_axis_closest_to_world_up'],2)
        self.assertAlmostEqual(result['full_body_top_plane_envelope_width_m'],.08)

    def test_standing_pose_changes_top_plane_but_not_mesh_dimensions(self):
        original=self.vertices.copy()
        result=top_plane_width(self.vertices,Rotation.from_euler('x',90,degrees=True).as_matrix())
        self.assertEqual(result['source_axis_closest_to_world_up'],1)
        self.assertAlmostEqual(result['full_body_top_plane_envelope_width_m'],.06)
        np.testing.assert_array_equal(self.vertices,original)

    def test_no_width_is_fabricated_for_degenerate_mesh(self):
        with self.assertRaises(ValueError):
            top_plane_width(np.zeros((4,3)),np.eye(3))
        with self.assertRaises(ValueError):
            top_plane_width(self.vertices,np.zeros((3,3)))

    def test_actual_rigid_model_net_opening_not_nominal_product_name(self):
        self.assertAlmostEqual(model_net_opening(),.12853462668069063,places=7)


if __name__=='__main__':
    unittest.main()
