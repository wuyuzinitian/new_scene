import unittest
import numpy as np

from isaaclab_pipeline.grasp_robot_collision_cover import convex_cell_spheres


class ConservativeRobotCoverContract(unittest.TestCase):
    vertices=np.asarray([[0.,0.,0.],[.06,0.,0.],[0.,.05,0.],[0.,0.,.04]])

    def test_source_volume_and_clipped_cell_vertices_are_enclosed(self):
        cells,report=convex_cell_spheres(self.vertices,.012,include_certificates=True)
        rng=np.random.default_rng(42)
        points=np.vstack((self.vertices,rng.dirichlet(np.ones(4),5000)@self.vertices))
        centers=np.asarray([cell['center'] for cell in cells]);radii=np.asarray([cell['radius'] for cell in cells])
        self.assertTrue(np.all((np.linalg.norm(points[:,None]-centers[None],axis=-1)<=radii).any(1)))
        self.assertGreater(report['pruned_cells'],0)
        self.assertGreater(report['clipped_cells'],0)
        for certificate in report['certificates']:
            if certificate['clipped_vertices'] is None:continue
            distances=np.linalg.norm(np.asarray(certificate['clipped_vertices'])-certificate['sphere_center'],axis=1)
            self.assertTrue(np.all(distances<=certificate['sphere_radius']-report['padding_m']+1e-10))

    def test_translation_preserves_counts_and_radius(self):
        cells,report=convex_cell_spheres(self.vertices,.012)
        delta=np.asarray([.7,-.3,.4]);moved,other=convex_cell_spheres(self.vertices+delta,.012)
        self.assertEqual(report['sphere_count'],other['sphere_count'])
        self.assertTrue(np.allclose([cell['radius'] for cell in cells],[cell['radius'] for cell in moved],atol=1e-8))
        self.assertTrue(np.allclose(np.asarray([cell['center'] for cell in moved])-delta,
            [cell['center'] for cell in cells],atol=1e-8))

    def test_degenerate_source_falls_back_without_dropping_surface(self):
        points=np.asarray([[0.,0.,0.],[.04,0.,0.],[0.,.04,0.],[.04,.04,0.]])
        cells,report=convex_cell_spheres(points,.012)
        self.assertTrue(report['degenerate_hull_aabb_fallback'])
        self.assertEqual(report['grid_cells'],len(cells))

    def test_invalid_geometry_does_not_generate_a_partial_cover(self):
        with self.assertRaises(ValueError):convex_cell_spheres(self.vertices,0.)
        points=self.vertices.copy();points[0,0]=np.nan
        with self.assertRaises(ValueError):convex_cell_spheres(points)


if __name__=='__main__':
    unittest.main()
