import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline.grasp_collision_cover import oriented_box_cover,parcel_collision_boxes


class OrientedBoxContract(unittest.TestCase):
    def vertices(self):
        rotation=Rotation.from_euler('xyz',[.2,.4,.7]).as_matrix()
        corners=np.asarray([[x,y,z] for x in (-.12,.12) for y in (-.08,.08)
            for z in (-.015,.015)])
        return corners@rotation.T+[.03,-.02,.01]

    def test_source_vertices_and_entire_convex_interior_are_covered(self):
        vertices=self.vertices();cover=oriented_box_cover(vertices)
        points=np.vstack([vertices,np.random.default_rng(42).dirichlet(np.ones(8),2000)@vertices])
        local=(points-cover['center'])@np.asarray(cover['rotation'])
        self.assertTrue(np.all(abs(local)<=np.asarray(cover['dimensions'])/2+1e-10))
        self.assertLess(cover['fitted_volume_m3'],cover['source_aabb_volume_m3']*.5)

    def test_repeated_fit_is_deterministic_and_does_not_change_source(self):
        vertices=self.vertices();before=vertices.copy()
        self.assertEqual(oriented_box_cover(vertices),oriented_box_cover(vertices))
        np.testing.assert_array_equal(vertices,before)

    def test_single_identity_and_world_pose_include_selected_target(self):
        vertices=self.vertices();cover=oriented_box_cover(vertices)
        rotation=Rotation.from_euler('xyz',[.3,-.4,.8]).as_matrix()
        quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        boxes=[dict(name='parcel_00',index=0,center=[1.,2.,3.],quaternion_wxyz=quat.tolist(),
            dimensions=np.ptp(vertices,axis=0).tolist(),mass_kg=.3)]
        actual=parcel_collision_boxes(boxes,{0:cover},target_index=0)
        self.assertEqual(len(actual),1)
        self.assertEqual(actual[0]['name'],'parcel_00')
        self.assertEqual(actual[0]['mass_kg'],.3)
        world=vertices@rotation.T+boxes[0]['center']
        local=(world-actual[0]['center'])@quat_wxyz_to_matrix(actual[0]['quaternion_wxyz'])
        self.assertTrue(np.all(abs(local)<=np.asarray(actual[0]['dimensions'])/2+1e-9))
        shifted=parcel_collision_boxes([dict(boxes[0],center=[2.,2.,3.])],{0:cover},0)
        np.testing.assert_allclose(np.asarray(shifted[0]['center'])-actual[0]['center'],[1.,0.,0.])

    def test_degenerate_and_nonfinite_inputs_are_not_silently_accepted(self):
        for vertices in (np.zeros((4,3)),np.full((4,3),np.nan),np.zeros((3,3))):
            with self.assertRaises(ValueError):
                oriented_box_cover(vertices)
        with self.assertRaises(ValueError):
            oriented_box_cover(self.vertices(),padding_m=-.001)

    def test_fit_restores_existing_blas_limits_including_error_exit(self):
        from threadpoolctl import threadpool_info
        original={item['filepath']:item['num_threads'] for item in threadpool_info()
            if item['user_api']=='blas'}
        oriented_box_cover(self.vertices())
        with self.assertRaises(ValueError):
            oriented_box_cover(np.zeros((4,3)))
        restored={item['filepath']:item['num_threads'] for item in threadpool_info()
            if item['user_api']=='blas'}
        self.assertTrue(original)
        self.assertEqual(original,{key:restored[key] for key in original})


if __name__=='__main__':
    unittest.main()
