import unittest
import numpy as np
from isaaclab_pipeline.grasp_collision_cover import convex_slab_cover,convex_box_cover,parcel_collision_boxes


class ConvexSlabContract(unittest.TestCase):
    def assert_covered(self,points,cover):
        centers=np.asarray([part['center'] for part in cover['parts']])
        half=np.asarray([part['dimensions'] for part in cover['parts']])/2
        inside=np.all(abs(points[:,None]-centers)<=half+1e-10,axis=2)
        self.assertTrue(np.all(np.any(inside,axis=1)))

    def test_box_volume_remains_fully_covered(self):
        corners=np.asarray([[x,y,z] for x in (-.12,.12) for y in (-.08,.08) for z in (-.05,.05)])
        cover=convex_slab_cover(corners)
        self.assert_covered(np.random.default_rng(42).uniform([-.12,-.08,-.05],[.12,.08,.05],(10000,3)),cover)
        self.assertEqual(cover['axis'],0)
        self.assertEqual(len(cover['parts']),6)

    def test_tetrahedron_interior_and_slice_interfaces_are_covered(self):
        vertices=np.asarray([[0.,0.,0.],[.3,0.,0.],[0.,.1,0.],[0.,0.,.1]])
        cover=convex_slab_cover(vertices)
        weights=np.random.default_rng(42).dirichlet(np.ones(4),10000)
        self.assert_covered(np.vstack([vertices,weights@vertices]),cover)
        # Empty far corners of the global AABB should not fill every slab.
        self.assertLess(cover['parts'][-1]['dimensions'][1],.1/3)

    def test_boundary_points_not_lost_at_cuts(self):
        vertices=np.asarray([[0.,0.,0.],[.3,0.,0.],[0.,.1,0.],[0.,0.,.1]])
        cover=convex_slab_cover(vertices,padding_m=0.)
        self.assert_covered(np.asarray([[x,.1*(1-x/.3),0.] for x in np.linspace(0.,.3,61)]),cover)

    def test_invalid_or_degenerate_inputs_fail(self):
        for points in (np.zeros((4,3)),np.full((4,3),np.nan),np.zeros((3,3))):
            with self.assertRaises(ValueError):
                convex_slab_cover(points)

    def test_recursive_cover_preserves_full_interior(self):
        rng=np.random.default_rng(42)
        vertices=rng.normal(size=(100,3));vertices/=np.linalg.norm(vertices,axis=1)[:,None]
        vertices*=np.asarray([.12,.08,.05])
        cover=convex_box_cover(vertices)
        self.assertLessEqual(len(cover['parts']),16)
        self.assert_covered(vertices,cover)
        weights=rng.dirichlet(np.ones(len(vertices)),1000)
        self.assert_covered(weights@vertices,cover)
        volume=sum(np.prod(part['dimensions']) for part in cover['parts'])
        self.assertLess(volume,np.prod(np.ptp(vertices,axis=0)))

    def test_exact_box_needs_no_unnecessary_partition(self):
        vertices=np.asarray([[x,y,z] for x in (-.1,.1) for y in (-.05,.05) for z in (-.03,.03)])
        cover=convex_box_cover(vertices)
        self.assertEqual(len(cover['parts']),1)
        self.assert_covered(vertices,cover)

    def test_target_attachment_identity_preserved_and_other_parts_follow_pose(self):
        boxes=[dict(name=f'parcel_{i:02d}',index=i,center=[1.,2.,3.],
            quaternion_wxyz=[2**-.5,0.,0.,2**-.5],dimensions=[.2,.1,.1]) for i in range(2)]
        cover=dict(parts=[dict(center=[.05,0.,0.],dimensions=[.1]*3)])
        result=parcel_collision_boxes(boxes,{0:cover,1:cover},target_index=0)
        self.assertIs(result[0],boxes[0])
        self.assertEqual(result[1]['source_object'],'parcel_01')
        np.testing.assert_allclose(result[1]['center'],[1.,2.05,3.])
        boxes[1]['center']=[2.,2.,3.]
        shifted=parcel_collision_boxes(boxes,{0:cover,1:cover},target_index=0)
        np.testing.assert_allclose(shifted[1]['center'],[2.,2.05,3.])
        self.assertEqual(parcel_collision_boxes(boxes,None),boxes)

    def test_missing_source_cover_does_not_silently_drop_an_obstacle(self):
        with self.assertRaises(KeyError):
            parcel_collision_boxes([dict(name='parcel',index=0,quaternion_wxyz=[1,0,0,0])],{})


if __name__=='__main__':
    unittest.main()
