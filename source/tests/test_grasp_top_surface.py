import unittest
import numpy as np

from isaaclab_pipeline.grasp_top_surface import top_opposed_candidates


class TopSurfaceTests(unittest.TestCase):
    def test_relaxed_angles_still_reject_outside_limits(self):
        for axis,angle,expected in [('x',30,True),('x',45,False),
                ('y',30,True),('y',37,False),('z',30,True),('z',40,False)]:
            with self.subTest(axis=axis,angle=angle):
                from scipy.spatial.transform import Rotation
                pose=self.pose()
                pose[:3,:3]=Rotation.from_euler(axis,angle,degrees=True).as_matrix()@pose[:3,:3]
                pose[:3,3]=np.array([0.,0.,.4])-.195*pose[:3,2]
                keep,_,_=top_opposed_candidates(pose[None],self.cloud(.06,.08),[0,0,1],.128)
                self.assertEqual(bool(keep[0]),expected)

    def test_relaxed_height_and_center_limits(self):
        for offset,expected in [(-.05,True),(.035,True),(-.061,False),(.041,False)]:
            with self.subTest(height=offset):
                pose=self.pose();pose[2,3]+=offset
                keep,_,_=top_opposed_candidates(pose[None],self.cloud(),[0,0,1],.128)
                self.assertEqual(bool(keep[0]),expected)
        for offset,expected in [(.022,True),(.027,False)]:
            with self.subTest(center=offset):
                pose=self.pose();pose[0,3]=offset
                keep,_,_=top_opposed_candidates(pose[None],self.cloud(.04,.08),[0,0,1],.128)
                self.assertEqual(bool(keep[0]),expected)

    def cloud(self,width=.08,length=.12):
        x,y=np.meshgrid(np.linspace(-width/2,width/2,35),np.linspace(-length/2,length/2,40))
        return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.4)))

    def pose(self):
        pose=np.eye(4);pose[:3,:3]=np.diag([1.,-1.,-1.]);pose[2,3]=.595
        return pose

    def test_top_opposed_passes_without_changing_model_pose(self):
        poses=self.pose()[None];before=poses.copy()
        keep,report,reasons=top_opposed_candidates(poses,self.cloud(),[0,0,1],.128)
        self.assertTrue(keep[0]);self.assertEqual(reasons,['accepted'])
        np.testing.assert_array_equal(poses,before);self.assertFalse(report['poses_modified'])

    def test_side_and_corner_and_too_wide_are_not_fallbacks(self):
        top=self.pose();side=np.eye(4);side[:3,:3]=[[0,0,1],[0,1,0],[-1,0,0]]
        side[:3,3]=[-.195,0,.4]
        angle=np.pi/4;rotation=np.asarray([[np.cos(angle),-np.sin(angle),0],
            [np.sin(angle),np.cos(angle),0],[0,0,1]])
        corner=top.copy();corner[:3,:3]=rotation@corner[:3,:3]
        keep,_,reasons=top_opposed_candidates(np.asarray([side,corner]),self.cloud(),[0,0,1],.128)
        self.assertFalse(keep.any());self.assertEqual(reasons[0],'not_top_approach')
        self.assertEqual(reasons[1],'closing_axis_not_opposed_edges')
        keep,_,reasons=top_opposed_candidates(top[None],self.cloud(.15,.18),[0,0,1],.128)
        self.assertFalse(keep[0]);self.assertEqual(reasons[0],'top_span_exceeds_open_aperture')

    def test_tilted_top_is_evaluated_in_observed_plane_not_camera_axes(self):
        angle=np.deg2rad(15);rotation=np.asarray([[np.cos(angle),0,np.sin(angle)],
            [0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        pose=self.pose();pose[:3,:3]=rotation@pose[:3,:3];pose[:3,3]=rotation@pose[:3,3]
        keep,_,_=top_opposed_candidates(pose[None],self.cloud()@rotation.T,[0,0,1],.128)
        self.assertTrue(keep[0])

    def test_insufficient_geometry_explicit_not_side_fallback(self):
        keep,report,_=top_opposed_candidates(self.pose()[None],np.zeros((2,3)),[0,0,1],.128)
        self.assertFalse(keep[0]);self.assertFalse(report['available'])

    def test_sloped_large_top_is_not_truncated_into_a_fitting_small_rectangle(self):
        angle=np.deg2rad(15.);rotation=np.asarray([[np.cos(angle),0,np.sin(angle)],
            [0,1,0],[-np.sin(angle),0,np.cos(angle)]])
        cloud=self.cloud(.15,.19)
        side=np.column_stack((np.full(120,-.075),np.linspace(-.095,.095,120),np.linspace(.32,.4,120)))
        cloud=np.vstack((cloud,side))@rotation.T
        pose=self.pose();pose[:3,:3]=rotation@pose[:3,:3];pose[:3,3]=rotation@pose[:3,3]
        keep,report,reasons=top_opposed_candidates(pose[None],cloud,[0,0,1],.128)
        self.assertFalse(keep[0]);self.assertEqual(reasons[0],'top_span_exceeds_open_aperture')
        self.assertGreater(min(report['top_rectangle_sides_m']),.14)

    def test_noisy_visible_face_gives_the_same_rectangle_on_every_call(self):
        rng=np.random.default_rng(3);cloud=self.cloud(.07,.15)
        cloud[:,2]+=rng.normal(0.,.0012,len(cloud))
        side=np.column_stack((np.full(400,-.035),rng.uniform(-.075,.075,400),rng.uniform(.3,.4,400)))
        cloud=np.vstack((cloud,side))
        poses=np.repeat(self.pose()[None],3,axis=0)
        poses[1,1,3]=.05;poses[2,0,3]=.03
        reports=[top_opposed_candidates(poses,cloud,[0,0,1],.128) for _ in range(10)]
        for keep,report,_ in reports[1:]:
            np.testing.assert_array_equal(keep,reports[0][0])
            np.testing.assert_allclose(report['top_rectangle_sides_m'],
                reports[0][1]['top_rectangle_sides_m'],atol=1e-9)
            np.testing.assert_allclose(report['normal_robot'],reports[0][1]['normal_robot'],atol=1e-9)
