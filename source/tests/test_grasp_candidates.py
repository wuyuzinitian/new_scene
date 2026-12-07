import unittest
import numpy as np
from isaaclab_pipeline.grasp_candidates import gravity_stability_utility,observed_pad_contact,contact_visibility_report,same_failed_contact,grasp_ranking_key,insertion_backoffs,visible_body_report,observed_pad_patch


class PadPatchRankingContract(unittest.TestCase):
    geometry=dict(pad_half_extents_m=[.00375,.015,.035],closing_span_m=[-.04,.04],pad_center_z_m=.195)

    def test_antipodal_evidence_precedes_unsupported_high_model_score(self):
        supported=grasp_ranking_key(.4,-2.,'observed-antipodal',
            bilateral_visible_patch=True,bilateral_outward_normal_evidence=True)
        hidden=grasp_ranking_key(.99,0.,'observed-antipodal')
        self.assertGreater(supported,hidden)
        self.assertTrue(np.isfinite(hidden).all())

    def test_antipodal_mode_keeps_original_pose_first_at_equal_evidence(self):
        original=grasp_ranking_key(.5,-2.,'observed-antipodal',bilateral_visible_patch=True)
        shifted=grasp_ranking_key(.99,0.,'observed-antipodal',insertion_backoff_m=.02,
            bilateral_visible_patch=True)
        self.assertGreater(original,shifted)

    def test_no_camera_normal_is_not_bilateral_outward_evidence(self):
        report=observed_pad_patch(self.points((-.01,.01),(.175,.215)),self.geometry)
        self.assertTrue(report['available'])
        self.assertFalse(report['bilateral_outward_normal_evidence'])

    def test_observed_surround_grip_precedes_local_crop_but_keeps_both(self):
        surround=grasp_ranking_key(.6,-2.,'contact-patch',visible_body_fit=True,pad_patch_score=.1)
        crop=grasp_ranking_key(.99,0.,'contact-patch',visible_body_fit=False,pad_patch_score=.9)
        self.assertGreater(surround,crop)
        self.assertTrue(np.isfinite(crop).all())

    def points(self,y_bounds,z_bounds):
        y,z=np.meshgrid(np.linspace(*y_bounds,10),np.linspace(*z_bounds,12))
        return np.vstack([np.column_stack([np.full(y.size,x),y.ravel(),z.ravel()]) for x in (-.04,.04)])

    def test_observed_central_faces_outrank_tip_corners_without_changing_model_score(self):
        center=observed_pad_patch(self.points((-.01,.01),(.175,.215)),self.geometry)
        corner=observed_pad_patch(self.points((.014,.0148),(.225,.227)),self.geometry)
        self.assertTrue(center['available'])
        self.assertGreater(center['score'],corner['score'])
        self.assertGreater(grasp_ranking_key(.6,-2.,'contact-patch',pad_patch_score=center['score']),
            grasp_ranking_key(.99,0.,'contact-patch',pad_patch_score=corner['score']))
        self.assertIn('no hidden body',center['scope'])

    def test_sparse_single_jaw_is_kept_as_zero_score_fallback(self):
        points=self.points((-.01,.01),(.175,.215));points=points[points[:,0]<0.]
        report=observed_pad_patch(points,self.geometry)
        self.assertFalse(report['available'])
        self.assertEqual(report['score'],0.)
        self.assertTrue(np.isfinite(grasp_ranking_key(.9,-1.,'contact-patch',pad_patch_score=report['score'])).all())

    def test_parallel_jaw_symmetry_preserves_score(self):
        points=self.points((-.007,.01),(.185,.22))
        original=observed_pad_patch(points,self.geometry)
        points[:,:2]*=-1.
        symmetric=observed_pad_patch(points,self.geometry)
        self.assertAlmostEqual(original['score'],symmetric['score'])

    def test_one_sided_slice_extrema_do_not_invent_a_second_pad_patch(self):
        points=self.points((-.01,.01),(.175,.215))
        points[len(points)//2:,0]=-.015
        geometry=dict(self.geometry,closing_span_m=[-.04,-.015],contact_aperture_m=.08)
        report=observed_pad_patch(points,geometry)
        self.assertFalse(report['available'])
        self.assertEqual(report['score'],0.)
        self.assertEqual(report['physical_inner_faces_x_m'],[-.04,.04])
        self.assertGreater(report['per_jaw'][0]['point_count'],0)
        self.assertEqual(report['per_jaw'][1]['point_count'],0)
        points[:,:2]*=-1
        mirrored=observed_pad_patch(points,dict(geometry,closing_span_m=[.015,.04]))
        self.assertEqual(mirrored['score'],0.)
        self.assertEqual(mirrored['per_jaw'][0]['point_count'],0)

    def test_bad_aperture_cannot_generate_a_patch_score(self):
        points=self.points((-.01,.01),(.175,.215))
        for value in (float('nan'),float('inf'),-.01):
            with self.assertRaises(ValueError):
                observed_pad_patch(points,dict(self.geometry,contact_aperture_m=value))

    def test_oblique_single_plane_is_not_treated_as_opposing_visible_faces(self):
        chunks=[]
        for side in (-1.,1.):
            x,y=np.meshgrid(side*.04+np.linspace(-.0025,.0025,8),np.linspace(-.01,.01,9))
            chunks.append(np.column_stack([x.ravel(),y.ravel(),.195+.6*x.ravel()]))
        points=np.vstack(chunks)
        report=observed_pad_patch(points,self.geometry,camera_axis_local=[0.,0.,1.])
        self.assertTrue(report['available'])
        self.assertTrue(report['visible_normal_contradiction'])
        self.assertTrue(report['per_jaw'][0]['surface_normal']['confident'])
        points[:,:2]*=-1
        mirror=observed_pad_patch(points,self.geometry,camera_axis_local=[0.,0.,1.])
        self.assertTrue(mirror['visible_normal_contradiction'])
        ordinary=grasp_ranking_key(.5,-2.,'contact-patch',pad_patch_score=.01)
        contradicted=grasp_ranking_key(.99,0.,'contact-patch',pad_patch_score=.9,
            visible_normal_contradiction=True)
        self.assertGreater(ordinary,contradicted)
        self.assertTrue(np.isfinite(contradicted).all())

    def test_tangent_or_missing_normals_are_unknown_not_a_new_rejection_gate(self):
        points=self.points((-.01,.01),(.175,.215))
        for camera in (None,[0.,0.,1.]):
            report=observed_pad_patch(points,self.geometry,camera_axis_local=camera)
            self.assertFalse(report['visible_normal_contradiction'])
            self.assertTrue(report['available'])
        for camera in ([0.,0.,0.],[np.nan,0.,1.],[1.,0.]):
            with self.assertRaises(ValueError):
                observed_pad_patch(points,self.geometry,camera_axis_local=camera)

    def test_nonfinite_geometry_is_not_sortable(self):
        points=self.points((-.01,.01),(.175,.215));points[0,0]=np.nan
        with self.assertRaises(ValueError):observed_pad_patch(points,self.geometry)
        with self.assertRaises(ValueError):grasp_ranking_key(.9,0.,'contact-patch',pad_patch_score=np.nan)


class CandidateRankingContract(unittest.TestCase):
    def test_aperture_solver_ignores_points_outside_the_fixed_pad_sweep(self):
        rng=np.random.default_rng(170)
        points=np.column_stack((rng.uniform(-.04,.04,400),rng.uniform(-.012,.012,400),
            rng.uniform(.175,.215,400)))
        outside=np.column_stack((rng.uniform(-1.,1.,4000),np.full(4000,.1),
            rng.uniform(.17,.22,4000)))
        args=([0.,.7],[.128,0.],[.18,.20],[.00375,.015,.035],.128)
        expected=observed_pad_contact(points,*args)
        self.assertIsNotNone(expected)
        np.testing.assert_equal(observed_pad_contact(np.vstack((points,outside)),*args),expected)
        self.assertEqual(len(points),400)

    def test_visible_body_priority_retains_unverified_side_grips_as_fallback(self):
        self.assertGreater(grasp_ranking_key(.6,-2.,'visible-body',visible_body_fit=True),
            grasp_ranking_key(.99,0.,'visible-body',visible_body_fit=False))
        self.assertGreater(grasp_ranking_key(.8,-1.,'visible-body'),grasp_ranking_key(.9,-3.,'visible-body'))

    def test_whole_visible_span_not_a_small_crop_decides_ranking(self):
        points=np.column_stack([np.linspace(-.054,.054,100),np.zeros(100),np.full(100,.195)])
        self.assertTrue(visible_body_report(points,[1,0,0],[0,0,1],.12)['preferred'])
        # A thin local crop may fit, while the full observed package does not.
        points[:,0]=np.linspace(-.004,.18,100)
        self.assertFalse(visible_body_report(points,[1,0,0],[0,0,1],.12)['preferred'])

    def test_visible_body_ranking_does_not_assert_hidden_underside_fit(self):
        points=np.column_stack([np.linspace(-.04,.04,100),np.zeros(100),np.full(100,.195)])
        self.assertFalse(visible_body_report(points,[0,0,1],[0,0,1],.12)['preferred'])
        with self.assertRaises(ValueError):
            visible_body_report(np.full((12,3),np.nan),[1,0,0],[0,0,1],.12)

    def test_insertion_search_keeps_legacy_and_expands_both_directions_only_when_selected(self):
        legacy=insertion_backoffs()
        self.assertEqual(legacy,(.02,.01,0.,.03,.04,.05))
        expanded=insertion_backoffs('bidirectional')
        self.assertTrue(set(legacy).issubset(expanded))
        self.assertEqual(min(expanded),-.03)
        self.assertEqual(max(expanded),.05)
        self.assertEqual(len(set(expanded)),len(expanded))
        self.assertEqual(expanded[0],0.)

    def test_invalid_insertion_mode_is_not_silent(self):
        with self.assertRaises(ValueError):
            insertion_backoffs('unchecked')

    def test_learned_mode_checks_all_unshifted_poses_before_modified_ones(self):
        self.assertGreater(grasp_ranking_key(.6,-4.,'learned',0.),
            grasp_ranking_key(.99,0.,'learned',.01))
        self.assertGreater(grasp_ranking_key(.9,-4.,'learned',0.),
            grasp_ranking_key(.6,0.,'learned',0.))

    def test_model_first_mode_preserves_learned_confidence_priority(self):
        self.assertGreater(grasp_ranking_key(.9,-4.,'model'),grasp_ranking_key(.4,0.,'model'))
        self.assertLess(grasp_ranking_key(.9,-4.,'stability'),grasp_ranking_key(.4,0.,'stability'))

    def test_same_model_pose_uses_geometry_to_choose_backoff(self):
        self.assertGreater(grasp_ranking_key(.9,-1.,'model'),grasp_ranking_key(.9,-4.,'model'))

    def test_invalid_ranking_is_not_a_silent_fallback(self):
        with self.assertRaises(ValueError):
            grasp_ranking_key(.5,0.,'unknown')
        with self.assertRaises(ValueError):
            grasp_ranking_key(np.nan,0.,'model')

    def test_failed_contact_does_not_blacklist_ten_mm_deeper_insertion(self):
        old=np.eye(4);deeper=old.copy();deeper[2,3]+=.01
        self.assertFalse(same_failed_contact(deeper,old))
        nearby=old.copy();nearby[2,3]+=.001
        self.assertTrue(same_failed_contact(nearby,old))

    def test_failed_contact_blacklist_respects_jaw_symmetry_but_not_new_roll(self):
        old=np.eye(4);sym=old.copy();sym[:3,:2]*=-1
        self.assertTrue(same_failed_contact(sym,old))
        roll=old.copy();angle=np.deg2rad(10.)
        roll[:2,:2]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
        self.assertFalse(same_failed_contact(roll,old))

    def test_visible_one_sided_in_plane_contact_is_rejected(self):
        report=contact_visibility_report([-.049,-.009],[1.,0.,0.],[0.,0.,-1.])
        self.assertFalse(report['passed'])

    def test_hidden_lower_face_is_not_required_for_a_side_grip(self):
        report=contact_visibility_report([-.049,-.009],[0.,0.,1.],[0.,0.,-1.])
        self.assertTrue(report['passed'])

    def test_two_sided_visible_patch_is_retained(self):
        self.assertTrue(contact_visibility_report([-.005,.005],[1.,0.,0.],[0.,0.,-1.])['passed'])

    def test_depth_offset_along_gravity_is_not_a_torque(self):
        vertical,lever=gravity_stability_utility(.7,[0.,0.,.245],[0.,0.,1.])
        side,side_lever=gravity_stability_utility(.9,[0.,0.,.245],[1.,0.,0.])
        self.assertAlmostEqual(lever,0.)
        self.assertAlmostEqual(side_lever,.05)
        self.assertGreater(vertical,side)

    def test_centered_same_pose_keeps_model_order(self):
        low,_=gravity_stability_utility(.6,[0.,0.,.195],[0.,0.,1.])
        high,_=gravity_stability_utility(.8,[0.,0.,.195],[0.,0.,1.])
        self.assertGreater(high,low)

    def estimate(self,z):
        x,y=np.meshgrid(np.linspace(-.055,.055,30),np.linspace(-.01,.01,8))
        points=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,z)])
        return observed_pad_contact(points,[0.,.1,.7],[.128,.108,0.],
            [.177,.181,.201],[.00375,.015,.035],.12)

    def test_fixed_model_roi_must_not_admit_unreachable_pad_tip(self):
        self.assertIsNone(self.estimate(.230))

    def test_reachable_wide_grasp_uses_current_patch_width(self):
        result=self.estimate(.195)
        self.assertIsNotNone(result)
        self.assertGreater(result['observed_width_m'],.10)
        self.assertLess(result['expected_contact_angle_rad'],.2)
        self.assertEqual(result['width_source'],'observed_partial_surface_quantiles')
        self.assertFalse(result['closed_width_verified'])
        self.assertFalse(result['unseen_extent_bounded'])
        self.assertTrue(result['requires_contact_feedback'])
        self.assertTrue(result['two_sided_observed_span'])

    def test_one_sided_patch_remains_an_explicit_uncertain_estimate(self):
        points=np.column_stack([np.linspace(.01,.05,1000),np.zeros(1000),np.full(1000,.195)])
        result=observed_pad_contact(points,[0.,.7],[.128,0.],[.195,.195],[.00375,.015,.035],.128)
        self.assertIsNotNone(result)
        self.assertFalse(result['two_sided_observed_span'])
        self.assertFalse(result['closed_width_verified'])

    def test_aperture_and_contact_slice_are_solved_together_on_sloping_surface(self):
        x,y=np.meshgrid(np.linspace(-.05,.06,600),np.linspace(-.01,.01,5))
        points=np.column_stack([x.ravel(),y.ravel(),(.21+.2*x).ravel()])
        angles=np.linspace(0.,.7,64)
        gaps=.128*(1.-angles/.7)
        centers=.177+.024*angles/.7
        result=observed_pad_contact(points,angles,gaps,centers,[.00375,.015,.035],.12)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result['observed_width_m'],np.ptp(result['closing_span_m']))
        self.assertLessEqual(abs(result['aperture_depth_residual_m']),.001)
        self.assertAlmostEqual(result['contact_aperture_m'],2.*max(abs(np.asarray(result['closing_span_m']))))
        self.assertAlmostEqual(result['contact_aperture_m'],
            np.interp(result['expected_contact_angle_rad'],angles,gaps),delta=.001)
        self.assertLess(result['observed_width_m'],result['broad_width_m'])

    def test_offset_visible_span_needs_larger_fixed_center_aperture(self):
        points=np.column_stack([np.linspace(-.05,.05,1000),np.zeros(1000),np.full(1000,.195)])
        lookup=([0.,.7],[.128,0.],[.195,.195],[.00375,.015,.035],.128)
        centered=observed_pad_contact(points,*lookup)
        shifted=points.copy();shifted[:,0]+=.01
        offcenter=observed_pad_contact(shifted,*lookup)
        legacy=observed_pad_contact(shifted,*lookup,aperture_model='span')
        self.assertAlmostEqual(centered['observed_width_m'],offcenter['observed_width_m'])
        self.assertAlmostEqual(offcenter['contact_aperture_m']-centered['contact_aperture_m'],.02)
        self.assertLess(offcenter['expected_contact_angle_rad'],centered['expected_contact_angle_rad'])
        self.assertAlmostEqual(legacy['contact_aperture_m'],legacy['observed_width_m'])
        self.assertGreater(legacy['expected_contact_angle_rad'],offcenter['expected_contact_angle_rad'])

    def test_narrow_patch_outside_open_jaws_is_not_a_reachable_fixed_pose(self):
        points=np.column_stack([np.linspace(.09,.11,100),np.zeros(100),np.full(100,.195)])
        self.assertIsNone(observed_pad_contact(points,[0.,.7],[.128,0.],
            [.195,.195],[.00375,.015,.035],.128))

    def test_contact_aperture_model_is_explicit(self):
        with self.assertRaises(ValueError):
            observed_pad_contact(np.zeros((20,3)),[0.,.7],[.128,0.],
                [.195,.195],[.00375,.015,.035],.128,aperture_model='unknown')


if __name__=='__main__':
    unittest.main()
