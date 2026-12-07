import unittest
import numpy as np
from isaaclab_pipeline.grasp_contact import (opposing_contact_report,bilateral_target_contact_report,
    friction_contact_diagnostic,preload_contact_report,pad_contact_location_diagnostic,moving_friction_coefficient)


class PhysicalContactContract(unittest.TestCase):
    def test_passive_pad_spring_verifies_units_and_keeps_every_other_collider_rigid(self):
        from isaaclab_pipeline.grasp_materials import pad_contact_preset,pad_contact_evidence
        preset=pad_contact_preset('spring-100k')
        pads=[dict(preset,prim=side) for side in ('left','right')]
        rigid=[dict(pad_contact_preset('rigid'),prim='metal')]
        report=pad_contact_evidence('spring-100k',pads,rigid)
        self.assertFalse(report['calibrated'])
        self.assertAlmostEqual(report['single_contact_static_125n_deflection_m'],.00125)
        for altered,other in (([dict(pads[0],acceleration_spring=True),pads[1]],rigid),
                ([dict(pads[0],stiffness_n_m=float('nan')),pads[1]],rigid),
                (pads,[dict(rigid[0],stiffness_n_m=100000.)]),(pads,[]),([pads[0]]*2,rigid)):
            with self.assertRaises(ValueError):pad_contact_evidence('spring-100k',altered,other)
        with self.assertRaises(ValueError):pad_contact_preset('guessed_hardware')

    def test_actual_material_pair_evidence_and_usd_float_rounding(self):
        from isaaclab_pipeline.grasp_materials import material_binding_evidence
        parcel=dict(static_friction=.60000002384,dynamic_friction=.44999998808,
            friction_combine_mode='max')
        finger=dict(static_friction=1.20000004768,dynamic_friction=1.04999995232,
            friction_combine_mode='max')
        report=material_binding_evidence('separated-moderate',[parcel]*9,[finger]*2)
        self.assertFalse(report['calibrated'])
        self.assertEqual(report['parcel_chute']['dynamic_friction'],parcel['dynamic_friction'])
        self.assertEqual(report['finger_parcel']['dynamic_friction'],finger['dynamic_friction'])

    def test_stale_missing_or_wrong_material_bindings_stop(self):
        from isaaclab_pipeline.grasp_materials import material_binding_evidence
        parcel=dict(static_friction=.6,dynamic_friction=.45,friction_combine_mode='max')
        finger=dict(static_friction=1.2,dynamic_friction=1.05,friction_combine_mode='max')
        for parcels,pads in (([],[finger]),([parcel],[]),([finger],[finger]),
                ([parcel],[dict(finger,dynamic_friction=float('nan'))]),
                ([dict(parcel,friction_combine_mode='average')],[finger])):
            with self.assertRaises(ValueError):
                material_binding_evidence('separated-moderate',parcels,pads)

    def test_separated_pair_uses_actual_max_combine_not_floor_friction(self):
        parcel=dict(static_friction=.35,dynamic_friction=.30,friction_combine_mode='max')
        finger=dict(static_friction=1.2,dynamic_friction=1.05,friction_combine_mode='max')
        self.assertEqual(moving_friction_coefficient([parcel,finger,finger],pair_combination=True),1.05)
        self.assertEqual(moving_friction_coefficient([parcel,parcel],pair_combination=True),.30)
        for rows in ([parcel],[parcel,dict(finger,friction_combine_mode='average')],
                     [parcel,dict(static_friction=1.2,dynamic_friction=1.05)]):
            with self.assertRaises(ValueError):
                moving_friction_coefficient(rows,pair_combination=True)

    def test_material_presets_are_scoped_and_retain_legacy(self):
        from isaaclab_pipeline.grasp_materials import material_preset
        self.assertEqual(material_preset('separated')['parcel'],(.35,.30))
        self.assertEqual(material_preset('separated')['finger'],(1.2,1.05))
        self.assertEqual(material_preset('legacy')['parcel'],(1.2,1.05))
        self.assertEqual(material_preset('separated-moderate')['parcel'],(.6,.45))
        self.assertEqual(material_preset('separated-low-drag')['parcel'],(.6,.35))
        self.assertEqual(material_preset('separated-low-drag')['finger'],(1.2,1.05))
        with self.assertRaises(ValueError):material_preset('unverified')

    def test_moving_contact_uses_recorded_dynamic_bound(self):
        materials=[dict(static_friction=1.2,dynamic_friction=1.05)]*2
        mu=moving_friction_coefficient(materials)
        self.assertEqual(mu,1.05)
        points=np.asarray([[.04,0.,0.],[-.04,0.,0.]])
        normals=np.asarray([[10.,11.,0.],[-10.,11.,0.]])
        self.assertTrue(friction_contact_diagnostic(normals,normals*0.,points,1.2)['point_friction_antipodal_possible'])
        self.assertFalse(friction_contact_diagnostic(normals,normals*0.,points,mu)['point_friction_antipodal_possible'])
        for values in ([],[dict(static_friction=1.2,dynamic_friction=0.)],
                       [dict(static_friction=float('nan'),dynamic_friction=1.05)]):
            with self.assertRaises(ValueError):moving_friction_coefficient(values)

    def test_pad_only_model_requires_distinct_verified_metal(self):
        from isaaclab_pipeline.grasp_materials import material_binding_evidence,material_preset
        preset=material_preset('separated-pad')
        self.assertEqual(preset['metal'],(.6,.45))
        def row(group):
            return dict(zip(('static_friction','dynamic_friction'),preset[group]),friction_combine_mode='max')
        report=material_binding_evidence('separated-pad',[row('parcel')],[row('finger')],[row('metal')])
        self.assertEqual(report['finger_parcel']['dynamic_friction'],1.05)
        for metals in (None,[],[row('finger')]):
            with self.assertRaises(ValueError):
                material_binding_evidence('separated-pad',[row('parcel')],[row('finger')],metals)

    def test_passive_stability_does_not_claim_sorting_success(self):
        from isaaclab_pipeline.grasp_material_stability import passive_stability_report
        p=np.zeros((3,2,3));v=np.zeros((3,2,6))
        report=passive_stability_report(p[0],p,v)
        self.assertTrue(report['all_passively_stable'])
        self.assertFalse(report['sorting_task_verified'])
        v[-1,1,0]=.006
        self.assertFalse(passive_stability_report(p[0],p,v)['all_passively_stable'])
        with self.assertRaises(ValueError):passive_stability_report(p[0],p,np.full_like(v,np.nan))

    def test_whole_finger_sensor_cannot_assume_rubber_when_metal_has_lower_friction(self):
        from isaaclab_pipeline.grasp_materials import sensed_finger_friction_bound
        plain=dict(static_friction=.6,dynamic_friction=.45,friction_combine_mode='max')
        pads=[dict(plain,static_friction=1.2,dynamic_friction=1.05,prim=side)
            for side in ('pad_left','pad_right')]
        metals=[dict(plain,prim=side) for side in ('metal_left','metal_right')]
        parcel=dict(plain,material_model='separated-pad',bindings=[plain],metal_bindings=metals)
        self.assertEqual(sensed_finger_friction_bound(parcel,pads),.45)
        self.assertEqual(sensed_finger_friction_bound(dict(plain,material_model='separated-moderate'),pads),1.05)
        for rows in (None,[],[dict(metals[0],dynamic_friction=1.05)],[metals[0]]*2):
            with self.assertRaises(ValueError):
                sensed_finger_friction_bound(dict(parcel,metal_bindings=rows),pads)

    def test_pad_location_is_diagnostic_and_respects_rotated_frames(self):
        frames=np.tile(np.eye(4),(2,1,1));frames[:,:3,3]=[[1.,2.,3.],[-1.,0.,0.]]
        frames[0,:3,:3]=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        half=np.tile([.015,.035,.00375],(2,1))
        points=frames[:,:3,3].copy();points[0]+=[0.,.025,0.]
        report=pad_contact_location_diagnostic(points,frames,half)
        self.assertFalse(report['used_for_acceptance'])
        self.assertAlmostEqual(report['per_jaw'][0]['outside_box_distance_m'],.01)
        self.assertEqual(report['per_jaw'][1]['outside_box_distance_m'],0.)

    def test_missing_pad_contact_and_invalid_frame_are_not_fabricated(self):
        frames=np.tile(np.eye(4),(2,1,1));half=np.ones((2,3))*.01
        report=pad_contact_location_diagnostic(np.full((2,3),np.nan),frames,half)
        self.assertFalse(any(row['available'] for row in report['per_jaw']))
        frames[0,0,0]=2.
        with self.assertRaises(ValueError):
            pad_contact_location_diagnostic(np.zeros((2,3)),frames,half)

    def test_preload_policy_is_explicit_and_fails_closed(self):
        normal=np.asarray([[10.,10.,0.],[-10.,10.,0.]])
        points=np.asarray([[.04,0.,0.],[-.04,0.,0.]])
        geometry=friction_contact_diagnostic(normal,np.zeros((2,3)),points,1.2)
        self.assertFalse(preload_contact_report(normal[None],points)['passed'])
        self.assertFalse(preload_contact_report(normal[None],points,'friction-cone')['passed'])
        selected=preload_contact_report(normal[None],points,'friction-cone',geometry)
        self.assertTrue(selected['passed'])
        self.assertFalse(selected['normal_only_passed'])
        with self.assertRaises(ValueError):
            preload_contact_report(normal[None],points,'unknown')

    def test_nonopposing_normals_can_have_antipodal_friction_cones(self):
        normal=np.asarray([[10.,10.,0.],[-10.,10.,0.]])
        friction=np.asarray([[10.,-10.,0.],[-10.,-10.,0.]])
        points=np.asarray([[.04,0.,0.],[-.04,0.,0.]])
        self.assertFalse(opposing_contact_report(normal[None],points)['passed'])
        report=friction_contact_diagnostic(normal,friction,points,1.2)
        self.assertTrue(report['point_friction_antipodal_possible'])
        self.assertFalse(report['used_for_acceptance'])
        self.assertFalse(report['full_6d_wrench_closure_proven'])
        np.testing.assert_allclose(report['sum_contact_force_w_n'],0.)
        np.testing.assert_allclose(report['required_mu_per_contact'],[1.,1.])
        self.assertFalse(friction_contact_diagnostic(normal,friction,points,.5)['point_friction_antipodal_possible'])

    def test_missing_or_coincident_contact_points_do_not_fabricate_a_cone(self):
        normal=np.asarray([[10.,0.,0.],[-10.,0.,0.]])
        for points in (np.full((2,3),np.nan),np.zeros((2,3))):
            report=friction_contact_diagnostic(normal,np.zeros((2,3)),points,1.2)
            self.assertFalse(report['available'])
            self.assertFalse(report['point_friction_antipodal_possible'])

    def test_invalid_friction_model_is_rejected(self):
        for coefficient in (-1.,0.,float('nan')):
            with self.assertRaises(ValueError):
                friction_contact_diagnostic(np.ones((2,3)),np.zeros((2,3)),np.ones((2,3)),coefficient)

    def test_opposing_pinch(self):
        report=opposing_contact_report(np.tile([[60.,0.,0.],[-60.,0.,0.]],(5,1,1)),
            [[.04,0.,0.],[-.04,0.,0.]])
        self.assertTrue(report['passed'])

    def test_corner_push_is_not_a_pinch(self):
        report=opposing_contact_report(np.tile([[36.,0.,30.],[-28.,0.,35.]],(5,1,1)),
            [[.04,0.,0.],[-.04,0.,0.]])
        self.assertFalse(report['passed'])

    def test_bilateral_target_contact_accepts_both_jaws(self):
        history=np.tile([[20.,0.,0.],[0.,15.,0.]],(5,1,1))
        report=bilateral_target_contact_report(history)
        self.assertTrue(report['passed'])
        self.assertGreaterEqual(report['minimum_force_norm_n'],.1)

    def test_bilateral_target_contact_rejects_one_sided_force(self):
        history=np.tile([[0.,0.,0.],[137.,0.,0.]],(5,1,1))
        report=bilateral_target_contact_report(history)
        self.assertFalse(report['passed'])


if __name__=='__main__':
    unittest.main()
