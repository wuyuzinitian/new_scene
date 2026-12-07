import json
import copy
from pathlib import Path
import tempfile
import unittest
from isaaclab_pipeline.validate_grasp_run import validate_run,cone_preload_evidence_errors,landing_contact_evidence_errors


class AcceptanceContract(unittest.TestCase):
    def test_aperture_audit_uses_recorded_limit_and_legacy_120_default(self):
        with tempfile.TemporaryDirectory() as out:
            path=Path(out);cycle=path/'cycle_000';cycle.mkdir()
            (path/'run_summary.json').write_text(json.dumps(dict(picks=[dict(
                cycle=0,status='released_on_conveyor',target='parcel_00')])))
            (cycle/'closure.json').write_text(json.dumps(dict(actual_net_aperture_m=.126)))
            for limit,exceeded in ((None,True),(.120,True),(.128,False),(.14,True)):
                smoke={} if limit is None else dict(max_grasp_width_m=limit)
                (path/'scene_smoke.json').write_text(json.dumps(smoke))
                errors=validate_run(path)['errors']
                with self.subTest(limit=limit):
                    self.assertEqual(any('aperture limit exceeded' in error for error in errors),exceeded)
                    self.assertEqual('Invalid recorded aperture limit' in errors,limit==.14)

    def test_belt_delivery_requires_actual_support_not_geometry_flags(self):
        record=dict(landing_contact_source='physx_parcel_to_main_belt_contact',landing_sim_s=.106,
            landing_support_samples_time_xyz=[[.102,0.,0.,2.],[.104,0.,0.,2.],[.106,0.,0.,2.]])
        self.assertEqual(landing_contact_evidence_errors(record),[])
        for kind in ('source','force','time','missing','nonfinite'):
            bad=copy.deepcopy(record)
            if kind=='source':bad['landing_contact_source']='geometry_only'
            elif kind=='force':bad['landing_support_samples_time_xyz'][0][3]=0.
            elif kind=='time':bad['landing_sim_s']=.2
            elif kind=='missing':del bad['landing_support_samples_time_xyz']
            else:bad['landing_support_samples_time_xyz'][1][3]=float('nan')
            with self.subTest(kind=kind):
                self.assertTrue(landing_contact_evidence_errors(bad))

    def cone_fixture(self):
        force=[[10.,10.,0.],[-10.,10.,0.]]
        samples=[dict(time_s=t,requested_force_n=125.,forces_w=force,
            friction_forces_world_n=[[0.,0.,0.],[0.,0.,0.]],
            contact_positions_world_m=[[.04,0.,0.],[-.04,0.,0.]]) for t in (.30,.31,.32)]
        closure=dict(preload_contact=dict(passed=True,friction_geometry=dict(coefficient_assumption=1.05)),
            target_only_force_history_w=[force]*3)
        control=dict(accepted=True,contact_policy='friction-cone',hold_force_n=125.,trace=samples)
        materials=[dict(prim=side,static_friction=1.2,dynamic_friction=1.05) for side in ('left','right')]
        return closure,control,materials

    def test_raw_cone_preload_evidence_not_task_success(self):
        self.assertEqual(cone_preload_evidence_errors(*self.cone_fixture()),[])

    def test_separated_material_audit_requires_pair_combine_evidence(self):
        closure,control,materials=self.cone_fixture()
        parcel=dict(static_friction=.35,dynamic_friction=.30,friction_combine_mode='max')
        for row in materials:row['friction_combine_mode']='max'
        self.assertEqual(cone_preload_evidence_errors(closure,control,materials,parcel),[])
        materials[0]['friction_combine_mode']='average'
        self.assertTrue(cone_preload_evidence_errors(closure,control,materials,parcel))
        del parcel['dynamic_friction']
        self.assertTrue(cone_preload_evidence_errors(closure,control,materials,parcel))

    def test_static_only_friction_and_missing_dynamic_material_are_rejected(self):
        closure,control,materials=self.cone_fixture()
        closure['preload_contact']['friction_geometry']['coefficient_assumption']=1.2
        self.assertTrue(cone_preload_evidence_errors(closure,control,materials))
        closure['preload_contact']['friction_geometry']['coefficient_assumption']=1.05
        del materials[0]['dynamic_friction']
        self.assertTrue(cone_preload_evidence_errors(closure,control,materials))

    def test_mixed_metal_and_rubber_preload_audit_rejects_rubber_only_bound(self):
        closure,control,pads=self.cone_fixture()
        plain=dict(static_friction=.6,dynamic_friction=.45,friction_combine_mode='max')
        for row in pads:row['friction_combine_mode']='max'
        parcel=dict(plain,material_model='separated-pad',bindings=[plain],
            metal_bindings=[dict(plain,prim=side) for side in ('metal_left','metal_right')])
        self.assertTrue(cone_preload_evidence_errors(closure,control,pads,parcel))

    def test_forged_preload_flag_cannot_replace_raw_geometry(self):
        closure,control,materials=self.cone_fixture()
        control['trace'][-1]['contact_positions_world_m']=[[0.,0.,0.],[0.,0.,0.]]
        self.assertTrue(cone_preload_evidence_errors(closure,control,materials))

    def test_incomplete_or_unbounded_cone_evidence_rejected(self):
        original=self.cone_fixture()
        for kind in ('missing','mu','force','timing','history','policy','material'):
            closure,control,materials=copy.deepcopy(original)
            if kind=='missing':
                del control['trace'][-1]['friction_forces_world_n']
            elif kind=='mu':
                closure['preload_contact']['friction_geometry']['coefficient_assumption']=2.
            elif kind=='force':
                control['trace'][-1]['requested_force_n']=30.
            elif kind=='timing':
                control['trace'][-1]['time_s']=.5
            elif kind=='history':
                closure['target_only_force_history_w'][-1][0][0]=0.
            elif kind=='policy':
                control['contact_policy']='unknown'
            else:
                materials[0]['static_friction']=float('nan')
            with self.subTest(kind=kind):
                self.assertTrue(cone_preload_evidence_errors(closure,control,materials))

    def test_two_picks_do_not_certify_eight(self):
        with tempfile.TemporaryDirectory() as out:
            path=Path(out)
            (path/'run_summary.json').write_text(json.dumps(dict(task_closed_loop=True,
                requested_picks=2,scene_parcel_count=8,picks=[])))
            (path/'scene_smoke.json').write_text('{}')
            result=validate_run(path)
            self.assertFalse(result['passed'])
            self.assertIn('Requested/scene counts do not match audit scope',result['errors'])


if __name__=='__main__':
    unittest.main()
