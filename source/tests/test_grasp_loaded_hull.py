from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_loaded_hull import payload_binding,certified_pairs,certified_hand_pairs,contact_escape
from isaaclab_pipeline.grasp_asset import DRIVE_JOINT
from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe


def cube(half=.1):
    return np.asarray([[x,y,z] for x in (-half,half) for y in (-half,half) for z in (-half,half)])


def fixture(payload_center=(0.,0.,0.),neighbor_center=(.5,0.,0.)):
    centers=[np.asarray(payload_center),np.asarray(neighbor_center)]
    sizes=np.asarray([[2.,2.,2.,0.],[2.,2.,2.,0.]])
    inverses=np.asarray([np.r_[-center,1.,0.,0.,0.,0.] for center in centers])
    checker=SimpleNamespace(_env_obbs_names=[['parcel_00','parcel_01']],
        _cube_tensor_list=[torch.tensor(sizes[None]),torch.tensor(inverses[None]),torch.ones((1,2))])
    local=np.eye(4);local[:3,3]=centers[0]
    config=SimpleNamespace(link_name_to_idx_map=dict(graspgen_base=0))
    planner=SimpleNamespace(_attached_payload_box=dict(name='parcel_00',dimensions=sizes[0,:3],local_pose=local),
        motion_gen=SimpleNamespace(world_collision=checker,kinematics=SimpleNamespace(kinematics_config=config)))
    targets=[dict(name=f'parcel_{i:02d}',index=i,rotation=np.eye(3),center=center,
        native_dimensions=sizes[i],native_inverse=inverses[i]) for i,center in enumerate(centers)]
    root=ET.fromstring('<robot><link name="base"/><link name="graspgen_base"/>'
        '<joint name="q" type="revolute"><parent link="base"/><child link="graspgen_base"/>'
        '<axis xyz="0 0 1"/></joint></robot>')
    refiner=SimpleNamespace(planner=planner,scene_targets=targets,target=targets[0],root=root,
        hulls={0:ConvexSeparationProbe(cube()),1:ConvexSeparationProbe(cube())},neighbor_gap_m=.003)
    obstacle=dict(name='parcel_01',dimensions=sizes[1],inverse_pose=inverses[1])
    return refiner,obstacle


class LoadedHullCertificates(unittest.TestCase):
    def test_zero_gap_accepts_separation_and_touch_but_rejects_penetration(self):
        for center,passed in ((.250002,True),(.25,True),(.249998,False)):
            refiner,obstacle=fixture(neighbor_center=(center,0.,0.))
            refiner.hulls={i:ConvexSeparationProbe(cube(.125)) for i in (0,1)}
            self.assertEqual(bool(certified_pairs(refiner,['q'],[[0.]],[obstacle],0.)),passed)

    def test_batch_does_not_run_expensive_convex_queries_after_first_failed_sample(self):
        refiner,obstacle=fixture(neighbor_center=(.15,0.,0.))
        hull=refiner.hulls[1]
        hull.sufficient_convex_gap=Mock(wraps=hull.sufficient_convex_gap)
        self.assertEqual(certified_pairs(refiner,['q'],np.linspace(0.,1.,133)[:,None],[obstacle],.005),{})
        self.assertEqual(hull.sufficient_convex_gap.call_count,1)

    def test_batch_certificates_match_scalar_for_meshes_fixtures_and_late_collision(self):
        rows=np.linspace(0.,np.pi/2,133)[:,None]
        for neighbor in [(1.,0.,0.),(0.,.5,0.)]:
            for static in [False,True]:
                results=[]
                for mode in ['0','1']:
                    refiner,obstacle=fixture(payload_center=(.5,0.,0.),neighbor_center=neighbor)
                    if static:
                        obstacle=dict(name='fixture',dimensions=np.array([.2,.2,.2,0.]),
                            inverse_pose=np.r_[-np.asarray(neighbor),1.,0.,0.,0.,0.])
                    with patch.dict('os.environ',{'GRASP_BATCH_LOADED_HULLS':mode}):
                        results.append(certified_pairs(refiner,['q'],rows,[obstacle],.005))
                self.assertEqual(results[0].keys(),results[1].keys())
                for name in results[0]:
                    self.assertAlmostEqual(results[0][name]['minimum_certified_gap_m'],
                        results[1][name]['minimum_certified_gap_m'],places=14)

    def test_false_proxy_overlap_has_positive_source_certificate(self):
        refiner,obstacle=fixture()
        result=certified_pairs(refiner,['q'],[[0.],[0.]],[obstacle],.005)
        self.assertIn('parcel_01',result)
        self.assertGreater(result['parcel_01']['minimum_certified_gap_m'],.29)

    def test_actual_overlap_never_receives_a_certificate(self):
        refiner,obstacle=fixture(neighbor_center=(.15,0.,0.))
        self.assertEqual(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005),{})

    def test_every_path_sample_must_be_clear(self):
        refiner,obstacle=fixture(payload_center=(.5,0.,0.),neighbor_center=(0.,.5,0.))
        self.assertTrue(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005))
        self.assertEqual(certified_pairs(refiner,['q'],[[0.],[np.pi/2]],[obstacle],.005),{})

    def test_changed_native_shape_is_not_refined(self):
        refiner,obstacle=fixture()
        obstacle=dict(obstacle,dimensions=np.asarray([3.,2.,2.,0.]))
        self.assertEqual(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005),{})
        refiner.planner._attached_payload_box['dimensions']=np.asarray([1.,2.,2.])
        self.assertIsNone(payload_binding(refiner))

    def test_incomplete_payload_has_no_geometric_authority(self):
        refiner,_=fixture()
        refiner.planner._attached_payload_box={}
        self.assertIsNone(payload_binding(refiner))

    def test_offset_native_proxy_does_not_move_the_physical_source_hull(self):
        refiner,obstacle=fixture()
        refiner.scene_targets[0]['native_inverse'][0]=-.25
        refiner.planner.motion_gen.world_collision._cube_tensor_list[1][0,0,0]=-.25
        refiner.planner._attached_payload_box['local_pose'][0,3]=.25
        np.testing.assert_allclose(payload_binding(refiner)['local'],np.eye(4),atol=1e-12)
        self.assertIn('parcel_01',certified_pairs(refiner,['q'],[[0.]],[obstacle],.005))

    def test_unknown_parcel_source_is_not_replaced_by_its_obb(self):
        refiner,obstacle=fixture()
        obstacle=dict(obstacle,name='parcel_unknown')
        self.assertEqual(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005),{})

    def test_positive_proof_only_removes_payload_pair_not_an_arm_contact(self):
        refiner,obstacle=fixture()
        spheres=np.asarray([[[0.,0.,0.,1.],[0.,0.,4.,.1]]]*2)
        report=contact_escape(refiner,['q'],[[0.],[0.]],spheres,[0,1],[obstacle],{0})
        self.assertTrue(report['passed'])
        spheres[:,1,:3]=[.5,0.,0.]
        report=contact_escape(refiner,['q'],[[0.],[0.]],spheres,[0,1],[obstacle],{0})
        self.assertFalse(report['passed'])
        self.assertEqual(report['link_index'],1)

    def test_real_fixture_contact_remains_rejected(self):
        refiner,obstacle=fixture()
        obstacle=dict(obstacle,name='fixture',dimensions=np.asarray([.3,.3,.3,0.]),
            inverse_pose=np.asarray([0.,0.,0.,1.,0.,0.,0.]))
        self.assertEqual(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005),{})

    def test_padded_native_fixture_pose_uses_only_the_quaternion(self):
        refiner,obstacle=fixture()
        obstacle=dict(obstacle,name='fixture',dimensions=np.asarray([.1,.1,.1,0.]),
            inverse_pose=np.asarray([-1.,0.,0.,1.,0.,0.,0.,0.]))
        self.assertIn('fixture',certified_pairs(refiner,['q'],[[0.]],[obstacle],.005))

    def test_exact_gap_cache_reuses_only_unchanged_source_pose_and_margin(self):
        refiner,obstacle=fixture()
        hull=refiner.hulls[1]
        hull.sufficient_convex_gap=Mock(wraps=hull.sufficient_convex_gap)
        certified_pairs(refiner,['q'],[[0.],[0.]],[obstacle],.005)
        certified_pairs(refiner,['q'],[[0.]],[obstacle],.005)
        self.assertEqual(hull.sufficient_convex_gap.call_count,1)
        certified_pairs(refiner,['q'],[[.1]],[obstacle],.005)
        certified_pairs(refiner,['q'],[[0.]],[obstacle],.006)
        self.assertEqual(hull.sufficient_convex_gap.call_count,3)
        refiner.scene_targets[1]['center']=np.asarray([.45,0.,0.])
        certified_pairs(refiner,['q'],[[0.]],[obstacle],.005)
        self.assertEqual(hull.sufficient_convex_gap.call_count,4)

    def test_cached_clearance_is_invalidated_by_new_source_hull(self):
        refiner,obstacle=fixture()
        self.assertTrue(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005))
        refiner.hulls[1]=ConvexSeparationProbe(cube(.45))
        self.assertEqual(certified_pairs(refiner,['q'],[[0.]],[obstacle],.005),{})


class LoadedHandCertificates(unittest.TestCase):
    def test_relaxed_profile_accepts_submillimeter_positive_source_gap(self):
        from isaaclab_pipeline.grasp_clearance_profile import clearance_profile
        refiner,obstacle,spheres=self.case()
        refiner.clearance_profile=clearance_profile('simulation-relaxed');refiner.neighbor_gap_m=.0001
        refiner.opening_link_separation.return_value=dict(passed=True,samples=[dict(separating_gap_m=.000909)])
        report=contact_escape(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle],{0,1})
        self.assertTrue(report['passed'])
        proof=report['hand_hull_certificates']['parcel_01'][1]
        self.assertEqual(proof['required_gap_m'],.0001)
        self.assertEqual(proof['required_endpoint_exit_gap_m'],.0005)

    def test_relaxed_profile_still_rejects_real_source_collision(self):
        from isaaclab_pipeline.grasp_clearance_profile import clearance_profile
        refiner,obstacle,spheres=self.case()
        refiner.clearance_profile=clearance_profile('simulation-relaxed');refiner.neighbor_gap_m=.0001
        refiner.opening_link_separation.return_value=dict(passed=False,samples=[dict(separating_gap_m=-.001)])
        self.assertFalse(contact_escape(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle],{0})['passed'])

    def case(self):
        refiner,obstacle=fixture()
        config=refiner.planner.motion_gen.kinematics.kinematics_config
        config.link_name_to_idx_map.update(rq_left_outer_finger=1,link2=2)
        config.lock_jointstate=SimpleNamespace(joint_names=[DRIVE_JOINT],position=torch.zeros((1,1)))
        refiner.refine_neighbors=True;refiner.pad_boxes=[]
        refiner.opening_link_separation=Mock(return_value=dict(passed=True,samples=[dict(separating_gap_m=.012)]))
        spheres=np.asarray([[[0.,0.,0.,1.],[.5,0.,0.,.02],[0.,0.,4.,.01]]]*2)
        return refiner,obstacle,spheres

    def test_false_rigid_overlap_is_replaced_by_every_sample_source_proof(self):
        refiner,obstacle,spheres=self.case()
        report=contact_escape(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle],{0})
        self.assertTrue(report['passed'])
        self.assertIn(1,report['hand_hull_certificates']['parcel_01'])
        self.assertEqual(refiner.opening_link_separation.call_count,2)
        self.assertEqual(report['hand_hull_certificates']['parcel_01'][1]['required_gap_m'],.003)

    def test_true_hand_collision_or_missing_proof_stays_rejected(self):
        for proof in (None,dict(passed=False),dict(passed=True,samples=[dict(separating_gap_m=.002)])):
            with self.subTest(proof=proof):
                refiner,obstacle,spheres=self.case();refiner.opening_link_separation.return_value=proof
                self.assertFalse(contact_escape(refiner,['q'],[[0.],[0.]],spheres,[0,1,2],[obstacle],{0})['passed'])

    def test_one_later_collision_cannot_borrow_a_clear_start_certificate(self):
        refiner,obstacle,spheres=self.case()
        refiner.opening_link_separation.side_effect=[dict(passed=True,samples=[dict(separating_gap_m=.012)]),dict(passed=False)]
        self.assertEqual(certified_hand_pairs(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle]),{})

    def test_named_contact_link_keeps_the_original_five_mm_exit_requirement(self):
        refiner,obstacle,spheres=self.case()
        refiner.opening_link_separation.return_value=dict(passed=True,samples=[dict(separating_gap_m=.004)])
        report=contact_escape(refiner,['q'],[[0.],[0.]],spheres,[0,1,2],[obstacle],{0,1})
        self.assertFalse(report['passed'])

    def test_five_mm_exit_applies_only_to_endpoint_not_all_intermediate_states(self):
        refiner,obstacle,spheres=self.case()
        refiner.opening_link_separation.side_effect=[
            dict(passed=True,samples=[dict(separating_gap_m=.004)]),
            dict(passed=True,samples=[dict(separating_gap_m=.008)])]
        report=contact_escape(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle],{0,1})
        self.assertTrue(report['passed'])
        calls=refiner.opening_link_separation.call_args_list
        self.assertEqual(calls[0].kwargs['minimum_gap_m'],.003)
        self.assertEqual(calls[1].kwargs['minimum_gap_m'],.005)
        certificate=report['hand_hull_certificates']['parcel_01'][1]
        self.assertEqual(certificate['required_gap_m'],.003)
        self.assertEqual(certificate['required_endpoint_exit_gap_m'],.005)

    def test_native_clear_states_do_not_repeat_exact_geometry_queries(self):
        refiner,obstacle,spheres=self.case();spheres[1,1,:3]=[0.,0.,4.]
        report=certified_hand_pairs(refiner,['q'],[[0.],[.1]],spheres,[0,1,2],[obstacle])
        self.assertEqual(refiner.opening_link_separation.call_count,1)
        self.assertEqual(report['parcel_01'][1]['native_clear_samples'],1)

    def test_arm_contact_is_never_a_hand_exemption(self):
        refiner,obstacle,spheres=self.case();spheres[:,2,:3]=[.5,0.,0.]
        report=contact_escape(refiner,['q'],[[0.],[0.]],spheres,[0,1,2],[obstacle],{0})
        self.assertFalse(report['passed']);self.assertEqual(report['link_index'],2)

    def test_stale_obstacle_binding_and_unknown_fixture_fail_closed(self):
        for field,value in (('dimensions',np.ones(4)*3),('name','fixture')):
            with self.subTest(field=field):
                refiner,obstacle,spheres=self.case();obstacle=dict(obstacle,**{field:value})
                self.assertEqual(certified_hand_pairs(refiner,['q'],[[0.],[0.]],spheres,[0,1,2],[obstacle]),{})
                refiner.opening_link_separation.assert_not_called()
