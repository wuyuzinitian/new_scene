from types import SimpleNamespace
import unittest

from isaaclab_pipeline.curobo_planner import _collision_digest
from isaaclab_pipeline.grasp_collision_proofs import (
    loaded_contact_key,read_loaded_contact_proof,remember_loaded_contact_proof,default_contact_links)


class NamedContactProofTests(unittest.TestCase):
    def test_default_complete_and_batch_scopes_match_physical_jaw_adapter(self):
        import ast
        from pathlib import Path
        names=('graspgen_base','rq_left_inner_finger','rq_right_inner_finger',
            'rq_left_inner_finger_pad','rq_right_inner_finger_pad')
        config=SimpleNamespace(link_name_to_idx_map={name:i for i,name in enumerate((*names,'link1','link2'))})
        self.assertEqual(default_contact_links(config),names)
        tree=ast.parse((Path(__file__).resolve().parents[1]/'isaaclab_pipeline/curobo_planner.py').read_text())
        for method in ('check_attached_transfer','check_attached_transfer_batch'):
            body=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==method)
            imports=[n for n in ast.walk(body) if isinstance(n,ast.ImportFrom)]
            self.assertTrue(any(n.module=='grasp_collision_proofs' and
                any(alias.name=='default_contact_links' for alias in n.names) for n in imports),method)

    def test_suction_model_does_not_gain_jaw_contact_exemptions(self):
        config=SimpleNamespace(link_name_to_idx_map={'ee_suction_link':1,'link1':2})
        self.assertEqual(default_contact_links(config),('ee_suction_link',))

    def planner(self):
        return SimpleNamespace(reuse_loaded_collision_proofs=True,grasp_pad_refiner=None,
            _collision_proof_key=lambda names,q,policy:_collision_digest(dict(names=names,q=q,policy=policy)))

    def test_link_scope_target_and_source_changes_are_cache_misses(self):
        planner=self.planner();q=[[0.]*6,[.1]*6]
        key=loaded_contact_key(planner,['j'],q,'parcel',['pad_left','pad_right'])
        remember_loaded_contact_proof(planner,key,dict(passed=True,initial_contacts=['neighbor']))
        found=read_loaded_contact_proof(planner,key);self.assertTrue(found['loaded_curve_proof_reused'])
        found['initial_contacts'].clear()
        self.assertEqual(read_loaded_contact_proof(planner,key)['initial_contacts'],['neighbor'])
        for target,links,path in [('other',['pad_left','pad_right'],q),
                ('parcel',['pad_left'],q),('parcel',['pad_left','pad_right'],[[.2]*6])]:
            other=loaded_contact_key(planner,['j'],path,target,links)
            self.assertIsNone(read_loaded_contact_proof(planner,other))

    def test_pad_policy_binding_and_unknown_refiner_are_not_silently_reused(self):
        planner=self.planner()
        planner.grasp_pad_refiner=SimpleNamespace(minimum_gap_m=.0005,neighbor_gap_m=.003,
            refine_neighbors=True,target=None,scene_targets=[],hulls={})
        before=loaded_contact_key(planner,[],[],'parcel',['pad'])
        planner.grasp_pad_refiner.minimum_gap_m=.001
        self.assertNotEqual(before,loaded_contact_key(planner,[],[],'parcel',['pad']))
        before=loaded_contact_key(planner,[],[],'parcel',['pad'])
        planner.grasp_pad_refiner.rigid_link_refinement_policy='source_gripper_hull_native_buffer_v1'
        self.assertNotEqual(before,loaded_contact_key(planner,[],[],'parcel',['pad']))
        before=loaded_contact_key(planner,[],[],'parcel',['pad'])
        planner.grasp_pad_refiner.loaded_hand_refinement_policy='source_loaded_hand_hull_native_buffer_v1'
        self.assertNotEqual(before,loaded_contact_key(planner,[],[],'parcel',['pad']))
        planner.grasp_pad_refiner=object()
        self.assertIsNone(loaded_contact_key(planner,[],[],'parcel',['pad']))

    def test_failed_proofs_are_not_cached_and_storage_is_bounded(self):
        planner=self.planner();remember_loaded_contact_proof(planner,'bad',dict(passed=False))
        self.assertIsNone(read_loaded_contact_proof(planner,'bad'))
        for index in range(20):remember_loaded_contact_proof(planner,str(index),dict(passed=True))
        self.assertEqual(len(planner._jaw_loaded_collision_proofs),16)


if __name__=='__main__':unittest.main()
