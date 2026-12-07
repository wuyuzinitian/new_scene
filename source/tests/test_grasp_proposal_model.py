import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_asset import PAD_LINKS
from isaaclab_pipeline.grasp_source_planning import JawCollisionAdapter


class ExactJawProposalContract(unittest.TestCase):
    def fixture(self,*,exact_passed=True,proxies=True,native_error=None):
        names=tuple(f'j{i}' for i in range(6))
        values={name:torch.tensor([[0.,0.,0.,.01]]) for name in PAD_LINKS}
        originals={name:value.clone() for name,value in values.items()}
        def disable(name):values[name][:,3]=-100.
        def restore(name,value):values[name]=value.clone()
        config=SimpleNamespace(get_link_spheres=Mock(side_effect=lambda name:values[name]),
            disable_link_spheres=Mock(side_effect=disable),update_link_spheres=Mock(side_effect=restore))
        def assert_restored():
            for name in PAD_LINKS:self.assertTrue(torch.equal(values[name],originals[name]))
        def native(*args,**kwargs):
            for name in PAD_LINKS:
                self.assertEqual(bool((values[name][:,3]<0).all()),proxies)
            if native_error is not None:raise native_error
            return PlannedTrajectory(True,'native',names,
                positions=np.stack((np.zeros(6),np.full(6,.1))),selected_goal=np.full(6,.1))
        def proof(*args,**kwargs):
            assert_restored()
            return dict(passed=exact_passed,other_obstacles_and_self_checked=True)
        raw=SimpleNamespace(_attached_payload_box=None,grasp_pad_refiner=object(),
            exact_jaw_native_proposals=True,
            _motion_gen_lock=threading.RLock(),motion_gen=SimpleNamespace(
                kinematics=SimpleNamespace(kinematics_config=config)),
            solve_continuous_goal=Mock(return_value=(None,torch.full((1,6),.1),[dict(branch='source')])),
            plan_joint_positions=Mock(side_effect=native),
            check_source_joint_limits=Mock(return_value=dict(passed=True)),
            check_execution_curve=Mock(side_effect=proof),set_obstacle_states=Mock())
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=()),'parcel')
        object.__setattr__(adapter,'_exact_clear_proxy_obstacles',Mock(
            return_value=[('parcel',True)] if proxies else []))
        return adapter,raw,config,names,assert_restored

    def test_native_proposal_keeps_all_obstacles_and_restores_pads_before_full_proof(self):
        adapter,raw,config,names,restored=self.fixture()
        plan=adapter.plan_pose_continuous(names,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.])
        self.assertTrue(plan.success);restored()
        raw.set_obstacle_states.assert_not_called()
        self.assertEqual(raw.plan_joint_positions.call_args.kwargs,
            dict(max_attempts=5,timeout=10.,enable_graph=False))
        self.assertEqual(plan.ik_candidates,[dict(branch='source')])
        report=adapter.proposal_reports[-1]
        self.assertTrue(report['passed']);self.assertTrue(report['all_world_obstacles_kept'])
        self.assertEqual(report['execution_exclusions'],[])
        self.assertTrue(report['pads_restored_before_check'])

    def test_native_success_is_rejected_if_complete_restored_world_proof_fails(self):
        adapter,raw,config,names,restored=self.fixture(exact_passed=False)
        plan=adapter.plan_pose_continuous(names,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.])
        self.assertFalse(plan.success);restored()
        self.assertEqual(plan.status,'EXACT_JAW_WORLD_REJECTED_NATIVE_PROPOSAL')
        raw.check_execution_curve.assert_called_once()

    def test_native_exception_cannot_leave_the_tool_geometry_modified(self):
        adapter,raw,config,names,restored=self.fixture(native_error=RuntimeError('native failed'))
        with self.assertRaisesRegex(RuntimeError,'native failed'):
            adapter.plan_pose_continuous(names,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.])
        restored();raw.set_obstacle_states.assert_not_called()
        raw.check_execution_curve.assert_not_called()

    def test_no_proxy_disagreement_does_not_mask_any_pad_geometry(self):
        adapter,raw,config,names,restored=self.fixture(proxies=False)
        self.assertTrue(adapter.plan_pose_continuous(names,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.]).success)
        config.disable_link_spheres.assert_not_called();restored()

    def test_loaded_planning_never_uses_unloaded_proposal_geometry_adapter(self):
        adapter,raw,config,names,restored=self.fixture()
        raw._attached_payload_box={}
        raw.plan_pose_continuous=Mock(return_value='original_loaded_planning')
        self.assertEqual(adapter.plan_pose_continuous(names,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.]),
            'original_loaded_planning')
        config.disable_link_spheres.assert_not_called();raw.solve_continuous_goal.assert_not_called()

    def test_a_real_endpoint_collision_cannot_be_classified_as_a_false_proxy(self):
        raw=SimpleNamespace(grasp_pad_refiner=SimpleNamespace(refine_neighbors=False,
            target=dict(name='parcel')),check_states=Mock(return_value=[False,False]))
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=()),'parcel')
        self.assertEqual(adapter._exact_clear_proxy_obstacles(['j'],np.zeros((2,1))),[])


if __name__=='__main__':unittest.main()
