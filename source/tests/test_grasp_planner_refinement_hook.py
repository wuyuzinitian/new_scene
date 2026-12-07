import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.curobo_planner import Ur10CuroboPlanner


class PlannerRefinementHookContract(unittest.TestCase):
    def recovery_case(self,proof,native_clear=True,policy=True,payload=None):
        from isaaclab_pipeline import grasp_loaded_hull
        module=ModuleType('curobo.types.state')
        module.JointState=SimpleNamespace(from_position=lambda position,**kwargs:SimpleNamespace(position=position))
        config=SimpleNamespace(link_sphere_idx_map=torch.tensor([14]),link_name_to_idx_map={'pad':15})
        checker=SimpleNamespace(_env_obbs_names=[['parcel']],_cube_tensor_list=[
            torch.tensor([[[.2,.2,.2,0.]]]),torch.tensor([[[0.,0.,0.,1.,0.,0.,0.,0.]]]),torch.ones((1,1))])
        planner=SimpleNamespace(joint_names=['joint'],tensor_args=SimpleNamespace(to_device=torch.as_tensor),
            _attached_payload_box=payload,grasp_pad_refiner=SimpleNamespace(loaded_payload_refinement_policy=policy),
            motion_gen=SimpleNamespace(kinematics=SimpleNamespace(kinematics_config=config),world_collision=checker,
                compute_kinematics=lambda state:SimpleNamespace(robot_spheres=torch.tensor(
                    [[[0.,0.,0.,.1]],[[0.,0.,0.,.1]]]))),
            set_obstacle_states=Mock(),check_states=Mock(return_value=[native_clear,native_clear]))
        with patch.dict(sys.modules,{'curobo.types.state':module}),patch.object(
                grasp_loaded_hull,'contact_escape',return_value=proof) as refine:
            report=Ur10CuroboPlanner.check_recovery_curve.__wrapped__(planner,['joint'],[[0.],[.1]],['pad'])
        return report,planner,refine

    def test_recovery_curve_uses_same_positive_source_certificate_as_proposal(self):
        report,planner,refine=self.recovery_case(dict(passed=True,initial_contacts=[]))
        self.assertTrue(report['passed']);self.assertTrue(report['other_obstacles_and_self_checked'])
        self.assertEqual(refine.call_args.kwargs,dict(minimum_exit_clearance_m=0.))
        planner.check_states.assert_called_once_with(['joint'],[[0.],[.1]])
        self.assertEqual(planner.set_obstacle_states.call_count,2)

    def test_recovery_source_certificate_never_bypasses_other_obstacles_or_self(self):
        report,planner,_=self.recovery_case(dict(passed=True,initial_contacts=[]),native_clear=False)
        self.assertFalse(report['passed']);self.assertEqual(report['reason'],'other_obstacle_or_self_collision')
        self.assertEqual(planner.set_obstacle_states.call_count,2)

    def test_recovery_without_positive_source_geometry_stays_rejected(self):
        report,planner,_=self.recovery_case(dict(passed=False,reason='unproved_source_pair'))
        self.assertFalse(report['passed']);planner.check_states.assert_not_called()
        report,planner,refine=self.recovery_case(dict(passed=True,initial_contacts=[]),policy=False)
        self.assertFalse(report['passed']);refine.assert_not_called();planner.check_states.assert_not_called()

    def test_unloaded_recovery_does_not_accept_an_attached_payload(self):
        report,planner,refine=self.recovery_case(dict(passed=True,initial_contacts=[]),payload={'name':'parcel'})
        self.assertFalse(report['passed']);refine.assert_not_called();planner.check_states.assert_not_called()

    def state_planner(self,valid,status):
        return SimpleNamespace(joint_state=Mock(return_value=object()),
            motion_gen=SimpleNamespace(check_start_state=Mock(return_value=(valid,status))),
            grasp_pad_refiner=Mock(),check_states=Mock(return_value=[True]))

    def test_only_world_collision_status_can_use_start_refinement(self):
        planner=self.state_planner(False,'MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION')
        result=Ur10CuroboPlanner.check_state.__wrapped__(planner,['joint'],[0.])
        self.assertEqual(result,(True,None))
        planner.check_states.assert_called_once_with(['joint'],[[0.]])

    def test_joint_or_self_start_rejection_is_never_overridden(self):
        for status in ('MotionGenStatus.INVALID_START_STATE_JOINT_LIMITS',
                'MotionGenStatus.INVALID_START_STATE_SELF_COLLISION'):
            planner=self.state_planner(False,status)
            self.assertEqual(Ur10CuroboPlanner.check_state.__wrapped__(planner,['joint'],[0.]),(False,status))
            planner.check_states.assert_not_called()

    def test_native_valid_start_does_not_run_refinement(self):
        planner=self.state_planner(True,None)
        self.assertEqual(Ur10CuroboPlanner.check_state.__wrapped__(planner,['joint'],[0.]),(True,None))
        planner.check_states.assert_not_called()

    def check_batch(self,native,refined):
        module=ModuleType('curobo.types.state')
        module.JointState=SimpleNamespace(from_position=lambda position,**kwargs:SimpleNamespace(position=position))
        planner=SimpleNamespace(joint_names=['joint'],tensor_args=SimpleNamespace(to_device=torch.as_tensor),
            motion_gen=SimpleNamespace(rollout_fn=SimpleNamespace(rollout_constraint=Mock(
                return_value=SimpleNamespace(feasible=torch.tensor(native)[:,None])))),
            grasp_pad_refiner=Mock(return_value=refined))
        with patch.dict(sys.modules,{'curobo.types.state':module}):
            result=Ur10CuroboPlanner.check_states.__wrapped__(planner,['joint'],np.arange(len(native))[:,None])
        return result,planner

    def test_only_invalid_native_rows_are_sent_to_refinement(self):
        result,planner=self.check_batch([True,False,False],np.array([True,False]))
        self.assertEqual(result,[True,True,False])
        np.testing.assert_array_equal(planner.grasp_pad_refiner.call_args.args[1],[[1.],[2.]])

    def test_all_valid_batch_skips_refinement(self):
        result,planner=self.check_batch([True,True],None)
        self.assertEqual(result,[True,True])
        planner.grasp_pad_refiner.assert_not_called()

    def test_wrong_shape_or_nonboolean_refinement_fails_closed(self):
        for refined in ([1],[True,True],np.array([[True]])):
            with self.assertRaises(ValueError):self.check_batch([False],refined)


class StartGrazeContract(unittest.TestCase):
    """A 0.2 mm elbow graze on the wall plate must not freeze every escape."""
    names=['robot_platform','parcel_00','parcel_05']
    sizes=np.array([[1.,1.,1.,0.]]*3)
    poses=np.array([[0.,0.,0.,1.,0.,0.,0.,0.],[-5.,0.,0.,1.,0.,0.,0.,0.],[5.,0.,0.,1.,0.,0.,0.,0.]])

    def spheres(self,*x):
        return np.array([[[value,0.,0.,.01]] for value in x])

    def test_only_enabled_fixture_grazes_within_tolerance(self):
        from isaaclab_pipeline.curobo_planner import sub_tolerance_start_grazes
        graze=self.spheres(.5+.01-.0002)
        self.assertEqual(sub_tolerance_start_grazes(graze,self.names,self.sizes,self.poses,
            np.ones(3),{'parcel_05'},.0005),{'robot_platform':0})
        for spheres,enabled in ((self.spheres(.5+.01-.002),np.ones(3)),(graze,np.array([0,1,1]))):
            self.assertEqual(sub_tolerance_start_grazes(spheres,self.names,self.sizes,self.poses,
                enabled,set(),.0005),{})
        parcel=self.spheres(-4.5+.01-.0002)
        self.assertEqual(sub_tolerance_start_grazes(parcel,self.names,self.sizes,self.poses,
            np.ones(3),set(),.0005),{})

    def test_graze_must_shrink_and_clear(self):
        from isaaclab_pipeline.curobo_planner import separating_grazes
        start=.5+.01-.0002
        clear=separating_grazes(self.spheres(start,start+.0001,start+.001),{'robot_platform':0},self.sizes,self.poses)
        self.assertEqual(clear,dict(sub_tolerance_start_grazes=['robot_platform']))
        deeper=separating_grazes(self.spheres(start,start-.0001,start+.002),{'robot_platform':0},self.sizes,self.poses)
        self.assertEqual(deeper['reason'],'start_graze_penetration_increased');self.assertFalse(deeper['passed'])
        stuck=separating_grazes(self.spheres(start,start+.0001),{'robot_platform':0},self.sizes,self.poses)
        self.assertEqual(stuck['reason'],'start_graze_not_cleared')


if __name__=='__main__':unittest.main()
