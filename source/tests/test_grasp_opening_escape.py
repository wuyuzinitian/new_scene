import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
import torch

from isaaclab_pipeline.grasp_kinematics import check_finger_opening_escape


class OpeningEscapeContract(unittest.TestCase):
    def setup_planner(self,entering=False,checker_error=False,forbidden=False,native_clear=True):
        hand=SimpleNamespace(angle=.5)
        hand.set_angle=lambda angle:setattr(hand,'angle',angle)
        enabled=torch.tensor([[True]])
        checker=SimpleNamespace(_env_obbs_names=[['parcel']],_cube_tensor_list=[
            torch.tensor([[[.1,.1,.1]]],dtype=torch.float64),
            torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64),enabled])
        def spheres():
            x=.06+(-1 if entering else 1)*(.5-hand.angle)
            return torch.tensor([[[x,0.,0.,.02]]],dtype=torch.float64)
        config=SimpleNamespace(link_sphere_idx_map=torch.tensor([1]),
            link_name_to_idx_map=dict(pad=2 if forbidden else 1))
        kinematics=SimpleNamespace(kinematics_config=config,
            get_state=lambda state:SimpleNamespace(get_link_spheres=spheres))
        def check(*args):
            if checker_error:
                raise RuntimeError('native checker failed')
            self.assertFalse(bool(enabled[0,0]))
            return [native_clear]
        def flags(updates):
            for name,value in updates:
                self.assertEqual(name,'parcel');enabled[0,0]=value
        planner=SimpleNamespace(_motion_gen_lock=threading.RLock(),joint_names=['joint'],
            tensor_args=SimpleNamespace(to_device=lambda value:torch.as_tensor(value)),
            motion_gen=SimpleNamespace(world_collision=checker,kinematics=kinematics),
            set_obstacle_states=flags,check_states=check)
        return planner,hand,enabled

    def test_separating_contact_checks_native_self_and_restores_all_state(self):
        planner,hand,enabled=self.setup_planner()
        result=check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])
        self.assertTrue(result['passed'])
        self.assertTrue(result['other_obstacles_and_self_checked'])
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_opening_that_enters_target_is_rejected(self):
        planner,hand,enabled=self.setup_planner(entering=True)
        result=check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])
        self.assertFalse(result['passed'])
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_initial_nonfinger_contact_is_not_allowed(self):
        planner,hand,enabled=self.setup_planner(forbidden=True)
        self.assertFalse(check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])['passed'])
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_only_positive_noncontact_mesh_certificate_can_replace_broad_phase_overlap(self):
        for passed,native_clear in ((True,True),(False,True),(True,False)):
            with self.subTest(passed=passed,native_clear=native_clear):
                planner,hand,enabled=self.setup_planner(forbidden=True,native_clear=native_clear)
                prove=Mock(return_value=dict(passed=passed,obstacle='parcel',link='rq_knuckle',
                    minimum_gap_m=.003,samples=[dict(separating_gap_m=.014)]))
                planner.grasp_pad_refiner=SimpleNamespace(opening_link_separation=prove)
                result=check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])
                self.assertEqual(result['passed'],passed and native_clear)
                prove.assert_called_once()
                self.assertEqual(prove.call_args.args[-1],1)
                self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_real_distal_contact_entry_cannot_be_replaced_with_noncontact_certificate(self):
        planner,hand,enabled=self.setup_planner(entering=True)
        prove=Mock(side_effect=AssertionError('A distal contact must satisfy unchanged exit proof'))
        planner.grasp_pad_refiner=SimpleNamespace(opening_link_separation=prove)
        self.assertFalse(check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])['passed'])
        prove.assert_not_called()
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_native_self_collision_rejects_opening(self):
        planner,hand,enabled=self.setup_planner(native_clear=False)
        result=check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['reason'],'opening_other_obstacle_or_self_collision')
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_exception_restores_enabled_obstacle_and_hand(self):
        planner,hand,enabled=self.setup_planner(checker_error=True)
        with self.assertRaisesRegex(RuntimeError,'native checker failed'):
            check_finger_opening_escape(planner,hand,['joint'],[0.],.5,.4,['pad'])
        self.assertTrue(bool(enabled[0,0]));self.assertEqual(hand.angle,.5)

    def test_small_measured_open_limit_reentry_still_checks_collision(self):
        planner,hand,enabled=self.setup_planner();hand.angle=-.002
        planner.check_states=lambda *args:[True]
        result=check_finger_opening_escape(planner,hand,['joint'],[0.],-.002,0.,['pad'])
        self.assertTrue(result['passed']);self.assertTrue(result['measured_open_limit_reentry'])
        self.assertEqual(hand.angle,-.002);self.assertTrue(bool(enabled[0,0]))

    def test_open_limit_reentry_cannot_enter_an_obstacle(self):
        planner,hand,enabled=self.setup_planner();hand.angle=-.002
        planner.motion_gen.kinematics.get_state=lambda _:SimpleNamespace(get_link_spheres=lambda:
            torch.tensor([[[.075-15*(hand.angle+.002),0.,0.,.02]]],dtype=torch.float64))
        result=check_finger_opening_escape(planner,hand,['joint'],[0.],-.002,0.,['pad'])
        self.assertFalse(result['passed']);self.assertEqual(hand.angle,-.002)
        self.assertTrue(bool(enabled[0,0]))

    def test_invalid_interval_fails_closed_without_using_planner(self):
        for start,end in ((.1,.2),(.8,.5),(-.03,0.),(.1,float('nan'))):
            result=check_finger_opening_escape(None,None,['joint'],[0.],start,end,['pad'])
            self.assertFalse(result['passed'])
            self.assertEqual(result['reason'],'invalid_physical_opening_interval')


if __name__=='__main__':
    unittest.main()
