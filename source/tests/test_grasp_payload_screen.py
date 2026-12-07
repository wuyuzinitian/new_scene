from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import torch

from isaaclab_pipeline.grasp_payload_screen import predicted_payload_self_clearance


class PayloadScreenTests(unittest.TestCase):
    def inputs(self,value=0.):
        cost=SimpleNamespace(enabled=True,forward=Mock(return_value=torch.tensor([[value]])))
        planner=SimpleNamespace(_motion_gen_lock=RLock(),attach_object=Mock(return_value=True),
            detach_object=Mock(),enable_obstacle=Mock(),joint_state=Mock(return_value=SimpleNamespace(position=None)),
            motion_gen=SimpleNamespace(rollout_fn=SimpleNamespace(robot_self_collision_constraint=cost),
                kinematics=SimpleNamespace(get_state=Mock(return_value=SimpleNamespace(
                    get_link_spheres=lambda:torch.zeros(1,945,4))))))
        return planner,SimpleNamespace(set_angle=Mock()),cost

    def test_self_collision_rejected_and_all_mutations_restored(self):
        for value in (0.,1.):
            planner,hand,cost=self.inputs(value)
            result=predicted_payload_self_clearance(planner,hand,[],[],dict(name='parcel'),.4,.1)
            self.assertEqual(result['passed'],value==0.)
            self.assertTrue(result['world_and_full_path_checks_still_required'])
            planner.detach_object.assert_called_once()
            planner.enable_obstacle.assert_called_once_with('parcel',True)
            self.assertEqual([call.args[0] for call in hand.set_angle.call_args_list],[.4,.1])

    def test_failed_attach_disabled_cost_and_errors_restore_state(self):
        for case in ('attach','disabled','kernel','nan'):
            planner,hand,cost=self.inputs()
            if case=='attach':
                planner.attach_object.return_value=False
                self.assertFalse(predicted_payload_self_clearance(
                    planner,hand,[],[],dict(name='parcel'),.4,.1)['passed'])
            else:
                if case=='disabled':cost.enabled=False
                if case=='kernel':cost.forward.side_effect=RuntimeError('kernel')
                if case=='nan':cost.forward.return_value=torch.tensor([[float('nan')]])
                with self.assertRaises(RuntimeError):
                    predicted_payload_self_clearance(planner,hand,[],[],dict(name='parcel'),.4,.1)
            planner.detach_object.assert_called_once()
            self.assertEqual(hand.set_angle.call_args.args,(.1,))
