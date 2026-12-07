from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from scripts.ablate_grasp_collision_filter import collision_ablation,summarize_endpoints


class PrivateCollisionAblation(unittest.TestCase):
    def cost(self):
        class Cost:
            def __init__(self):self._cost_enabled=True;self.weight=torch.tensor([2.])
            @property
            def enabled(self):return self._cost_enabled
            def disable_cost(self):self._cost_enabled=False;self.weight.zero_()
        return Cost()

    def test_constraints_and_obstacles_restore_even_when_query_fails(self):
        own,world=self.cost(),self.cost()
        planner=SimpleNamespace(motion_gen=SimpleNamespace(rollout_fn=SimpleNamespace(
            robot_self_collision_constraint=own,primitive_collision_constraint=world),
            world_collision=SimpleNamespace(_env_obbs_names=[['target','fixture']],
                _cube_tensor_list=[None,None,torch.tensor([[1,0]])])),set_obstacle_states=Mock())
        with self.assertRaisesRegex(RuntimeError,'stop'):
            with collision_ablation(planner,'target','joint_limits_only'):
                self.assertFalse(own.enabled);self.assertFalse(world.enabled)
                raise RuntimeError('stop')
        self.assertTrue(own.enabled);self.assertTrue(world.enabled)
        self.assertEqual((own.weight.item(),world.weight.item()),(2.,2.))
        planner.set_obstacle_states.assert_called_once_with([('target',True),('fixture',False)])

    def test_candidates_need_both_endpoints_and_keep_original_score_order(self):
        report=summarize_endpoints(np.array([9,4]),np.array([.9,.8]),
            [([0],[1]),([2],[3])],[True,False,True,True])
        self.assertEqual(report['eligible_candidates'],1)
        self.assertEqual(report['highest']['candidate'],4)
        self.assertEqual(report['highest']['same_instance_score_rank'],2)

    def test_solver_costs_and_constraints_are_both_disabled_and_restored(self):
        costs=[self.cost() for _ in range(4)]
        rollout=SimpleNamespace(robot_self_collision_constraint=costs[0],primitive_collision_constraint=costs[1])
        optimizer=SimpleNamespace(robot_self_collision_cost=costs[2],primitive_collision_cost=costs[3])
        planner=SimpleNamespace(motion_gen=SimpleNamespace(rollout_fn=rollout,
            get_all_rollout_instances=lambda:[rollout,optimizer],
            world_collision=SimpleNamespace(_env_obbs_names=[['target']],
                _cube_tensor_list=[None,None,torch.tensor([[1]])])),set_obstacle_states=Mock())
        with collision_ablation(planner,'target','no_self'):
            self.assertFalse(costs[0].enabled);self.assertFalse(costs[2].enabled)
            self.assertTrue(costs[1].enabled);self.assertTrue(costs[3].enabled)
        self.assertTrue(all(cost.enabled and cost.weight.item()==2. for cost in costs))


if __name__=='__main__':unittest.main()
