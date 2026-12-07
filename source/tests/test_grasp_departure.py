from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.curobo_planner import Ur10CuroboPlanner
from isaaclab_pipeline.grasp_departure import sync_departure_context,departure_start_report,unloaded_curve_clear
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class ReleaseDepartureContract(unittest.TestCase):
    def task(self):
        return SimpleNamespace(released_departure_target='released',finished={2},attached=None,
            planner=SimpleNamespace(),q=lambda:np.zeros(6),drive_ids=[0],
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))))

    def test_only_a_known_released_unloaded_object_can_set_the_context(self):
        task=self.task();boxes=[dict(name='released',index=2)]
        sync_departure_context(task,boxes)
        self.assertEqual(task.planner.release_departure_obstacle,'released')
        task.attached=3;sync_departure_context(task,boxes)
        self.assertIsNone(task.planner.release_departure_obstacle)
        task.attached=None;task.finished.clear();sync_departure_context(task,boxes)
        self.assertIsNone(task.planner.release_departure_obstacle)
        task.finished.add(2);sync_departure_context(task,[])
        self.assertIsNone(task.planner.release_departure_obstacle)

    def test_closed_fingers_cannot_use_an_unloaded_departure_context(self):
        task=self.task();task.planner.release_departure_obstacle='released'
        task.robot.data.joint_pos[0,0]=.05
        task.planner.check_release_departure_start=Mock()
        self.assertFalse(departure_start_report(task)['search_allowed'])
        task.planner.check_release_departure_start.assert_not_called()

    def test_departure_context_only_survives_the_immediate_next_cycle(self):
        task=self.task();task.released_departure_cycle=4;task.active_cycle=4
        boxes=[dict(name='released',index=2)]
        sync_departure_context(task,boxes)
        self.assertEqual(task.planner.release_departure_obstacle,'released')
        task.active_cycle=5;sync_departure_context(task,boxes)
        self.assertIsNone(task.planner.release_departure_obstacle)
        self.assertEqual(task.finished,{2})

    def planner(self):
        flags=torch.tensor([[1,1]],dtype=torch.int32)
        checker=SimpleNamespace(_env_obbs_names=[['released','other']],_cube_tensor_list=[None,None,flags])
        planner=SimpleNamespace(_motion_gen_lock=nullcontext(),motion_gen=SimpleNamespace(world_collision=checker))
        def set_flags(updates):
            for name,value in updates:
                flags[0,checker._env_obbs_names[0].index(name)]=int(value)
        planner.set_obstacle_states=set_flags
        return planner,flags

    def test_start_permission_is_not_execution_proof_and_restores_all_obstacles(self):
        planner,flags=self.planner()
        def check(*args):
            np.testing.assert_array_equal(flags.numpy(),[[0,1]])
            return True,None
        planner.check_state=check
        report=Ur10CuroboPlanner.check_release_departure_start(planner,[],np.zeros(6),'released')
        self.assertTrue(report['search_allowed']);self.assertFalse(report['execution_certified'])
        self.assertTrue(report['full_curve_contact_exit_proof_required'])
        np.testing.assert_array_equal(flags.numpy(),[[1,1]])

    def test_unrelated_collision_never_receives_start_permission(self):
        planner,flags=self.planner();planner.check_state=lambda *args:(False,'world_collision')
        report=Ur10CuroboPlanner.check_release_departure_start(planner,[],np.zeros(6),'released')
        self.assertFalse(report['search_allowed'])
        np.testing.assert_array_equal(flags.numpy(),[[1,1]])

    def test_failed_diagnostic_restores_obstacle_even_on_exception(self):
        planner,flags=self.planner();planner.check_state=Mock(side_effect=RuntimeError('solver'))
        with self.assertRaises(RuntimeError):
            Ur10CuroboPlanner.check_release_departure_start(planner,[],np.zeros(6),'released')
        np.testing.assert_array_equal(flags.numpy(),[[1,1]])

    def test_missing_or_disabled_released_object_does_not_allow_search(self):
        planner,flags=self.planner();planner.check_state=Mock()
        self.assertFalse(Ur10CuroboPlanner.check_release_departure_start(planner,[],[], 'absent')['search_allowed'])
        flags[0,0]=0
        self.assertFalse(Ur10CuroboPlanner.check_release_departure_start(planner,[],[], 'released')['search_allowed'])
        planner.check_state.assert_not_called()

    def test_a_whole_curve_exit_failure_is_not_overridden_by_start_permission(self):
        task=self.task();task.planner.release_departure_obstacle='released'
        task.planner.check_execution_curve=Mock(return_value=dict(passed=False,reason='penetration_increased'))
        self.assertFalse(unloaded_curve_clear(task,np.zeros((10,6))))
        task.planner.check_execution_curve.assert_called_once()

    def test_released_start_does_not_force_an_independent_recovery_move(self):
        with tempfile.TemporaryDirectory() as directory:
            task=self.task();task.cycle_dir=Path(directory)
            task.planner.release_departure_obstacle='released'
            task.planner.check_state=lambda *args:(False,'world_collision')
            task.planner.check_release_departure_start=lambda *args:dict(search_allowed=True,execution_certified=False)
            task.sync_world=Mock();task.recover_failed_grasp=Mock(side_effect=AssertionError('No side move'))
            self.assertTrue(GraspSortingTask.prepare_pick_start(task))
            task.recover_failed_grasp.assert_not_called()


if __name__=='__main__':unittest.main()
