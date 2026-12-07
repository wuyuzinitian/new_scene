from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import numpy as np

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class NarrowIntegrationContract(unittest.TestCase):
    def test_opening_optout_never_calls_collision_sweep_or_disables_obstacles(self):
        task=SimpleNamespace(args=SimpleNamespace(check_jaw_opening_sweep=False),q=lambda:np.zeros(6),
            planner=SimpleNamespace(enable_obstacle=Mock()),sync_world=Mock(),empty_hand_sweep_at=Mock())
        report=GraspSortingTask.opening_sweep_at(task,np.zeros(6))
        self.assertTrue(report['skipped']);self.assertFalse(report['collision_sweep_checked'])
        self.assertTrue(GraspSortingTask.check_partial_opening(task,0.)['skipped'])
        task.empty_hand_sweep_at.assert_not_called();task.sync_world.assert_not_called()
        task.planner.enable_obstacle.assert_not_called()
        with self.assertRaises(ValueError):GraspSortingTask.opening_sweep_at(task,[float('nan')]*6)
        with self.assertRaises(ValueError):GraspSortingTask.check_partial_opening(task,float('nan'))

    def test_default_mode_does_not_install_a_refiner(self):
        task=SimpleNamespace(args=SimpleNamespace(),planner=SimpleNamespace())
        GraspSortingTask.configure_pad_refiner(task)
        self.assertIsNone(task.pad_refiner)
        self.assertIsNone(task.planner.grasp_pad_refiner)

    def test_explicit_mode_binds_own_planner_and_hand(self):
        task=SimpleNamespace(args=SimpleNamespace(target_pad_collision_model='source-hull'),
            planner=SimpleNamespace(),hand=object(),assets=[])
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.SourceHullPadRefiner') as factory:
            GraspSortingTask.configure_pad_refiner(task)
            factory.assert_called_once_with(task.planner,task.hand,task.assets,refine_neighbors=False,clearance='strict')
        self.assertIs(task.pad_refiner,task.planner.grasp_pad_refiner)

    def test_scene_mode_is_explicit_and_rejects_compound_identities(self):
        task=SimpleNamespace(args=SimpleNamespace(target_pad_collision_model='scene-source-hull',
            parcel_collision_proxy='oriented-obb'),planner=SimpleNamespace(),hand=object(),assets=[])
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.SourceHullPadRefiner') as factory:
            GraspSortingTask.configure_pad_refiner(task)
            factory.assert_called_once_with(task.planner,task.hand,task.assets,refine_neighbors=True,clearance='strict')
        task.args.parcel_collision_proxy='convex-boxes'
        with self.assertRaises(ValueError):GraspSortingTask.configure_pad_refiner(task)

    def test_relaxed_policy_reaches_the_actual_refiner(self):
        task=SimpleNamespace(args=SimpleNamespace(target_pad_collision_model='scene-source-hull',
            parcel_collision_proxy='oriented-obb',grasp_clearance_profile='simulation-relaxed'),
            planner=SimpleNamespace(),hand=object(),assets=[])
        with patch('isaaclab_pipeline.grasp_pad_narrowphase.SourceHullPadRefiner') as factory:
            GraspSortingTask.configure_pad_refiner(task)
            factory.assert_called_once_with(task.planner,task.hand,task.assets,
                refine_neighbors=True,clearance='simulation-relaxed')

    def task(self):
        clear=SimpleNamespace(success=True,positions=np.array([[0.]*6,[.1]*6]),status='graph')
        failed=SimpleNamespace(success=False,status='blocked')
        planner=SimpleNamespace(tcp_pose=lambda *args:(np.zeros(3),[1.,0.,0.,0.]),
            _motion_gen_lock=nullcontext(),enable_obstacle=Mock(),
            plan_pose_interpolated=Mock(return_value=failed),
            check_states=Mock(side_effect=lambda names,rows:[True]*len(rows)))
        task=SimpleNamespace(planner=planner,args=SimpleNamespace(),
            pad_refiner=SimpleNamespace(target=dict(name='parcel')),
            prepare_plan_timing=Mock(return_value=True))
        return task,clear,failed

    def test_target_excluded_graph_is_restored_and_rechecked_before_adoption(self):
        task,clear,failed=self.task()
        with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',side_effect=[failed,clear]):
            result=GraspSortingTask.joint_path(task,np.zeros(6),np.full(6,.1),allow_trajopt=False)
        self.assertTrue(result.success)
        self.assertEqual(result.status,'SOURCE_HULL_RECHECKED_GRAPH_APPROACH')
        self.assertEqual(task.planner.enable_obstacle.call_args_list[0].args,('parcel',False))
        self.assertEqual(task.planner.enable_obstacle.call_args_list[1].args,('parcel',True))
        task.planner.check_states.assert_called_once()
        task.prepare_plan_timing.assert_called_once()

    def test_failed_target_recheck_never_prepares_or_returns_graph(self):
        task,clear,failed=self.task()
        task.planner.check_states.side_effect=lambda names,rows:[False]*len(rows)
        with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',side_effect=[failed,clear]):
            result=GraspSortingTask.joint_path(task,np.zeros(6),np.full(6,.1),allow_trajopt=False)
        self.assertFalse(result.success)
        task.prepare_plan_timing.assert_not_called()

    def test_native_graph_exception_restores_target(self):
        task,clear,failed=self.task()
        with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',side_effect=[failed,RuntimeError('native')]):
            with self.assertRaises(RuntimeError):
                GraspSortingTask.joint_path(task,np.zeros(6),np.full(6,.1),allow_trajopt=False)
        self.assertEqual(task.planner.enable_obstacle.call_args_list[-1].args,('parcel',True))

    def test_loaded_hand_never_uses_unloaded_target_excluded_graph(self):
        task,clear,failed=self.task();task.attached=0
        with patch('isaaclab_pipeline.grasp_graph_path.graph_joint_path',return_value=failed) as generate:
            result=GraspSortingTask.joint_path(task,np.zeros(6),np.full(6,.1),allow_trajopt=False)
        self.assertFalse(result.success)
        generate.assert_called_once()
        task.planner.enable_obstacle.assert_not_called()


if __name__=='__main__':unittest.main()
