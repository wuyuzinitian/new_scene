from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from isaaclab_pipeline.grasp_recovery import oriented_recovery_goals
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class OrientedRecoveryContract(unittest.TestCase):
    def test_only_local_goals_are_proposed_without_changing_source_pose(self):
        position=np.asarray([.2,.3,.4]);rotation=np.eye(3);before=position.copy()
        goals=oriented_recovery_goals(position,rotation,[0.,0.,1.])
        self.assertTrue(goals)
        for goal in goals:
            self.assertLessEqual(np.linalg.norm(goal['offset_robot_m']),.15+1e-12)
            self.assertLessEqual(abs(goal['rotation_delta_deg']),10.)
            np.testing.assert_allclose(goal['position_robot_m'],position+goal['offset_robot_m'])
        np.testing.assert_array_equal(position,before)
        np.testing.assert_array_equal(rotation,np.eye(3))
        # Opposing world-up/inward directions must not create NaN goals.
        self.assertTrue(all(np.isfinite(x['position_robot_m']).all() for x in
            oriented_recovery_goals([.2,0.,0.],np.eye(3),[1.,0.,0.])))

    def task(self):
        plan=PlannedTrajectory(True,'checked',tuple(PIPER_ARM_JOINT_NAMES),
            positions=np.stack([np.zeros(6),np.full(6,.01)]))
        def prepare(*args,**kwargs):
            plan.prepared_dynamics={'unit_test_only':True};return True
        task=SimpleNamespace(frame=lambda:np.eye(4),contact_links=('pad',),
            planner=SimpleNamespace(analytic_batch_goal_candidates=Mock(return_value=[
                [dict(joint_positions=np.full(6,.01))]]),
                plan_contact_escape_interpolated=Mock(return_value=plan),
                check_recovery_curve=Mock(return_value=dict(passed=True))),
            opening_sweep_at=Mock(return_value=dict(passed=True)),
            timing_parameters=Mock(return_value=dict(actual_hand=True)),
            prepare_plan_timing=Mock(side_effect=prepare),dynamics=SimpleNamespace(model_signature='model'))
        return task,plan

    def test_actual_endpoint_opening_and_retimed_curve_are_required_before_return(self):
        task,plan=self.task();rows=[]
        curve=SimpleNamespace(collision_samples=lambda:plan.positions)
        with patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',return_value=[dict(passed=True)]),\
                patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
            result=GraspSortingTask.oriented_recovery_plan(task,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.],True,rows)
        self.assertIs(result,plan)
        self.assertEqual(task.planner.check_recovery_curve.call_count,2)
        task.opening_sweep_at.assert_called_once()
        self.assertTrue(rows[-1]['retimed_contact_escape']['passed'])
        self.assertTrue(task.prepare_plan_timing.call_args.kwargs['parameters']['actual_hand'])

    def test_failed_geometry_opening_or_timing_never_returns_a_plan(self):
        for fault in ('endpoint','source','opening','timing','retimed'):
            with self.subTest(fault=fault):
                task,plan=self.task();rows=[]
                gaps=[dict(passed=True),dict(passed=fault!='endpoint')]
                if fault=='source':task.planner.check_recovery_curve.return_value=dict(passed=False)
                elif fault=='opening':task.opening_sweep_at.return_value=dict(passed=False)
                elif fault=='timing':task.prepare_plan_timing.side_effect=None;task.prepare_plan_timing.return_value=False
                elif fault=='retimed':task.planner.check_recovery_curve.side_effect=[dict(passed=True),dict(passed=False)]
                curve=SimpleNamespace(collision_samples=lambda:plan.positions)
                with patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',side_effect=[[gaps[0]],[gaps[1]]]),\
                        patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
                    self.assertIsNone(GraspSortingTask.oriented_recovery_plan(
                        task,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.],True,rows))

    def test_invalid_rotation_or_world_up_is_rejected(self):
        for rotation,up in ((np.zeros((3,3)),[0.,0.,1.]),(np.eye(3),[0.,0.,0.])):
            with self.assertRaises(ValueError):oriented_recovery_goals([0.,0.,0.],rotation,up)

    def test_more_clearance_is_prioritized_without_weakening_the_margin(self):
        task,plan=self.task();rows=[]
        task.planner.analytic_batch_goal_candidates.return_value=[
            [dict(joint_positions=np.full(6,.01))],[dict(joint_positions=np.full(6,.02))]]
        curve=SimpleNamespace(collision_samples=lambda:plan.positions)
        with patch('isaaclab_pipeline.grasp_execution.world_clearance_reports',side_effect=[
                [dict(passed=True,minimum_gap_m=.006),dict(passed=True,minimum_gap_m=.02)],
                [dict(passed=True,minimum_gap_m=.02)]]),\
                patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics',return_value=(curve,{})):
            result=GraspSortingTask.oriented_recovery_plan(task,np.zeros(6),[0.,0.,0.],[1.,0.,0.,0.],True,rows)
        self.assertIs(result,plan)
        goals=oriented_recovery_goals([0.,0.,0.],np.eye(3),[0.,0.,1.])
        np.testing.assert_array_equal(task.planner.plan_contact_escape_interpolated.call_args.args[2],
            goals[1]['position_robot_m'])


if __name__=='__main__':
    unittest.main()
