"""Opening an initially clear closed hand must also be collision checked."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch,Mock
import numpy as np
import torch
from isaaclab_pipeline.grasp_execution import GraspSortingTask,NoCheckedRecoveryError


class HandMock:
    def __init__(self):
        self.angle=.2

    def set_angle(self,angle):
        self.angle=angle


class ReleaseSweepContract(unittest.TestCase):
    def test_zero_extra_opening_margin_still_rejects_native_collision(self):
        for native_clear in (False,True):
            with self.subTest(native_clear=native_clear),tempfile.TemporaryDirectory() as out,patch(
                    'isaaclab_pipeline.grasp_execution.world_clearance_reports') as extra:
                task=self.task(out);task.args=SimpleNamespace(opening_extra_clearance_m=0.)
                task.planner.check_states=lambda *unused:[native_clear]
                result=GraspSortingTask.opening_sweep_at(task,[0.]*6)
                self.assertEqual(result['passed'],native_clear)
                extra.assert_not_called()

    def test_rate_bounded_opening_completes_on_encoder_event_without_waiting_out_timeout(self):
        with tempfile.TemporaryDirectory() as out:
            values=torch.tensor([[.7]]);ticks=[]
            def command(target,seconds):
                ticks.append(seconds)
                values[0,0]=.006 if len(ticks)<62 else 0.
            task=SimpleNamespace(cycle_dir=Path(out),attached=None,drive_ids=[0],hand=Mock(),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=values),_grasp_aperture_speed_m_s=.25),
                command_hand=Mock(side_effect=command))
            self.assertEqual(GraspSortingTask.position_empty_hand(task,0.,'rate_bounded'),0.)
            self.assertEqual(len(ticks),62)
            self.assertTrue(all(value==.01 for value in ticks))
            import json
            report=json.loads((Path(out)/'rate_bounded_hand_position.json').read_text())
            self.assertEqual(report['tolerance_rad'],.005)
            self.assertLess(report['trace'][-1]['time_s'],report['actuation_timeout_s'])

    def test_intermediate_empty_hand_target_requires_explicit_full_sweep(self):
        with tempfile.TemporaryDirectory() as out:
            values=torch.tensor([[0.]])
            def command(target,seconds):values[0,0]=target
            task=SimpleNamespace(cycle_dir=Path(out),attached=None,drive_ids=[0],hand=Mock(),q=lambda:np.zeros(6),
                empty_closing_sweep_at=Mock(return_value=dict(passed=False)),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=values)),command_hand=Mock(side_effect=command))
            with self.assertRaises(RuntimeError):GraspSortingTask.position_empty_hand(task,.6,'not_opted_in')
            with self.assertRaises(NoCheckedRecoveryError):
                GraspSortingTask.position_empty_hand(task,.6,'blocked',allow_checked_intermediate=True)
            task.command_hand.assert_not_called()
            task.empty_closing_sweep_at.return_value=dict(passed=True)
            actual=GraspSortingTask.position_empty_hand(task,.6,'checked',allow_checked_intermediate=True)
            self.assertAlmostEqual(actual,.6,places=6)
            task.command_hand.assert_called_once_with(.6,.01)

    def test_empty_hand_requires_encoder_completion_and_updates_native_geometry(self):
        with tempfile.TemporaryDirectory() as out:
            values=torch.tensor([[.7]])
            def command(target,seconds):values[0,0]=target
            task=SimpleNamespace(cycle_dir=Path(out),attached=None,drive_ids=[0],hand=Mock(),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=values)),command_hand=Mock(side_effect=command))
            actual=GraspSortingTask.position_empty_hand(task,0.,'fixture')
            self.assertEqual(actual,0.)
            task.command_hand.assert_called_once_with(0.,.01)
            task.hand.set_angle.assert_called_once_with(0.)
            values[0,0]=.2;task.command_hand=Mock();task.hand.reset_mock()
            with self.assertRaises(NoCheckedRecoveryError):
                GraspSortingTask.position_empty_hand(task,0.,'blocked')
            task.hand.set_angle.assert_not_called()

    def test_empty_closing_checks_every_angle_without_disabling_targets(self):
        with tempfile.TemporaryDirectory() as out,patch(
                'isaaclab_pipeline.grasp_execution.world_clearance_reports',return_value=[dict(passed=True)]):
            task=self.task(out);task.planner.enable_obstacle=Mock()
            result=GraspSortingTask.empty_closing_sweep_at(task,[1.]*6)
            self.assertTrue(result['passed'])
            self.assertEqual(len(result['checks']),15)
            self.assertAlmostEqual(result['checks'][0]['angle_rad'],0.)
            self.assertAlmostEqual(result['checks'][-1]['angle_rad'],.7)
            self.assertAlmostEqual(task.hand.angle,.2)
            task.planner.enable_obstacle.assert_not_called()

    def test_blocked_empty_closure_requires_checked_local_preparation(self):
        for blocked in (False,True):
            with tempfile.TemporaryDirectory() as out:
                task=SimpleNamespace(cycle_dir=Path(out),q=lambda:np.zeros(6),
                    empty_closing_sweep_at=Mock(side_effect=[dict(passed=False),dict(passed=True)]),
                    recover_failed_grasp=Mock(side_effect=NoCheckedRecoveryError('blocked') if blocked else None))
                result=GraspSortingTask.prepare_empty_pusher_hand(task,'fixture')
                self.assertEqual(result,not blocked)
                task.recover_failed_grasp.assert_called_once_with(open_after=True,require_closing_clearance=True)

    def test_recovery_endpoint_opening_sweep_rejects_and_restores_lock(self):
        with tempfile.TemporaryDirectory() as out,patch(
            'isaaclab_pipeline.grasp_execution.world_clearance_reports',
            return_value=[dict(passed=True)]):
            task=self.task(out)
            result=GraspSortingTask.opening_sweep_at(task,[0.]*6)
            self.assertFalse(result['passed'])
            self.assertAlmostEqual(task.hand.angle,.2)

    def test_recovery_opening_lock_restored_on_native_error(self):
        with tempfile.TemporaryDirectory() as out:
            task=self.task(out,fail=True)
            with self.assertRaisesRegex(RuntimeError,'checker error'):
                GraspSortingTask.opening_sweep_at(task,[0.]*6)
            self.assertAlmostEqual(task.hand.angle,.2)

    def task(self,directory,fail=False):
        hand=HandMock()
        def check(names,positions):
            if fail:
                raise RuntimeError('simulated collision checker error')
            return [not (hand.angle<.001 and row[0]==0) for row in positions]
        planner=SimpleNamespace(
            analytic_batch_goal_candidates=lambda *args:[[
                dict(joint_positions=[0.]*6,score=0.),dict(joint_positions=[1.]*6,score=1.)]],
            check_states=check)
        return SimpleNamespace(hand=hand,planner=planner,attached=0,
            dynamics=SimpleNamespace(static_reports=lambda positions,*args:[dict(passed=True) for _ in positions]),
            timing_parameters=lambda:{},parameters=dict(effort_limits_nm=[16.]*6),
            assets=[SimpleNamespace(dimensions_m=(.1,.1,.1))],
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.2]]))),
            drive_ids=[0],q=lambda:np.zeros(6),frame=lambda:np.eye(4),
            carried_pose=lambda:(np.eye(4),np.eye(4),np.eye(4)),cycle_dir=Path(directory))

    def test_closed_clear_open_colliding_goal_is_removed(self):
        with tempfile.TemporaryDirectory() as out,patch(
            'isaaclab_pipeline.grasp_execution.world_clearance_reports',
            side_effect=lambda planner,names,positions:[dict(passed=True) for _ in positions]):
            task=self.task(out)
            result=GraspSortingTask.release_goals(task)
            self.assertEqual([row['score'] for row in result],[1.])
            self.assertAlmostEqual(task.hand.angle,.2,places=6)

    def test_hand_lock_restored_on_checker_error(self):
        with tempfile.TemporaryDirectory() as out:
            task=self.task(out,fail=True)
            with self.assertRaisesRegex(RuntimeError,'checker error'):
                GraspSortingTask.release_goals(task)
            self.assertAlmostEqual(task.hand.angle,.2,places=6)

    def test_predicted_release_uses_explicit_state_instead_of_live_payload(self):
        with tempfile.TemporaryDirectory() as out,patch(
                'isaaclab_pipeline.grasp_execution.world_clearance_reports',
                side_effect=lambda planner,names,positions:[dict(passed=True) for _ in positions]):
            task=self.task(out)
            forbidden=Mock(side_effect=AssertionError('Forecast must not read live payload state'))
            task.q=forbidden;task.carried_pose=forbidden;task.timing_parameters=forbidden
            task.robot=None;task.attached=None
            native=task.planner.analytic_batch_goal_candidates
            task.planner.analytic_batch_goal_candidates=Mock(side_effect=native)
            start=np.full(6,.1)
            result=GraspSortingTask.release_goals(task,start=start,carried=(np.eye(4),)*3,
                target=dict(index=0),parameters=dict(predicted=True),hand_angle=.2,label_prefix='predicted_')
            self.assertTrue(result)
            np.testing.assert_array_equal(task.planner.analytic_batch_goal_candidates.call_args.args[1],start)
            forbidden.assert_not_called()
            self.assertAlmostEqual(task.hand.angle,.2)


if __name__=='__main__':
    unittest.main()
