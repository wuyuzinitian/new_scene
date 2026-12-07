from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import tempfile
import unittest

import numpy as np

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_piper_planning import (
    await_existing_next_plan,prepare_candidate_approach,PackagePlanningBudget,PlanningPassBudget)
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class PlanningPolicyTests(unittest.TestCase):
    def test_package_budget_matches_source_and_only_checks_query_boundaries(self):
        now=[10.];budget=PackagePlanningBudget(clock=lambda:now[0]);records=[]
        now[0]=12.99;self.assertFalse(budget.exhausted(records,'parcel'))
        now[0]=13.01;self.assertTrue(budget.exhausted(records,'parcel'))
        self.assertTrue(budget.exhausted(records,'parcel'))
        self.assertEqual(len(records),1);self.assertEqual(records[0]['budget_s'],3.)

    def test_total_pass_uses_the_source_ten_seconds_not_three_per_entire_scene(self):
        now=[0.];budget=PlanningPassBudget(clock=lambda:now[0]);records=[]
        now[0]=3.1;self.assertFalse(budget.exhausted(records))
        now[0]=10.1;self.assertTrue(budget.exhausted(records))
        self.assertEqual(records[0]['stage'],'planning_pass_budget_exhausted')
        self.assertEqual(records[0]['budget_s'],10.)

    def test_model_rpc_time_is_outside_source_motion_planning_budget(self):
        now=[0.];budget=PlanningPassBudget(clock=lambda:now[0]);records=[]
        now[0]=12.;budget.exclude_model_wait(3.)
        self.assertFalse(budget.exhausted(records))
        now[0]=13.01;self.assertTrue(budget.exhausted(records))
        second=[];self.assertTrue(budget.exhausted(second))
        self.assertEqual(second[0]['stage'],'planning_pass_budget_exhausted')
        self.assertAlmostEqual(second[0]['elapsed_s'],10.01)

    def plan(self,success=True,index=1):
        return PlannedTrajectory(success,'checked' if success else 'blocked',PIPER_ARM_JOINT_NAMES,
            positions=np.array([np.zeros(6),np.full(6,index+.1)]),
            ik_candidates=[dict(selected_candidate_index=index)] if success else [])

    def test_approach_batches_all_branches_and_preserves_the_selected_contact(self):
        branches=[dict(joint_positions=np.full(6,i+.1),_checked_contact_plan=object())
            for i in range(3)]
        plan=self.plan();planner=SimpleNamespace(
            plan_joint_goal_candidates_interpolated=Mock(return_value=plan))
        task=SimpleNamespace(planner=planner,joint_path=Mock())
        records=[];selected=prepare_candidate_approach(task,np.zeros(6),branches,records,7)
        self.assertIs(selected['_checked_contact_plan'],branches[1]['_checked_contact_plan'])
        self.assertIs(selected['_checked_pregrasp_plan'],plan)
        self.assertEqual(len(planner.plan_joint_goal_candidates_interpolated.call_args.args[2]),3)
        self.assertEqual(records[0]['stage'],'pregrasp_branch_batch')
        task.joint_path.assert_not_called()

    def test_failed_approach_never_yields_a_branch_for_loaded_search(self):
        task=SimpleNamespace(planner=SimpleNamespace(
            plan_joint_goal_candidates_interpolated=Mock(return_value=self.plan(False))),
            joint_path=Mock(return_value=self.plan(False)))
        branches=[dict(joint_positions=np.ones(6))]
        self.assertIsNone(prepare_candidate_approach(task,np.zeros(6),branches,[],0))
        task.joint_path.assert_called_once()

    def test_piper_fallback_does_not_start_custom_staging_even_with_a_pad_refiner(self):
        task=SimpleNamespace(planner=SimpleNamespace(
            plan_joint_goal_candidates_interpolated=Mock(return_value=self.plan(False))),
            joint_path=Mock(return_value=self.plan(False)),pad_refiner=object())
        with patch('isaaclab_pipeline.grasp_approach.staged_grasp_approach') as staging:
            self.assertIsNone(prepare_candidate_approach(task,np.zeros(6),
                [dict(joint_positions=np.ones(6))],[],0))
        staging.assert_not_called();task.joint_path.assert_called_once()

    def test_total_budget_is_checked_before_a_new_native_fallback(self):
        budget=PlanningPassBudget(clock=lambda:0.)
        budget.clock=lambda:10.1
        task=SimpleNamespace(planner=SimpleNamespace(
            plan_joint_goal_candidates_interpolated=Mock(return_value=self.plan(False))),
            joint_path=Mock(),planning_pass_budget=budget)
        self.assertIsNone(prepare_candidate_approach(task,np.zeros(6),
            [dict(joint_positions=np.ones(6))],[],0))
        task.joint_path.assert_not_called()

    def test_endpoint_change_cannot_reuse_another_branches_contact(self):
        plan=self.plan(index=0);plan.positions[-1]=2.
        task=SimpleNamespace(planner=SimpleNamespace(
            plan_joint_goal_candidates_interpolated=Mock(return_value=plan)))
        with self.assertRaisesRegex(RuntimeError,'paired contact endpoint'):
            prepare_candidate_approach(task,np.zeros(6),[dict(joint_positions=np.full(6,.1))],[],0)

    def task(self,directory):
        initial=Future();final=Future()
        task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper',race_next_plan=True),cycle_dir=Path(directory),
            ready_next_planning=dict(cycle=1,initial_plan_future=initial,planning_future=final))
        return task,initial,final

    def test_pending_search_does_not_block_actual_state_race(self):
        with tempfile.TemporaryDirectory() as directory:
            task,initial,final=self.task(directory)
            task.piper_runtime=Mock(side_effect=AssertionError('No blocking planner wait'))
            await_existing_next_plan(task,1,0)
            self.assertFalse(final.done())
            self.assertFalse(initial.done())
            task.piper_runtime.assert_not_called()
            self.assertTrue((Path(directory)/'existing_planning_wait.json').exists())

    def test_empty_initial_does_not_cancel_final_search(self):
        with tempfile.TemporaryDirectory() as directory:
            task,initial,final=self.task(directory)
            initial.set_result(dict(choice=None))
            await_existing_next_plan(task,1,0)
            self.assertFalse(final.done())

    def test_previous_cycle_and_physical_retry_do_not_wait_on_obsolete_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            task,_,_=self.task(directory);task.piper_runtime=Mock()
            await_existing_next_plan(task,2,0);await_existing_next_plan(task,1,1)
            task.piper_runtime.assert_not_called()

    def test_ready_initial_result_is_available_for_normal_adoption(self):
        with tempfile.TemporaryDirectory() as directory:
            task,initial,final=self.task(directory)
            result=dict(choice=dict(candidate=8));initial.set_result(result)
            await_existing_next_plan(task,1,0)
            self.assertIs(initial.result(),result)
            self.assertFalse(final.done())

    def test_loaded_search_starts_only_after_an_accepted_approach(self):
        import ast
        source=Path(__file__).resolve().parents[1]/'isaaclab_pipeline/grasp_execution.py'
        tree=ast.parse(source.read_text())
        select=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='select')
        loop=next(node for node in select.body if isinstance(node,ast.For) and isinstance(node.target,ast.Tuple))
        loaded=next(node for node in ast.walk(loop) if isinstance(node,ast.Call) and
            isinstance(node.func,ast.Attribute) and node.func.attr=='preflight_loaded_transfer')
        guard=next(node for node in loop.body if isinstance(node,ast.If) and
            ast.unparse(node.test)=='not approach.success')
        self.assertLess(guard.end_lineno,loaded.lineno)
        self.assertTrue(any(isinstance(node,ast.Continue) for node in ast.walk(guard)))


if __name__=='__main__':unittest.main()
