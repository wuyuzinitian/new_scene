from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

from isaaclab_pipeline.grasp_source_planning import JawPiperSelection


class HeldReleaseCache(unittest.TestCase):
    def runner(self,groups):
        return SimpleNamespace(task=SimpleNamespace(q=lambda:np.zeros(6)),
            planner=SimpleNamespace(analytic_batch_goal_candidates=Mock(return_value=groups)),
            closed_tool=lambda:nullcontext(),tool_records=[])

    def options(self):
        return [dict(release_position=[.3,-.4,.1+i*.01],predrop_position=[.3,-.4,.1+i*.01],
            drop_quaternion_wxyz=[1.,0.,0.,0.],drop_roll_index=i) for i in range(12)]

    def test_reachable_pose_beyond_first_eight_is_not_starved(self):
        groups=[[] for _ in range(12)];groups[10]=[dict(joint_positions=[.1]*6)]
        runner=self.runner(groups);options=self.options()
        result=JawPiperSelection.cache_jaw_release_options(runner,options)
        self.assertEqual(result[0]['drop_roll_index'],10)
        self.assertEqual(result[0]['predrop_joint_candidates'],[[.1]*6])
        self.assertEqual(len(result),12)
        runner.planner.analytic_batch_goal_candidates.assert_called_once()
        self.assertEqual(runner.tool_records[0]['reachable_goals'],1)
        self.assertTrue(runner.tool_records[0]['full_loaded_path_validation_still_required'])
        for row in result:
            original=options[row['drop_roll_index']]
            np.testing.assert_array_equal(row['release_position'],original['release_position'])
            np.testing.assert_array_equal(row['drop_quaternion_wxyz'],original['drop_quaternion_wxyz'])

    def test_payload_specific_cache_is_replaced_not_shared_with_previous_grasp(self):
        runner=self.runner([[]]*12);runner.scene2_predrop_cache=[dict(stale=True)]
        result=JawPiperSelection.cache_jaw_release_options(runner,self.options())
        self.assertEqual(runner.scene2_predrop_cache,[])
        self.assertFalse(any(row['exact_release_analytic_ik'] for row in result))

    def test_incomplete_batch_cannot_silently_delete_goals(self):
        runner=self.runner([[]])
        with self.assertRaisesRegex(RuntimeError,'Incomplete'):
            JawPiperSelection.cache_jaw_release_options(runner,self.options())

    def test_soft_release_order_prefers_joint_interior_without_changing_any_goal(self):
        from isaaclab_pipeline.grasp_release import release_joint_margin
        edge=[0.,3.133492,-1.,0.,.2,0.]
        interior=[0.,2.5,-1.,0.,.2,0.]
        groups=[[dict(joint_positions=edge)],[dict(joint_positions=interior)]]+[[]]*10
        runner=self.runner(groups);options=self.options()
        result=JawPiperSelection.cache_jaw_release_options(runner,options)
        self.assertEqual(result[0]['drop_roll_index'],1)
        self.assertEqual(result[1]['drop_roll_index'],0)
        self.assertAlmostEqual(result[1]['release_joint_limit_margin_rad'],3.1415926-3.133492)
        self.assertEqual(result[1]['predrop_joint_candidates'],[edge])
        self.assertEqual(len(result),len(options))
        for row in result:
            np.testing.assert_array_equal(row['release_position'],options[row['drop_roll_index']]['release_position'])
        with self.assertRaises(ValueError):release_joint_margin([float('nan')]*6)

    def test_loaded_endpoint_batch_keeps_only_reachable_torque_feasible_branches(self):
        rows=self.options()[:3]
        rows[1]['predrop_joint_candidates']=[[.1]*6]
        rows[2]['predrop_joint_candidates']=[[.2]*6,[.3]*6]
        client=SimpleNamespace(static_reports=Mock(return_value=[
            dict(passed=False),dict(passed=False),dict(passed=True)]))
        parameters=dict(effort_limits_nm=[16.]*6)
        runner=SimpleNamespace(task=SimpleNamespace(dynamics=client),
            actual_load_parameters=parameters,tool_records=[])
        result=JawPiperSelection.checked_release_endpoints(runner,rows)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['drop_roll_index'],2)
        self.assertEqual(result[0]['predrop_joint_candidates'],[[.3]*6])
        self.assertEqual(runner.scene2_predrop_cache[0]['joint_candidates'],[[.3]*6])
        client.static_reports.assert_called_once()
        self.assertIs(client.static_reports.call_args.args[2],parameters)
        self.assertNotIn('predrop_joint_positions',rows[2])


if __name__=='__main__':unittest.main()
