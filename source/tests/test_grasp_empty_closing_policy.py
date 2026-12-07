import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask
from scripts.replay_source_grasp_selection import recorded_task_arguments


class EmptyClosingPolicyTests(unittest.TestCase):
    def test_default_skip_never_mutates_hand_or_world_or_claims_grip_proof(self):
        for args in (SimpleNamespace(skip_first_contact_closing_sweep=True),SimpleNamespace()):
            task=SimpleNamespace(args=args,planner=Mock(),hand=Mock(),_planner_parcel_boxes=[])
            accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
            self.assertTrue(accepted);self.assertTrue(records[0]['skipped'])
            self.assertFalse(records[0]['physical_grip_verified'])
            self.assertTrue(records[0]['endpoint_and_path_checks_unchanged'])
            self.assertFalse(task.planner.mock_calls);self.assertFalse(task.hand.mock_calls)

    def first_contact_task(self,clear):
        return SimpleNamespace(args=SimpleNamespace(),
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.1]]))),
            drive_ids=[0],hand=Mock(),
            jaw_angles=np.linspace(0.,.7,64),jaw_gaps=np.linspace(.128,0.,64),
            pad_z_centers=[0.],pad_half_extents=[.005,.01,.02],
            _planner_parcel_boxes=[dict(name='parcel_00',center=[0.,0.,0.],
                quaternion_wxyz=[1.,0.,0.,0.],dimensions=[.064,.05,.05])],
            planner=SimpleNamespace(tcp_pose=Mock(return_value=([0.,0.,0.],[1.,0.,0.,0.])),
                enable_obstacle=Mock(),check_states=Mock(side_effect=clear)))

    def test_first_contact_sweep_stops_at_selected_parcel_width(self):
        task=self.first_contact_task(lambda *_:[True])
        accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
        self.assertTrue(accepted)
        self.assertAlmostEqual(records[0]['first_contact_gap_m'],.064)
        self.assertAlmostEqual(max(row['angle_rad'] for row in records),.35,places=2)
        self.assertEqual(task.planner.enable_obstacle.call_args_list[0].args,('parcel_00',False))
        self.assertEqual(task.planner.enable_obstacle.call_args.args,('parcel_00',True))
        self.assertAlmostEqual(task.hand.set_angle.call_args.args[0],.1)

    def test_off_centre_parcel_sweeps_the_far_jaw_until_it_arrives(self):
        task=self.first_contact_task(lambda *_:[True])
        task._planner_parcel_boxes[0]['center']=[.02,0.,0.]
        accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
        self.assertTrue(accepted)
        self.assertAlmostEqual(records[0]['first_contact_gap_m'],.104)
        self.assertAlmostEqual(records[0]['second_contact_gap_m'],.024)
        self.assertAlmostEqual(max(row['angle_rad'] for row in records),.7*(1-.024/.128),places=2)
        task._planner_parcel_boxes[0]['center']=[.04,0.,0.]
        accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
        self.assertEqual(records[0]['second_contact_gap_m'],0.)
        self.assertAlmostEqual(max(row['angle_rad'] for row in records),.7)

    def test_first_contact_sweep_rejects_neighbour_struck_before_target(self):
        task=self.first_contact_task(lambda *_:[False])
        accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
        self.assertFalse(accepted);self.assertFalse(records[-1]['environment_and_self_clear'])
        self.assertEqual(task.planner.enable_obstacle.call_args.args,('parcel_00',True))

    def test_explicit_legacy_check_retains_rejection_and_restores_state(self):
        task=SimpleNamespace(args=SimpleNamespace(check_empty_closing_sweep=True),
            robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[.1]]))),
            drive_ids=[0],hand=Mock(),planner=SimpleNamespace(
                enable_obstacle=Mock(),check_states=Mock(return_value=[False])))
        accepted,records=GraspSortingTask.closing_sweep_clear(task,[0.]*6,'parcel_00')
        self.assertFalse(accepted);self.assertEqual(records[0]['angle_rad'],.7)
        self.assertAlmostEqual(task.hand.set_angle.call_args.args[0],.1)
        self.assertEqual(task.planner.enable_obstacle.call_args.args,('parcel_00',True))

    def test_historical_and_new_capture_policy_replay_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'run_configuration.json'
            for value,expected in (({},True),({'check_empty_closing_sweep':False},False),
                    ({'check_empty_closing_sweep':True},True)):
                path.write_text(json.dumps(dict(arguments=value)))
                args,provenance=recorded_task_arguments(Path(directory))
                self.assertEqual(args.check_empty_closing_sweep,expected)
                self.assertEqual(provenance['historical_empty_closing_sweep_inferred'],
                    'check_empty_closing_sweep' not in value)
