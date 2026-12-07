import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class ClosedModelSync(unittest.TestCase):
    def test_carried_refresh_rebinds_world_and_exact_hulls_before_attachment(self):
        manager=Mock();planner=Mock();manager.attach_mock(planner,'planner')
        boxes=[dict(name='parcel',index=0)]
        sync=Mock(return_value=boxes);manager.attach_mock(sync,'sync')
        planner.attach_object.return_value=True
        task=SimpleNamespace(planner=planner,sync_world=sync,q=lambda:[0.]*6,frame=lambda:[],
            cycle_dir=Path('/not-written'),robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)))),
            hand_ids=[],collision_boxes=lambda value:value)
        with patch('isaaclab_pipeline.grasp_execution.write_json'):
            GraspSortingTask.refresh_carried_model(task,boxes[0],'actual')
        calls=[call[0] for call in manager.mock_calls]
        self.assertLess(calls.index('planner.detach_object'),calls.index('sync'))
        self.assertLess(calls.index('sync'),calls.index('planner.attach_object'))
        planner.update_obstacle_poses.assert_not_called()

    def test_pick_no_longer_updates_native_poses_without_their_source_bindings(self):
        source=Path(__file__).resolve().parents[1]/'isaaclab_pipeline/grasp_execution.py'
        tree=ast.parse(source.read_text())
        pick=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='pick')
        calls=[node for node in ast.walk(pick) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)]
        self.assertFalse(any(node.func.attr=='update_obstacle_poses' for node in calls))
        sync=next(node.lineno for node in calls if node.func.attr=='sync_world')
        attach=next(node.lineno for node in calls if node.func.attr=='attach_object')
        self.assertLess(sync,attach)


if __name__=='__main__':unittest.main()
