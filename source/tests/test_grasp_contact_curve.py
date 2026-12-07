import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class ContactCurveContract(unittest.TestCase):
    def test_clear_waypoints_do_not_qualify_an_unsafe_contact_cubic(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            poses=np.eye(4)[None]
            np.savez(path/'predictions.npz',poses_robot_m=poses,poses_camera_m=poses,scores=[.9])
            np.savez(path/'observed_instances.npz',masks=np.ones((1,1,1),dtype=bool),
                target_mask_index=0,pixels=np.zeros((12,2),dtype=int),
                points_robot_m=np.tile([0.,0.,.195],(12,1)))
            box=dict(index=0,name='parcel',center=[0.,0.,.195],dimensions=[.1]*3)
            source=np.zeros((3,6));source[:,0]=[0.,.03,.04];source[:,1]=[0.,.01,.04]
            plan=SimpleNamespace(success=True,status='discrete_clear',positions=source)
            swept=[];pregrasp_goals=[]
            def check(names,values):
                swept.append(np.asarray(values))
                return [False]*len(values)
            def analytic(names,q,pre,quats):
                pregrasp_goals.extend(np.asarray(pre))
                return [[dict(joint_positions=np.zeros(6))] for _ in pre]
            planner=SimpleNamespace(check_state=lambda *args:True,check_states=check,
                analytic_batch_goal_candidates=analytic,
                plan_cartesian_line_interpolated=lambda *args,**kwargs:plan,
                enable_obstacle=Mock())
            task=SimpleNamespace(sync_world=lambda:[box],finished=set(),deferred=set(),
                failed_poses=[],frame=lambda:np.eye(4),q=lambda:np.zeros(6),boxes=lambda:[box],
                planner=planner,cycle_dir=path,hand_ids=list(range(6)),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)))),
                args=SimpleNamespace(max_grasp_width=.12,grasp_ranking='stability',
                    grasp_insertion_mode='bidirectional'),
                jaw_angles=[],jaw_gaps=[],pad_z_centers=[],pad_half_extents=[],
                closing_sweep_clear=Mock(side_effect=AssertionError('Unsafe contact reached closure preflight')))
            geometry=dict(observed_width_m=.08,closing_span_m=[-.04,.04])
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',return_value=geometry),\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                selected=GraspSortingTask.select(task,dict(predictions=str(path/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0)))
            self.assertIsNone(selected)
            self.assertTrue(swept)
            self.assertTrue(any(goal[2]>0. for goal in pregrasp_goals))
            self.assertTrue(all(len(values)>len(source) for values in swept))
            task.closing_sweep_clear.assert_not_called()
            records=json.loads((path/'candidate_plans_rank_0.json').read_text())
            batch=next(record for record in records if record['stage']=='batch_pregrasp_ik')
            self.assertEqual(batch['insertion_mode'],'bidirectional')
            self.assertTrue(any(row['insertion_backoff_m']<0. for row in batch['depth_summary']))
            self.assertEqual(sum(row['observed_supported_poses'] for row in batch['depth_summary']),
                len(pregrasp_goals))
            checks=[record for record in records if record['stage']=='contact_cubic']
            self.assertEqual(len(checks),len(swept))
            self.assertTrue(all(not check['passed'] for check in checks))


if __name__=='__main__':
    unittest.main()
