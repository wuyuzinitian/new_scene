import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from isaaclab_pipeline.grasp_execution import GraspSortingTask,PhysicalGraspFailure
from isaaclab_pipeline.grasp_piper_runtime import GraspPiperRuntime


class LocalProbeRetryContract(unittest.TestCase):
    def test_source_policy_retries_raw_pose_not_the_entire_package(self):
        with tempfile.TemporaryDirectory() as directory:
            choice=dict(pose=np.eye(4),target=dict(index=0,name='parcel_00'),
                planning_implementation='PiperSelectionRuntime')
            task=SimpleNamespace(args=SimpleNamespace(max_picks=1),assets=[None,None],
                out=Path(directory),finished=set(),failed_poses=[],deferred=set(),local_probe_retries={},
                acquire_choice=lambda *args:choice,
                pick=lambda candidate:(_ for _ in ()).throw(PhysicalGraspFailure('empty physical grip')),
                stop_arm=lambda:None,planner=SimpleNamespace(detach_object=lambda:None),
                recover_failed_contact=lambda index:None,pending_perception=None,
                q=lambda:np.zeros(6),hand_ids=list(range(6)),drive_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),
                    joint_vel=torch.zeros((1,6)))))
            runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[])
            self.assertFalse(GraspPiperRuntime.attempt_one_pick(runtime,0,Path(directory),None,None)[0])
            self.assertEqual(task.deferred,set())
            self.assertEqual(task.local_probe_retries,{})
            np.testing.assert_array_equal(task.failed_poses,[choice['pose']])

    def test_one_low_force_rejection_does_not_defer_the_entire_parcel(self):
        with tempfile.TemporaryDirectory() as directory:
            attempts=[]
            choice=dict(pose=np.eye(4),target=dict(index=0,name='parcel_00'))
            def pick(candidate):
                attempts.append(candidate['target']['index'])
                if len(attempts)==1:
                    raise PhysicalGraspFailure('one-sided probe',local_probe_retry=True)
                self.assertNotIn(0,task.deferred)
                return dict(success=True,status='released_on_conveyor',target='parcel_00')
            task=SimpleNamespace(args=SimpleNamespace(max_picks=1),assets=[None,None],
                out=Path(directory),finished=set(),failed_poses=[],deferred=set(),local_probe_retries={},
                acquire_choice=lambda *args:choice,pick=pick,stop_arm=lambda:None,
                planner=SimpleNamespace(detach_object=lambda:None),recover_failed_contact=lambda index:None,
                conveyor=SimpleNamespace(tasks=[],records=[dict(index=0)],failures=[]),frame=lambda:np.eye(4))
            task.q=lambda:np.zeros(6);task.boxes=lambda:[]
            task.hand_ids=list(range(6));task.drive_ids=[0]
            task.robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),
                joint_vel=torch.zeros((1,6)),joint_pos_target=torch.zeros((1,6))))
            task.cycle_dir=Path(directory)/'cycle_000';task.cycle_dir.mkdir()
            task.pending_perception=None
            runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[])
            first=GraspPiperRuntime.attempt_one_pick(runtime,0,task.cycle_dir,None,None)
            second=GraspPiperRuntime.attempt_one_pick(runtime,1,task.cycle_dir,None,None)
            self.assertFalse(first[0]);self.assertTrue(second[0])
            self.assertEqual(attempts,[0,0])
            self.assertEqual(task.local_probe_retries,{0:1})
            state=json.loads((Path(directory)/'cycle_000/physical_failure_state.json').read_text())
            self.assertEqual(len(state['measured_hand_joint_velocity_rad_s']),6)


if __name__=='__main__':
    unittest.main()
