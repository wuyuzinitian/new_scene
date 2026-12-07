from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class ReleaseHandoffContract(unittest.TestCase):
    def test_clear_physical_release_returns_without_advancing_or_waiting_for_belt(self):
        queued=[];detached=[]
        def forbidden(*args,**kwargs):
            self.fail('Release handoff must not add a fixed simulation wait')
        task=SimpleNamespace(attached=0,held_relative_reference=np.eye(4),finished=set(),
            cycle_dir=Path('unused'),step=forbidden,
            planner=SimpleNamespace(detach_object=lambda:detached.append(True)),
            conveyor=SimpleNamespace(queue=lambda *args:queued.append(args)),
            parcels=SimpleNamespace(data=SimpleNamespace(object_link_pos_w=torch.tensor([[[.3,0.,.3]]]))))
        result=GraspSortingTask.finish_release(task,dict(index=0,name='parcel_00'),.12)
        self.assertTrue(result['success'])
        self.assertEqual(task.finished,{0})
        self.assertEqual(detached,[True]);self.assertEqual(len(queued),1)
        self.assertIsNone(task.attached);self.assertIsNone(task.held_relative_reference)

    def release_task(self,directory,jammed_while_adsorbed,load_while_adsorbed_n=0.):
        state=dict(angle=.17)
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor([[state['angle']]])),
            set_joint_position_target=lambda *args,**kwargs:None)
        task=SimpleNamespace(args=SimpleNamespace(physics_dt=.01),drive_ids=[0],robot=robot,
            payload_adsorbed=True,held_grip_active=True,cycle_dir=Path(directory),
            maybe_start_next_planning=lambda:None,end_held_grip=lambda:None,
            finish_release=lambda target,rise:dict(success=True,payload_adsorbed=task.payload_adsorbed),
            scene={f'{side}_parcel_contacts':SimpleNamespace(data=SimpleNamespace(
                force_matrix_w=torch.zeros((1,1,1,3)))) for side in ('left','right')})
        freed=[]
        def end_payload_adsorb():
            if task.payload_adsorbed:freed.append(state['angle'])
            task.payload_adsorbed=False
        task.end_payload_adsorb=end_payload_adsorb
        def step():
            if not (jammed_while_adsorbed and task.payload_adsorbed):state['angle']=max(0.,state['angle']-.004)
            robot.data.joint_pos=torch.tensor([[state['angle']]])
            task.scene['right_parcel_contacts'].data.force_matrix_w=torch.tensor(
                [[[[0.,0.,load_while_adsorbed_n if task.payload_adsorbed else 0.]]]])
        runtime=SimpleNamespace(_step=step,releasing=False,frame_count=0)
        task.piper_runtime=lambda:runtime
        return task,freed

    def test_release_opens_while_adsorbed_then_frees_the_parcel(self):
        import json,tempfile
        with tempfile.TemporaryDirectory() as directory:
            task,freed=self.release_task(directory,jammed_while_adsorbed=False)
            self.assertTrue(GraspSortingTask.release_event(task,dict(index=0,name='parcel_00'),.12)['success'])
            self.assertAlmostEqual(freed[0],.17-.032,places=6)
            event=json.loads((Path(directory)/'release_event.json').read_text())
            self.assertTrue(event['adsorb_ended_after_clearance'])
            self.assertIsNone(event['adsorb_freed_on_opening_stall'])

    def test_wedged_opening_frees_the_unloaded_parcel_instead_of_stalling(self):
        import json,tempfile
        with tempfile.TemporaryDirectory() as directory:
            task,freed=self.release_task(directory,jammed_while_adsorbed=True)
            self.assertTrue(GraspSortingTask.release_event(task,dict(index=0,name='parcel_00'),.12)['success'])
            self.assertEqual(freed,[.17])
            event=json.loads((Path(directory)/'release_event.json').read_text())
            self.assertTrue(event['cleared']);self.assertFalse(event['adsorb_ended_after_clearance'])
            self.assertLessEqual(event['adsorb_freed_on_opening_stall']['time_s'],.12)
            self.assertLess(event['trace'][-1]['time_s'],.25)

    def test_pad_pinned_on_the_locked_parcel_frees_it_instead_of_carrying_it_away(self):
        import json,tempfile
        with tempfile.TemporaryDirectory() as directory:
            task,freed=self.release_task(directory,jammed_while_adsorbed=True,load_while_adsorbed_n=18.6)
            self.assertTrue(GraspSortingTask.release_event(task,dict(index=0,name='parcel_00'),.12)['success'])
            self.assertEqual(freed,[.17])
            event=json.loads((Path(directory)/'release_event.json').read_text())
            self.assertTrue(event['cleared'])
            self.assertLessEqual(event['adsorb_freed_on_opening_stall']['time_s'],.12)

    def test_squeezed_stalled_parcel_is_not_freed_to_launch(self):
        import json,tempfile
        from isaaclab_pipeline.grasp_execution import PhysicalGraspFailure
        with tempfile.TemporaryDirectory() as directory:
            task,_=self.release_task(directory,jammed_while_adsorbed=True,load_while_adsorbed_n=104.)
            with self.assertRaises(PhysicalGraspFailure):
                GraspSortingTask.release_event(task,dict(index=0,name='parcel_00'),.12)
            event=json.loads((Path(directory)/'release_event.json').read_text())
            self.assertFalse(event['cleared']);self.assertIsNone(event['adsorb_freed_on_opening_stall'])

    def test_failed_release_is_not_finished_or_queued_for_conveyor_transport(self):
        from unittest.mock import Mock
        for position in ([0.,0.,.3],[.3,.4,.3],[.3,0.,.1],[float('nan'),0.,.3]):
            with self.subTest(position=position):
                task=SimpleNamespace(attached=0,held_relative_reference=np.eye(4),finished={1},
                    cycle_dir=Path('unused'),planner=SimpleNamespace(detach_object=Mock()),
                    conveyor=SimpleNamespace(queue=Mock()),
                    parcels=SimpleNamespace(data=SimpleNamespace(
                        object_link_pos_w=torch.tensor([[position]]))))
                result=GraspSortingTask.finish_release(task,dict(index=0,name='parcel_00'),.12)
                self.assertFalse(result['success']);self.assertEqual(result['status'],'release_failed')
                self.assertEqual(task.finished,{1});task.conveyor.queue.assert_not_called()
                task.planner.detach_object.assert_called_once()
                self.assertIsNone(task.attached)


if __name__=='__main__':
    unittest.main()
