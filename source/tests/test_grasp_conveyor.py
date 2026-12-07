"""Belt transport must never take control of an airborne/gripped body."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import torch
from isaaclab_pipeline.grasp_conveyor import GraspConveyor,main_belt_contact_force


class ParcelMock:
    def __init__(self):
        self.data=SimpleNamespace(object_link_pos_w=torch.tensor([[[.3,-.16,.6]]]),
            object_link_quat_w=torch.tensor([[[1.,0.,0.,0.]]]),
            object_link_vel_w=torch.tensor([[[0.,0.,-1.,0.,0.,0.]]]))
        self.writes=[]

    def write_object_pose_to_sim(self,pose,**kwargs):
        self.writes.append(pose.clone())
        self.data.object_link_pos_w[:]=pose[:,:,:3]

    def write_object_velocity_to_sim(self,*args,**kwargs):
        pass


class ConveyorContract(unittest.TestCase):
    def test_support_reader_uses_only_both_filtered_main_belt_colliders(self):
        sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.tensor(
            [[[[0.,0.,1.],[0.,0.,2.]]]])))
        scene={'parcel_03_belt_contacts':sensor}
        self.assertEqual(main_belt_contact_force(scene,3).tolist(),[0.,0.,3.])
        sensor.data.force_matrix_w=torch.zeros((1,1,1,3))
        with self.assertRaises(RuntimeError):
            main_belt_contact_force(scene,3)

    def test_ground_is_not_mistaken_for_successful_belt_landing(self):
        parcel=ParcelMock();parcel.data.object_link_pos_w[0,0,2]=.05
        parcel.data.object_link_vel_w.zero_()
        belt=GraspConveyor(parcel,[SimpleNamespace(dimensions_m=(.1,.1,.1))],.002,
            support_force=lambda index:[0.,0.,0.])
        with tempfile.TemporaryDirectory() as out:
            belt.queue(0,Path(out),0)
            for _ in range(1001):
                belt.before_step();belt.after_step()
            self.assertEqual(parcel.writes,[])
            self.assertEqual(len(belt.failures),1)
            self.assertEqual(belt.tasks,[])
            self.assertEqual(belt.records,[])
            self.assertTrue((Path(out)/'conveyor_landing_failure.json').is_file())

    def test_free_fall_is_not_overwritten(self):
        parcel=ParcelMock();support=[0.,0.,0.]
        belt=GraspConveyor(parcel,[SimpleNamespace(dimensions_m=(.1,.1,.1))],.002,
            support_force=lambda index:support)
        with tempfile.TemporaryDirectory() as out:
            belt.queue(0,Path(out),0)
            for _ in range(10):
                belt.before_step();belt.after_step()
            self.assertEqual(parcel.writes,[])
            parcel.data.object_link_pos_w[0,0,2]=.278
            parcel.data.object_link_vel_w.zero_()
            belt.after_step();belt.before_step()
            self.assertEqual(parcel.writes,[])
            support[2]=1.5
            for _ in range(3):
                belt.after_step()
            belt.before_step()
            self.assertEqual(len(parcel.writes),1)
            self.assertGreater(float(parcel.writes[0][0,0,0]),.3)
            self.assertAlmostEqual(float(parcel.writes[0][0,0,2]),.278,places=6)

    def test_invalid_contact_measurement_fails_before_belt_pose_control(self):
        parcel=ParcelMock()
        belt=GraspConveyor(parcel,[SimpleNamespace(dimensions_m=(.1,.1,.1))],.002,
            support_force=lambda index:[0.,0.,float('nan')])
        with tempfile.TemporaryDirectory() as out:
            belt.queue(0,Path(out),0)
            with self.assertRaises(RuntimeError):
                belt.after_step()
            self.assertEqual(parcel.writes,[])

    def test_blocked_delivery_finishes_as_failure_instead_of_draining_forever(self):
        parcel=ParcelMock();parcel.data.object_link_vel_w.zero_()
        belt=GraspConveyor(parcel,[SimpleNamespace(dimensions_m=(.1,.1,.1))],.01,
            support_force=lambda index:[0.,0.,2.])
        with tempfile.TemporaryDirectory() as out:
            belt.queue(0,Path(out),0)
            for _ in range(3):belt.after_step()
            assert belt.tasks[0]['phase']=='drive'
            # A collision prevents motion although pose-drive commands are sent.
            for _ in range(2000):belt.after_step()
            self.assertEqual(belt.tasks,[])
            self.assertEqual(len(belt.failures),1)
            self.assertEqual(belt.records,[])
            self.assertTrue((Path(out)/'conveyor_delivery_failure.json').exists())

    def test_missing_physical_contact_provider_is_not_a_legacy_fallback(self):
        with self.assertRaises(ValueError):
            GraspConveyor(ParcelMock(),[],.002,support_force=None)


if __name__=='__main__':
    unittest.main()
