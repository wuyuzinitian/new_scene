from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
import unittest

import torch

from isaaclab_pipeline.grasp_execution import GraspSortingTask


class EncoderDiagnosticContract(unittest.TestCase):
    def test_contact_diagnostic_cannot_change_encoder_acceptance(self):
        for audit in (False,True):
            with self.subTest(audit=audit),tempfile.TemporaryDirectory() as directory:
                data=SimpleNamespace(joint_pos=torch.zeros((1,1)),joint_vel=torch.zeros((1,1)))
                sensor=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
                angles=iter([.02,.04,.06,.08]+[.08]*20)
                def step(*args):data.joint_pos[0,0]=next(angles)
                task=SimpleNamespace(args=SimpleNamespace(gripper_controller='position',contact_wrench_audit=audit),
                    robot=SimpleNamespace(data=data,set_joint_position_target=Mock()),drive_ids=[0],
                    update_hand_force_limit=Mock(),step=step,cycle_dir=Path(directory),
                    scene={'left_parcel_contacts':sensor,'right_parcel_contacts':sensor},
                    contact_wrench_observation=Mock(return_value=dict(pad_contact=False)))
                forces,report=GraspSortingTask.close_from_encoder(task,0)
                self.assertTrue(report['accepted'])
                self.assertFalse(report['contact_forces_used_for_acceptance'])
                self.assertEqual(task.contact_wrench_observation.call_count,int(audit))
                if audit:self.assertFalse(report['contact_wrench_used_for_acceptance'])


if __name__=='__main__':unittest.main()
