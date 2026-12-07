import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES
from isaaclab_pipeline.validate_grasp_run import loaded_preflight_evidence_errors,planning_boundary_matches


class PreflightEvidenceContract(unittest.TestCase):
    def test_only_exact_native_float32_rounding_is_a_matching_boundary(self):
        expected=np.full(6,.1234567890123)
        rounded=expected.astype(np.float32).astype(np.float64)
        self.assertTrue(planning_boundary_matches(expected,rounded))
        self.assertTrue(planning_boundary_matches(expected,expected.copy()))
        altered=rounded.copy();altered[0]+=1e-8
        self.assertFalse(planning_boundary_matches(expected,altered))
        self.assertFalse(planning_boundary_matches(expected,np.full(6,np.nan)))
        self.assertFalse(planning_boundary_matches(expected,0.))

    def fixture(self,directory):
        root=Path(directory)
        report=dict(passed=True,prediction_only=True,checked_before_physical_grip=True,
            lift_checked=True,transport_checked=True,target='parcel',start_joints_rad=[0.]*6,
            lift_collision_proof=dict(passed=True))
        (root/'loaded_transfer_preflight.json').write_text(json.dumps(report))
        np.savez(root/'loaded_transfer_preflight.npz',
            lift_positions=np.stack([np.zeros(6),np.full(6,.1)]),
            transport_positions=np.stack([np.full(6,.1),np.full(6,.2)]),
            joint_names=np.asarray(PIPER_ARM_JOINT_NAMES))
        np.savez(root/'contact_plan.npz',source=np.zeros((2,6)))
        (root/'preflight_release_opening_sweep.json').write_text(json.dumps(dict(
            world_and_self_checked=True,retained_goals=1)))
        (root/'preflight_transport_alternatives.json').write_text(json.dumps([dict(passed=True,timing_passed=True)]))
        return dict(target=dict(name='parcel'),loaded_transfer_preflight=str(root/'loaded_transfer_preflight.json'))

    def test_complete_prediction_is_not_itself_a_physical_task_certificate(self):
        with tempfile.TemporaryDirectory() as directory:
            choice=self.fixture(directory)
            self.assertEqual(loaded_preflight_evidence_errors(directory,choice),[])

    def test_disconnected_curve_or_wrong_executed_contact_is_rejected(self):
        for kind in ('disconnected','contact','scalar_start','missing_timing','opening'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);choice=self.fixture(root)
                if kind=='disconnected':
                    np.savez(root/'loaded_transfer_preflight.npz',
                        lift_positions=np.stack([np.zeros(6),np.full(6,.1)]),
                        transport_positions=np.stack([np.full(6,.15),np.full(6,.2)]),
                        joint_names=np.asarray(PIPER_ARM_JOINT_NAMES))
                elif kind=='contact':
                    np.savez(root/'contact_plan.npz',source=np.full((2,6),.01))
                elif kind=='scalar_start':
                    path=root/'loaded_transfer_preflight.json';data=json.loads(path.read_text())
                    data['start_joints_rad']=0.;path.write_text(json.dumps(data))
                elif kind=='missing_timing':
                    (root/'preflight_transport_alternatives.json').write_text('[{"passed":true}]')
                else:
                    (root/'preflight_release_opening_sweep.json').write_text('{"retained_goals":0}')
                self.assertTrue(loaded_preflight_evidence_errors(root,choice))

    def test_missing_or_wrong_cycle_certificate_is_not_legacy_success(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertTrue(loaded_preflight_evidence_errors(directory,{}))
            choice=self.fixture(directory);choice['loaded_transfer_preflight']=directory+'/other.json'
            self.assertTrue(loaded_preflight_evidence_errors(directory,choice))


if __name__=='__main__':
    unittest.main()
