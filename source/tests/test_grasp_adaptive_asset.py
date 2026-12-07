import hashlib
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_adaptive_asset import write_parallel_hand_fixture,evaluate_lift_fixture
from isaaclab_pipeline.grasp_asset import URDF,GRIPPER_JOINTS


class MechanicsFixtureAssetContract(unittest.TestCase):
    def test_hand_isolated_without_modifying_task_assembly_or_losing_constraints(self):
        before=hashlib.sha256(URDF.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            path=write_parallel_hand_fixture(Path(directory)/'hand.urdf');root=ET.parse(path).getroot()
            names={node.get('name') for node in root.findall('link')}
            self.assertTrue(names)
            self.assertTrue(all(name.startswith('rq_') for name in names))
            self.assertEqual(len(root.findall('joint/mimic')),5)
            self.assertTrue(set(GRIPPER_JOINTS)<={node.get('name') for node in root.findall('joint')})
            self.assertTrue(all(node.find('parent').get('link') in names and node.find('child').get('link') in names
                for node in root.findall('joint')))
        self.assertEqual(hashlib.sha256(URDF.read_bytes()).hexdigest(),before)


class PhysicalLiftEvidenceContract(unittest.TestCase):
    def trace(self):
        rows=[]
        for time,height,palm,support in ((2.5,.3,.5,2.943),(4.1,.42,.62,0.),
                (4.5,.42,.62,0.),(5.9,.3,.62,2.943)):
            forces=np.zeros((2,3)) if time>5.8 else np.asarray([[0.,10.,0.],[0.,-10.,0.]])
            rows.append(dict(time_s=time,hand=dict(object_position_world_m=[0.,0.,height],
                palm_position_world_m=[0.,0.,palm],object_quaternion_wxyz=[1.,0.,0.,0.],
                palm_quaternion_wxyz=[1.,0.,0.,0.],distal_normal_forces_world_n=forces.copy(),
                normal_forces_world_n=forces.copy(),support_force_world_n=[0.,0.,support])))
        return rows

    def test_supported_then_lifted_held_and_released(self):
        report=evaluate_lift_fixture(self.trace(),'hand')
        self.assertTrue(report['lift_hold_release_pass'])
        self.assertAlmostEqual(report['minimum_object_rise_m'],.12)

    def test_stationary_contact_is_not_a_lift(self):
        trace=self.trace()
        for row in trace:row['hand']['object_position_world_m'][2]=.3
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])

    def test_support_force_disqualifies_a_claimed_lift(self):
        trace=self.trace();trace[1]['hand']['support_force_world_n'][2]=2.943
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])

    def test_translation_and_rotation_slip_fail(self):
        trace=self.trace();trace[1]['hand']['object_position_world_m'][0]=.04
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])
        trace=self.trace();xyzw=Rotation.from_rotvec([.4,0.,0.]).as_quat()
        trace[1]['hand']['object_quaternion_wxyz']=np.roll(xyzw,1)
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])

    def test_unilateral_hold_is_not_accepted(self):
        trace=self.trace();trace[1]['hand']['distal_normal_forces_world_n'][0]=0.
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])

    def test_failure_to_release_or_drop_is_rejected(self):
        trace=self.trace();trace[-1]['hand']['normal_forces_world_n'][0,0]=1.
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])
        trace=self.trace();trace[-1]['hand']['object_position_world_m'][2]=.42
        self.assertFalse(evaluate_lift_fixture(trace,'hand')['lift_hold_release_pass'])

    def test_missing_or_nonfinite_evidence_is_rejected(self):
        with self.assertRaises(ValueError):evaluate_lift_fixture(self.trace()[:-1],'hand')
        trace=self.trace();trace[1]['hand']['object_position_world_m'][0]=float('nan')
        with self.assertRaises(ValueError):evaluate_lift_fixture(trace,'hand')


if __name__=='__main__':
    unittest.main()
