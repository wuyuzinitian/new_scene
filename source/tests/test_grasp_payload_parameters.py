import unittest
import numpy as np
from isaaclab_pipeline.grasp_asset import GRIPPER_JOINTS
from isaaclab_pipeline.grasp_dynamics import payload_parameters


class PayloadParametersContract(unittest.TestCase):
    def test_predicted_and_measured_payload_use_same_mass_and_rotation_convention(self):
        base=dict(payload=None,effort_limits_nm=[16.]*6)
        local=np.eye(4);local[:3,:3]=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        local[:3,3]=[.01,.02,.2]
        result=payload_parameters(base,np.arange(6)*.01,local,.3,[.1,.2,.3])
        self.assertIsNone(base['payload'])
        self.assertEqual(list(result['locked_gripper_joint_positions']),list(GRIPPER_JOINTS))
        np.testing.assert_array_equal(result['payload']['com_tool_m'],[.01,.02,.2])
        expected=np.diag([.1**2+.3**2,.2**2+.3**2,.1**2+.2**2])*.3/12
        np.testing.assert_allclose(result['payload']['inertia_com_tool_kg_m2'],expected)
        self.assertEqual(result['effort_limits_nm'],[16.]*6)


if __name__=='__main__':
    unittest.main()
