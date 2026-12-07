import unittest
from unittest.mock import Mock
import numpy as np
from isaaclab_pipeline.dynamics_client import DynamicsClient


class ToolKinematicsContract(unittest.TestCase):
    def response(self):
        return dict(tool_poses_base_m=np.eye(4)[None].tolist(),jacobians_base=np.eye(6)[None].tolist(),
            frame_name='graspgen_base',jacobian_reference_frame='LOCAL_WORLD_ALIGNED',
            twist_order='linear_xyz_angular_xyz')

    def test_exact_model_service_preserves_frame_and_joint_order(self):
        client=DynamicsClient.__new__(DynamicsClient);client._request=Mock(return_value=self.response())
        result=client.tool_kinematics(np.zeros((1,6)),list('abcdef'),{})
        self.assertEqual(result['jacobians_base'].shape,(1,6,6))
        self.assertEqual(client._request.call_args.args[-1],'tool_kinematics')
        self.assertEqual(client._request.call_args.args[1],list('abcdef'))

    def test_invalid_model_response_fails_closed(self):
        for key,value in [('frame_name','other'),('jacobian_reference_frame','LOCAL'),
                ('twist_order','angular_first'),('jacobians_base',[[[np.nan]]]),
                ('tool_poses_base_m',np.zeros((1,4,4)).tolist())]:
            client=DynamicsClient.__new__(DynamicsClient);response=self.response();response[key]=value
            client._request=Mock(return_value=response)
            with self.subTest(key=key),self.assertRaises(RuntimeError):
                client.tool_kinematics(np.zeros((1,6)),list('abcdef'),{})

    def test_invalid_state_batch_is_not_sent_to_worker(self):
        client=DynamicsClient.__new__(DynamicsClient);client._request=Mock()
        for values in [[],np.zeros((0,6)),np.zeros((4097,6)),np.zeros((2,5)),np.full((1,6),np.nan)]:
            with self.assertRaises(ValueError):client.tool_kinematics(values,list('abcdef'),{})
        client._request.assert_not_called()


if __name__=='__main__':unittest.main()
