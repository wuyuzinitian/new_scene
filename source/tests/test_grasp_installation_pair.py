import unittest
from unittest.mock import Mock

import numpy as np

from scripts.audit_grasp_installation import paired_endpoints


class InstallationPairTest(unittest.TestCase):
    def test_exact_raw_pose_and_standoff_reach_original_pair_solver(self):
        poses=np.repeat(np.eye(4)[None],2,axis=0)
        poses[:,:3,3]=[[.1,.2,.3],[.2,.3,.4]]
        original=poses.copy();reference=np.arange(6,dtype=float)
        planner=Mock(joint_names=tuple('abcdef'))
        planner.analytic_batch_continuous_goal_pairs.return_value=[dict(success=True),dict(success=False)]
        result=paired_endpoints(planner,poses,reference,.058)
        np.testing.assert_array_equal(result,[True,False])
        args,kwargs=planner.analytic_batch_continuous_goal_pairs.call_args
        np.testing.assert_array_equal(args[1],reference)
        np.testing.assert_allclose(args[2],poses[:,:3,3]-[0,0,.058])
        np.testing.assert_array_equal(args[4],poses[:,:3,3])
        np.testing.assert_array_equal(args[3],args[5])
        self.assertEqual(kwargs,dict(fallback_to_numerical=False))
        np.testing.assert_array_equal(poses,original)


if __name__=='__main__':unittest.main()
