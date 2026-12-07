import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.cartesian_batch import cartesian_pose_samples,piper_line_proposals


class CartesianOrientationContract(unittest.TestCase):
    def quaternion(self,angle):
        return Rotation.from_euler('z',angle).as_quat()[[3,0,1,2]]

    def test_short_and_zero_translation_reach_the_requested_attitude(self):
        for distance in (0.,.005,.015,.04,.10):
            with self.subTest(distance=distance):
                target=np.asarray([distance,0.,0.]);quat=self.quaternion(.3)
                points,quats,recovery=cartesian_pose_samples([0.,0.,0.],self.quaternion(0.),target,quat,.005)
                self.assertTrue(recovery)
                np.testing.assert_allclose(points[-1],target,atol=1e-12)
                self.assertAlmostEqual(abs(float(quats[-1]@quat)),1.,places=12)
                chain=np.vstack([self.quaternion(0.),quats])
                angles=2.*np.arccos(np.clip(abs(np.sum(chain[:-1]*chain[1:],axis=1)),0.,1.))
                self.assertLessEqual(angles.max(),.05+1e-10)

    def test_constant_attitude_preserves_existing_line_sampling(self):
        points,quats,recovery=cartesian_pose_samples([0.,0.,0.],[1.,0.,0.,0.],[.015,0.,0.],[1.,0.,0.,0.],.005)
        self.assertFalse(recovery);self.assertEqual(len(points),3)
        np.testing.assert_allclose(points[:,0],[.005,.01,.015])
        np.testing.assert_array_equal(quats,np.tile([1.,0.,0.,0.],(3,1)))

    def test_bad_geometry_cannot_produce_a_route(self):
        for spacing,quat in ((0.,[1.,0.,0.,0.]),(.005,[0.,0.,0.,0.]),(.005,[np.nan,0.,0.,0.])):
            with self.assertRaises(ValueError):
                cartesian_pose_samples([0.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.],quat,spacing)

    def test_batch_ik_receives_same_complete_samples_as_single_line(self):
        targets=[[0.,0.,0.],[.015,0.,0.]];goal=self.quaternion(.3);captured=[]
        def inverse(positions,quats,current):
            captured.extend(zip(positions,quats))
            return [[] for _ in positions]
        with patch('isaaclab_pipeline.piper_analytic_ik.inverse_suction_batch',side_effect=inverse):
            result=piper_line_proposals(np.zeros(6),[0.,0.,0.],self.quaternion(0.),targets,goal,
                tuple(f'j{i}' for i in range(6)),{},.02,5.,.02,.005)
        self.assertEqual(result,[None,None])
        offset=0
        for target in targets:
            points,quats,_=cartesian_pose_samples([0.,0.,0.],self.quaternion(0.),target,goal,.005)
            actual=captured[offset:offset+len(points)];offset+=len(points)
            np.testing.assert_allclose(np.asarray([x[0] for x in actual]),points)
            np.testing.assert_allclose(np.asarray([x[1] for x in actual]),quats)


if __name__=='__main__':
    unittest.main()
