from threading import RLock
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from isaaclab_pipeline.grasp_kinematics import world_clearance_reports


class EndpointMarginContract(unittest.TestCase):
    def test_positive_native_gap_can_be_insufficient_for_tracking(self):
        names=[f'joint{i}' for i in range(1,7)]
        def state(values):
            spheres=torch.cat([values[:,:3],torch.full((len(values),1),.01,dtype=values.dtype)],dim=1)[:,None]
            return SimpleNamespace(get_link_spheres=lambda:spheres)
        checker=SimpleNamespace(_cube_tensor_list=[torch.tensor([[[.2,.2,.2]]]),
            torch.tensor([[[0.,0.,0.,1.,0.,0.,0.]]]),torch.tensor([[1]])],
            _env_obbs_names=[['fixture']])
        planner=SimpleNamespace(joint_names=names,_motion_gen_lock=RLock(),
            tensor_args=SimpleNamespace(to_device=lambda a:torch.as_tensor(a)),
            motion_gen=SimpleNamespace(world_collision=checker,kinematics=SimpleNamespace(get_state=state)))
        reports=world_clearance_reports(planner,names,np.asarray([
            [.111,0.,0.,0.,0.,0.],[.12,0.,0.,0.,0.,0.]]))
        self.assertFalse(reports[0]['passed'])
        self.assertTrue(reports[1]['passed'])
        self.assertAlmostEqual(reports[0]['minimum_gap_m'],.001,places=6)


if __name__=='__main__':
    unittest.main()
