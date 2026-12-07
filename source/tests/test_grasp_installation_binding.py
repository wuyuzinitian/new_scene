import unittest
from unittest.mock import patch
import numpy as np
from scripts.audit_grasp_installation import request_bound_instances


class InstallationInstanceBinding(unittest.TestCase):
    def test_global_top_candidates_cannot_be_assigned_to_another_parcel(self):
        data=dict(poses_robot_m=np.repeat(np.eye(4)[None],4,axis=0),
            poses_camera_m=np.repeat(np.eye(4)[None],4,axis=0),candidate_mask_indices=np.array([3,7,3,7]))
        data['poses_robot_m'][:,0,3]=[1.,2.,3.,4.]
        contexts={name:dict(target=dict(name=name,index=i),mask_indices=[mask],points=np.ones((3,3))*i)
            for i,(name,mask) in enumerate((('first',3),('second',7)))}
        with patch('isaaclab_pipeline.grasp_scene_candidates.observed_candidate_contexts',return_value=(contexts,{})):
            groups=request_bound_instances(dict(all_instances_predicted=True,boxes=[]),data,{},1)
        self.assertEqual(groups['first']['source_candidate_indices'],[0])
        self.assertEqual(groups['second']['source_candidate_indices'],[1])
        self.assertEqual(groups['second']['world']['target']['name'],'second')
        self.assertEqual(groups['second']['poses'][0,0,3],2.)


if __name__=='__main__':unittest.main()
