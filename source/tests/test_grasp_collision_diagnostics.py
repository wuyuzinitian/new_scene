import threading
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import torch

from isaaclab_pipeline.grasp_collision_diagnostics import proxy_collision_report


def test_diagnostic_keeps_obstacle_flags_and_attributes_proxy_overlap():
    spheres=torch.tensor([[[0.,0.,0.,.01],[2.,0.,0.,.01]]])
    config=SimpleNamespace(link_sphere_idx_map=torch.tensor([0,1]),link_name_to_idx_map={'pad':0,'arm':1})
    kinematics=SimpleNamespace(kinematics_config=config,get_state=lambda value:
        SimpleNamespace(get_link_spheres=lambda:spheres))
    flags=torch.tensor([[1.,0.]])
    checker=SimpleNamespace(_env_obbs_names=[['near','disabled']],_cube_tensor_list=[
        torch.tensor([[[.02,.02,.02],[.02,.02,.02]]]),
        torch.tensor([[[0.,0.,0.,1.,0.,0.,0.],[0.,0.,0.,1.,0.,0.,0.]]]),flags])
    planner=SimpleNamespace(_motion_gen_lock=threading.RLock(),joint_names=['joint1'],
        tensor_args=SimpleNamespace(to_device=lambda x:torch.tensor(x)),
        motion_gen=SimpleNamespace(kinematics=kinematics,world_collision=checker),enable_obstacle=Mock())
    original=flags.clone()
    report=proxy_collision_report(planner,['joint1'],[0.])
    hits=report['native_proxy_world_hits']
    assert len(hits)==1 and hits[0]['obstacle']=='near' and hits[0]['link']=='pad'
    np.testing.assert_allclose(hits[0]['proxy_penetration_m'],.02,atol=1e-8)
    assert report['diagnostic_only'] and report['acceptance_unchanged']
    torch.testing.assert_close(flags,original)
    planner.enable_obstacle.assert_not_called()
