import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from isaaclab_pipeline.grasp_handoff_observation import observation_handoff


def fixture():
    box=dict(index=0,name='pickup',center=[0.,0.,0.],dimensions=[.1]*3,quaternion_wxyz=[1.,0.,0.,0.])
    camera=SimpleNamespace(data=SimpleNamespace(pos_w=torch.tensor([[0.,0.,1.]]),
        quat_w_ros=torch.tensor([[1.,0.,0.,0.]]),
        intrinsic_matrices=torch.tensor([[[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]]])))
    task=SimpleNamespace(scene={'rgbd_camera':camera},robot=SimpleNamespace(data=SimpleNamespace(
        root_pos_w=torch.zeros((1,3)),root_quat_w=torch.tensor([[1.,0.,0.,0.]]))),
        boxes=lambda:[box],finished=set(),frame=lambda:np.eye(4),observation_current=Mock(return_value=True))
    result=dict(boxes=[copy.deepcopy(box)],frame=np.eye(4),request=dict(
        camera_to_robot=dict(translation_m=[0.,0.,1.],quaternion_xyzw=[0.,0.,0.,1.]),
        camera_params=dict(fx=100.,fy=100.,cx=50.,cy=50.)))
    return task,result


def test_stationary_fixed_camera_uses_source_guard_without_rerender(monkeypatch):
    monkeypatch.setenv('GRASP_SOURCE_HANDOFF_OBSERVATION','1')
    task,result=fixture();report={}
    assert observation_handoff(task,result,{},report)
    task.observation_current.assert_not_called()
    assert report['actual_curve_check_still_required']


def test_moved_camera_rejects_cached_prediction(monkeypatch):
    monkeypatch.setenv('GRASP_SOURCE_HANDOFF_OBSERVATION','1')
    task,result=fixture();task.scene['rgbd_camera'].data.pos_w[0,0]=.01
    assert not observation_handoff(task,result,{},{})


def test_changed_pickup_or_base_rejects_cached_prediction(monkeypatch):
    monkeypatch.setenv('GRASP_SOURCE_HANDOFF_OBSERVATION','1')
    task,result=fixture();result['boxes'][0]['center'][0]=.02
    assert not observation_handoff(task,result,{},{})
    task,result=fixture();result['frame'][0,3]=.02
    assert not observation_handoff(task,result,{},{})


def test_missing_sensor_evidence_and_disabled_policy_keep_depth_check(monkeypatch):
    task,result=fixture();monkeypatch.setenv('GRASP_SOURCE_HANDOFF_OBSERVATION','0')
    assert observation_handoff(task,result,{},{})
    task.observation_current.assert_called_once()
    task.observation_current.reset_mock()
    monkeypatch.setenv('GRASP_SOURCE_HANDOFF_OBSERVATION','1');result['request']={}
    assert observation_handoff(task,result,{},{})
    task.observation_current.assert_called_once()
