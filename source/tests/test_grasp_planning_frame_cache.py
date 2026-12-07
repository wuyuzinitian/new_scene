from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
import os

import numpy as np
import pytest

from isaaclab_pipeline.grasp_planning_frame_cache import FramePreparation,load_frame,signature


def frame():
    return FramePreparation(('test',),np.eye(4)[None],np.array([.9]),np.array([0]),{})


def test_concurrent_workers_prepare_a_value_once():
    state=frame();calls=[];lock=threading.Lock()
    def compute():
        with lock:calls.append(1)
        time.sleep(.03)
        return dict(points=np.ones((3,3)),ids=[1])
    with ThreadPoolExecutor(max_workers=10) as workers:
        results=list(workers.map(lambda _:state.memo('contexts','same',compute),range(10)))
    assert len(calls)==1
    results[0]['ids'].append(2)
    assert results[1]['ids']==[1]
    with pytest.raises(ValueError):results[0]['points'][0,0]=5.


def test_mutating_a_candidate_cannot_change_cached_original():
    @dataclass
    class Candidate:
        pose:np.ndarray
    state=frame()
    value=state.memo('candidate',0,lambda:Candidate(np.eye(4)),mutable=True)
    value.pose[0,3]=.1
    again=state.memo('candidate',0,lambda:pytest.fail('duplicate CPU preparation'),mutable=True)
    assert again.pose[0,3]==0.


def test_changed_world_or_policy_does_not_reuse_geometry():
    state=frame();calls=[]
    def compute():calls.append(1);return True
    box=dict(center=[0.,0.,0.],dimensions=[.1,.2,.3])
    key=signature((box,.128))
    state.memo('candidate',key,compute);state.memo('candidate',key,compute)
    box['center'][2]=.001
    state.memo('candidate',signature((box,.128)),compute)
    state.memo('candidate',signature((box,.12)),compute)
    assert len(calls)==3


def test_failed_preparation_can_retry_without_a_stuck_future():
    state=frame()
    with pytest.raises(RuntimeError,match='failed'):
        state.memo('instance',0,lambda:(_ for _ in ()).throw(RuntimeError('failed')))
    assert state.memo('instance',0,lambda:True)


def test_file_replacement_invalidates_immutable_frame(tmp_path):
    predictions=tmp_path/'predictions.npz';observed=tmp_path/'observed_instances.npz'
    np.savez(predictions,poses_robot_m=np.eye(4)[None],scores=[.9],candidate_mask_indices=[0])
    np.savez(observed,masks=np.ones((1,2,2)),pixels=[[0,0]],
        points_robot_m=[[0.,0.,1.]],points_camera_m=[[0.,0.,1.]])
    first=load_frame(predictions)
    assert load_frame(predictions) is first
    replacement=tmp_path/'replacement.npz'
    np.savez(replacement,poses_robot_m=np.eye(4)[None],scores=[.8],candidate_mask_indices=[0])
    replacement.replace(predictions)
    second=load_frame(predictions)
    assert second is not first
    assert second.scores[0]==.8 and first.scores[0]==.9


def test_in_place_overwrite_with_restored_mtime_is_not_a_hit(tmp_path):
    predictions=tmp_path/'predictions.npz';observed=tmp_path/'observed_instances.npz'
    np.savez(predictions,poses_robot_m=np.eye(4)[None],scores=[.9],candidate_mask_indices=[0])
    np.savez(observed,masks=np.ones((1,2,2)),pixels=[[0,0]],
        points_robot_m=[[0.,0.,1.]],points_camera_m=[[0.,0.,1.]])
    first=load_frame(predictions);before=predictions.stat()
    np.savez(predictions,poses_robot_m=np.eye(4)[None],scores=[.8],candidate_mask_indices=[0])
    os.utime(predictions,ns=(before.st_atime_ns,before.st_mtime_ns))
    second=load_frame(predictions)
    assert second is not first and second.scores[0]==.8
