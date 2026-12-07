import copy

import numpy as np
import pytest

from scripts.audit_grasp_piper_alignment import audit_jaw_pose_adaptation


def adapted():
    raw=np.eye(4);raw[:3,3]=[.3,.1,.2]
    pose=raw.copy();pose[2,3]-=.02
    return raw,dict(pose=pose.tolist(),learned_pose=raw.tolist(),insertion_backoff_m=.02,
        pregrasp_offset_m=.04,insertion_mode='backoff:closing_sweep_strikes_neighbour')


def test_approved_axial_repair_is_not_claimed_to_be_raw():
    raw,row=adapted();report=audit_jaw_pose_adaptation(row,raw,.06)
    assert report['tool_pose_adaptation_passed']
    assert not report['raw_pose_unchanged']


@pytest.mark.parametrize('change',['rotation','lateral','learned','offset','reason','distance'])
def test_unapproved_pose_changes_fail(change):
    raw,row=adapted();row=copy.deepcopy(row)
    if change=='rotation':row['pose'][0][0]=.99
    if change=='lateral':row['pose'][0][3]+=.001
    if change=='learned':row['learned_pose'][0][3]+=.001
    if change=='offset':row['pregrasp_offset_m']=.06
    if change=='reason':row['insertion_mode']='backoff:arbitrary'
    if change=='distance':row['insertion_backoff_m']=.07
    assert not audit_jaw_pose_adaptation(row,raw,.06)['tool_pose_adaptation_passed']


def test_unmodified_pose_and_standoff_pass():
    raw=np.eye(4)
    report=audit_jaw_pose_adaptation(dict(pose=raw,pregrasp_offset_m=.06),raw,.06)
    assert report['raw_pose_unchanged'] and report['tool_pose_adaptation_passed']
