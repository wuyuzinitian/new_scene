import numpy as np
import pytest
from isaaclab_pipeline.grasp_branch_ranking import motion_branch_key


def test_branch_ranking_prefers_shorter_joint_motion_without_mutating_paths():
    start=np.zeros(6);goal=np.ones(6)*.2
    direct=np.array([start,goal]);contact=np.array([goal,goal+.01])
    winding=direct.copy();winding[1,-1]+=2*np.pi
    original=direct.copy()
    assert motion_branch_key(direct,contact,[5]*6,[5]*6)<motion_branch_key(winding,contact,[5]*6,[5]*6)
    np.testing.assert_array_equal(direct,original)
    with pytest.raises(ValueError):motion_branch_key(direct,contact,[0]*6,[5]*6)
