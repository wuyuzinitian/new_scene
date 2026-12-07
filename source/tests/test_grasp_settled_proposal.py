import copy
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_release import settled_release_proposal


@pytest.mark.parametrize('angle',[0.,90.,-90.])
def test_landing_uses_world_gravity_without_moving_actual_box(angle):
    frame=np.eye(4);frame[:3,:3]=Rotation.from_euler('x',angle,degrees=True).as_matrix()
    frame[:3,3]=[.1,-.3,.4]
    world_center=np.array([.4,-.1,.6])
    box=dict(center=(frame[:3,:3].T@(world_center-frame[:3,3])).tolist(),
        quaternion_wxyz=[1.,0.,0.,0.],dimensions=[.1,.2,.3])
    before=copy.deepcopy(box)
    proposal,report=settled_release_proposal(box,frame,.2)
    center=frame[:3,:3]@proposal['center']+frame[:3,3]
    expected=.2+abs(frame[2,:3])@(np.asarray(box['dimensions'])/2)
    np.testing.assert_allclose(center,[.4,-.1,expected])
    assert box==before
    assert report['actual_world_recheck_required'] and not report['execution_authorized']
    assert report['forced_wait_s']==0.


def test_no_upward_teleport_for_already_lower_center():
    box=dict(center=[0.,0.,.1],quaternion_wxyz=[1.,0.,0.,0.],dimensions=[.1]*3)
    result,report=settled_release_proposal(box,np.eye(4),.2)
    assert result==box and report['fall_distance_world_m']==0.
