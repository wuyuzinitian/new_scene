import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_geometry_fast import points_inside_oriented_boxes as fast
from isaaclab_pipeline.perception_geometry import points_inside_oriented_boxes as original
from litearm_migration.perception_worker import points_inside_oriented_boxes as tight


@pytest.mark.parametrize('margin',[0.,.002,.005])
@pytest.mark.parametrize('broadphase',[fast,tight])
def test_random_and_boundary_masks_match_exact_predicate(margin,broadphase):
    rng=np.random.default_rng(42);points=rng.uniform(-2,2,(30000,3));boxes=[]
    for _ in range(20):
        rotation=Rotation.random(random_state=rng)
        dims=rng.uniform(.01,.5,3);center=rng.uniform(-1,1,3)
        box=dict(center=center,dimensions=dims,quaternion_wxyz=rotation.as_quat()[[3,0,1,2]])
        boxes.append(box)
        local=rng.uniform(-1,1,(100,3))*(dims*.5+margin)
        local[:30,0]=dims[0]*.5+margin
        points=np.vstack([points,local@rotation.as_matrix().T+center])
    assert np.array_equal(broadphase(points,boxes,margin),original(points,boxes,margin))


def test_tight_bounds_preserve_long_thin_scene_fixtures():
    rotation=Rotation.from_euler('xyz',[.2,.44,.3])
    dimensions=np.array([.02,.07,2.5])
    center=np.array([-.7,.33,.15])
    points=np.random.default_rng(5).uniform(-1,1,(20000,3))*(dimensions*.5+.002)
    points=points@rotation.as_matrix().T+center
    box=dict(center=center,dimensions=dimensions,quaternion_wxyz=rotation.as_quat()[[3,0,1,2]])
    assert np.array_equal(tight(points,[box],.002),original(points,[box],.002))


def test_far_boxes_empty_input_and_negative_margin():
    box=dict(center=[10,10,10],dimensions=[.1]*3,quaternion_wxyz=[1,0,0,0])
    assert not fast(np.zeros((20,3)),[box]).any()
    assert fast(np.empty((0,3)),[box]).shape==(0,)
    with pytest.raises(ValueError):fast(np.zeros((2,3)),[box],-.01)
