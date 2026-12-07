import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_sphere_depths import sphere_box_depths
from litearm_migration import sphere_overlap


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fast_sphere_overlap_keeps_source_mask(monkeypatch, dtype):
    if sphere_overlap._kernel is None:
        pytest.skip('Numba unavailable')
    monkeypatch.setenv('LITEARM_FAST_SPHERE_OVERLAP', '1')
    rng = np.random.default_rng(49)
    input_spheres = rng.normal(size=(15, 971, 4)).astype(dtype) * .15
    input_spheres[:, :10, 3] = -1.
    query = sphere_overlap.prepared_query(input_spheres, sphere_box_depths)
    for quaternion in Rotation.random(6, random_state=rng).as_quat():
        pose = np.r_[[.05, -.09, .08], quaternion[[3, 0, 1, 2]]]
        dims = [.2, .15, .4]
        np.testing.assert_array_equal(query(pose, dims), sphere_box_depths(input_spheres, pose, dims) > 0.)


def test_tangencies_follow_source_arithmetic(monkeypatch):
    if sphere_overlap._kernel is None:
        pytest.skip('Numba unavailable')
    monkeypatch.setenv('LITEARM_FAST_SPHERE_OVERLAP', '1')
    pose = [0., 0., 0., 1., 0., 0., 0.]
    dims = [.125, .5, .25]
    v = .0625 + .25
    spheres = np.array([[[x, .23, .11, .25] for x in
                         (np.nextafter(v, 0.), v, np.nextafter(v, 1.))]])
    compare = sphere_overlap.prepared_query(spheres, sphere_box_depths)
    expected = sphere_box_depths(spheres, pose, dims) > 0.
    np.testing.assert_array_equal(compare(pose, dims), expected)
