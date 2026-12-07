import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
from litearm_migration.loaded_overlap import obstacle_hits


def test_loaded_broadphase_matches_signed_depths_and_skips_distant_boxes(monkeypatch):
    rng = np.random.default_rng(42)
    spheres = rng.normal(size=(20, 25, 4))
    spheres[..., 3] *= .15
    centers = rng.uniform(-3., 3., size=(45, 3))
    centers[-10:] += 10.
    rotations = Rotation.random(len(centers), random_state=rng).inv()
    poses = np.column_stack((-rotations.apply(centers), rotations.as_quat()[:, [3, 0, 1, 2]]))
    sizes = rng.uniform(.1, .5, size=(len(centers), 3))
    active = list(range(len(centers)))
    monkeypatch.setenv('LITEARM_LOADED_HULL_BROADPHASE', '0')
    expected = obstacle_hits(obstacle_sphere_penetrations, spheres, poses, sizes, active)

    calls = []

    def query(*args):
        calls.append(True)
        return obstacle_sphere_penetrations(*args)

    monkeypatch.setenv('LITEARM_LOADED_HULL_BROADPHASE', '1')
    result = obstacle_hits(query, spheres, poses, sizes, active)
    assert len(calls) <= len(active) - 10
    for index in active:
        np.testing.assert_array_equal(result[index], expected[index])


def test_loaded_broadphase_checks_near_tangent_pairs(monkeypatch):
    monkeypatch.setenv('LITEARM_LOADED_HULL_BROADPHASE', '1')
    calls = []

    def query(*args):
        calls.append(True)
        return obstacle_sphere_penetrations(*args)

    spheres = np.array([[[.6 + 1e-12, 0., 0., .1]]])
    hit = obstacle_hits(query, spheres, np.array([[0., 0., 0., 1., 0., 0., 0.]]),
                        np.array([[1., 1., 1.]]), [0])
    assert len(calls) == 1
    assert not hit[0].any()
