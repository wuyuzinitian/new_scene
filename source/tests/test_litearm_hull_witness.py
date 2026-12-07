import numpy as np
import trimesh
import pytest
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
from litearm_migration.hull_witness import interior_overlap


def test_witness_never_rejects_separated_or_touching_boxes():
    hull = ConvexSeparationProbe(trimesh.creation.box(extents=[.1, .1, .1]).vertices)
    for distance in (.1, .100000001, .2):
        assert interior_overlap(hull, hull, np.array([distance, 0., 0.]), np.eye(3)) is None
    assert interior_overlap(hull, hull, np.zeros(3), np.eye(3)) < 0.


def test_strict_witness_agrees_with_source_convex_check():
    rng = np.random.default_rng(42)
    first = ConvexSeparationProbe(trimesh.creation.icosphere(subdivisions=2, radius=.1).vertices)
    second = ConvexSeparationProbe(trimesh.creation.box(extents=[.12, .08, .15]).vertices)
    witnessed = 0
    for _ in range(100):
        center = rng.uniform(-.15, .15, 3)
        rotation = Rotation.random(random_state=rng).as_matrix()
        witness = interior_overlap(first, second, center, rotation)
        if witness is not None:
            witnessed += 1
            assert first.sufficient_convex_gap(second, center, rotation) < 0.
    assert witnessed > 10


def test_bbox_center_is_not_assumed_inside_irregular_hull():
    hull = ConvexSeparationProbe(np.array([[0., 0., 0.], [1., 0., 0.],
                                         [0., 1., 0.], [0., 0., 1.]]))
    assert interior_overlap(hull, hull, np.zeros(3), np.eye(3)) is None


def test_partial_overlap_without_either_object_center_inside():
    hull = ConvexSeparationProbe(trimesh.creation.box(extents=[.1]*3).vertices)
    assert interior_overlap(hull, hull, np.array([.075, 0., 0.]), np.eye(3)) < 0.
    assert interior_overlap(hull, hull, np.array([.1, 0., 0.]), np.eye(3)) is None


def test_installed_adapter_preserves_boundary_and_invalid_input_contract(monkeypatch):
    from litearm_migration.hull_witness import install
    original = ConvexSeparationProbe.sufficient_convex_gap
    monkeypatch.setattr(ConvexSeparationProbe, 'sufficient_convex_gap', original)
    monkeypatch.setenv('LITEARM_HULL_INTERIOR_WITNESS', '1')
    install()
    wrapped = ConvexSeparationProbe.sufficient_convex_gap
    install()
    assert ConvexSeparationProbe.sufficient_convex_gap is wrapped
    hull = ConvexSeparationProbe(trimesh.creation.box(extents=[.1]*3).vertices)
    for x in (0., .05, .1, .100000001, .2):
        center = np.array([x, 0., 0.])
        for margin in (0., .001):
            assert (wrapped(hull, hull, center, np.eye(3), minimum_gap_m=margin) >= margin) == (
                original(hull, hull, center, np.eye(3), minimum_gap_m=margin) >= margin)
    with pytest.raises(ValueError):
        wrapped(hull, hull, np.zeros(3), np.zeros((3, 3)))
