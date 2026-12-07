import numpy as np

from p1_migration.transport_probe import discard_isolated_depth
from p1_migration.online_probe import opposed_fallback_poses, opposed_top_proposals, prefer_supported_top_grasps


def test_payload_extent_ignores_lone_depth_return():
    parcel = np.column_stack([np.linspace(1.267, 1.433, 500), np.zeros((500, 2))])
    points = np.vstack([parcel, [1.05, 0., 0.], [1.4, 0., .22]])
    np.testing.assert_array_equal(discard_isolated_depth(points), parcel)


def test_payload_depth_keeps_supported_detached_surfaces():
    face = np.column_stack([np.linspace(0., .1, 40), np.zeros((40, 2))])
    points = np.vstack([face, face + [.2, 0., 0.]])
    np.testing.assert_array_equal(discard_isolated_depth(points), points)


def test_opposed_fallback_preserves_horizontal_closing_and_fit():
    angles = np.array([.7, 0.])
    gaps = np.array([0., .128])
    pads = np.tile([[-.02, .17], [.02, .21]], (2, 2, 1, 1))
    box = np.eye(4)
    poses = opposed_top_proposals(box, np.array([.16, .105, .065]), (angles, gaps, pads))
    assert poses.shape[0] > 0
    np.testing.assert_allclose(poses[:, 2, 0], 0.)
    np.testing.assert_allclose(np.abs(poses[:, 1, 0]), 1.)
    np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1.)
    assert np.all(poses[:, 2, 2] < 0.)
    assert len(opposed_top_proposals(box, np.array([.16, .15, .065]), (angles, gaps, pads))) == 0


def test_opening_fallback_uses_measured_geometry_only_when_padded_width_blocks(monkeypatch):
    from p1_migration import online_probe

    checked = []

    def proposals(box, dimensions, model):
        checked.append(dimensions[0])
        return [] if dimensions[0] > .128 else [box]

    monkeypatch.setattr(online_probe, 'opposed_top_proposals', proposals)
    body = np.eye(4)
    core = (body, np.array([.119, .14, .05]))
    padded = (body, core[1] + .012)
    poses, used_core = opposed_fallback_poses(padded, core, ())
    assert len(poses) == 1 and used_core
    assert checked == [.131, .119]
    np.testing.assert_allclose(padded[1] - core[1], .012)


def test_near_opening_proposals_keep_original_core_and_physical_gap():
    angles = np.array([.7, 0.])
    gaps = np.array([0., .128])
    pads = np.tile([[-.02, .17], [.02, .21]], (2, 2, 1, 1))
    jaw = angles, gaps, pads
    body = np.eye(4)
    dimensions = np.array([.16, .122, .065])
    assert not len(opposed_top_proposals(body, dimensions, jaw))
    poses, uses_core = opposed_fallback_poses((body, dimensions + .012), (body, dimensions), jaw)
    assert uses_core and len(poses) > 0
    np.testing.assert_array_equal(dimensions, [.16, .122, .065])
    too_wide = np.array([.16, .129, .065])
    assert not len(opposed_fallback_poses((body, too_wide + .012), (body, too_wide), jaw)[0])


def test_geometric_fallback_prefers_centered_pads_without_changing_scores():
    poses = np.tile(np.diag([1., -1., -1., 1.]), (3, 1, 1))
    poses[:, 1, 3] = [.025, .002, 0.]
    poses[:, 2, 3] = .02
    jaw = np.array([.7, 0.]), np.array([0., .128]), np.tile([[-.02, .01], [.02, .03]], (2, 2, 1, 1))
    rows = [dict(rank=i, score=1 / i) for i in (1, 2, 3)]
    support = {1: 1., 2: .95, 3: .7}
    ordered = prefer_supported_top_grasps(
        rows, poses, support, np.array([0., 0., 1.]),
        core=(np.eye(4), np.array([.12, .14, .06])), jaw_model=jaw)
    assert [row['rank'] for row in ordered] == [2, 1, 3]
    assert [row['score'] for row in rows] == [1., .5, 1/3]
