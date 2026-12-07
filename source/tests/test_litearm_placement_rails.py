from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from litearm_migration.placement_rails import active_rails, rail_overlaps


def test_side_rail_touches_only_sample_with_penetration():
    rail = dict(quaternion_wxyz=[1., 0., 0., 0.], center=[0., 0., 0.],
                dimensions=[.08, 1.25, .08])
    rotations = np.broadcast_to(np.eye(3), (3, 3, 3))
    centers = np.array([[.2, 0., 0.], [.115, 0., 0.], [.09, 0., 0.]])
    np.testing.assert_array_equal(rail_overlaps(centers, rotations, [.075, .045, .05], rail),
                                  [False, False, True])


def test_rotated_payload_separates_on_its_own_axes():
    rail = dict(quaternion_wxyz=[1., 0., 0., 0.], center=[0., 0., 0.],
                dimensions=[.08, .08, .08])
    r = Rotation.from_euler('z', 45., degrees=True).as_matrix()[None]
    c = np.array([[.10, -.10, 0.]])
    np.testing.assert_array_equal(rail_overlaps(c, r, [.15, .015, .05], rail), [False])


def test_other_obstacles_not_added_to_rail_check():
    names = ['placement_frame_0', 'placement_frame_1', 'feed_slope']
    boxes = {name: {'name': name} for name in names}
    planner = SimpleNamespace(_collision_cuboids=boxes)
    assert active_rails(planner, names, [True, False, True]) == [boxes[names[0]]]
