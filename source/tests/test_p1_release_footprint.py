import numpy as np

from p1_migration.online_probe import release_height_order
from p1_migration.transport_probe import free_release_slots, occupied_footprints, overlaps_footprint, ranked_branches
from p1_migration.transport_probe import release_tracking_conflict


def test_height_priority_uses_only_landed_parcels_and_keeps_other_heights():
    landed = [dict(name=f'p1_delivered_{i}') for i in range(7)]
    seen = [dict(name=f'p1_observed_instance_{i}') for i in range(8)]
    assert release_height_order(.065, True, seen + landed[:5]) == (.065, .075, .085)
    assert release_height_order(.065, True, seen + landed[:6]) == (.075, .065, .085)
    assert release_height_order(.065, True, seen + landed) == (.085, .065, .075)
    assert release_height_order(.065, False, seen + landed) == (.065, .070, .075)
    assert release_height_order(.07, True, seen + landed) == (.07,)


def test_loaded_release_checks_coupled_drift_near_shoulder_limit():
    pair = ['payload', 'placement edge']
    seen = []

    class Planner:
        def screen(self, q, **kwargs):
            seen.append(q)
            return dict(self_unresolved=[], world_unresolved=[dict(pair=pair)] if q[5] < -.06 else [])

    limits = np.tile([[-1.], [1.]], (1, 6))
    near = np.array([0., .98, 0., 0., 0., 0.])
    assert release_tracking_conflict(Planner(), np.zeros(6), .2, limits, payload=()) is None
    assert len(seen) == 3
    assert release_tracking_conflict(Planner(), near, .2, limits, payload=()) == pair
    assert max(q[1] for q in seen) <= 1.
    assert release_tracking_conflict(Planner(), near, .2, limits, payload=(), offset=np.zeros(6)) is None


def test_release_excludes_occupied_footprint_independent_of_drop_height():
    box = dict(name='p1_delivered_2', center=[1., 2., 3.],
               dimensions=[.20, .10, .07], quaternion_wxyz=[1., 0., 0., 0.])
    origin = np.array([1., 2., 0.])
    axes = np.array([[0., -1.], [1., 0.], [0., 0.]])
    occupied = occupied_footprints([box], origin, axes)
    np.testing.assert_allclose(occupied[0][1], [.05, .10])
    half = np.array([.03, .04])
    assert overlaps_footprint(np.array([0., 0.]), half, occupied)
    assert overlaps_footprint(np.array([.06, .12]), half, occupied)
    assert not overlaps_footprint(np.array([.09, .12]), half, occupied)


def test_release_slots_find_narrow_space_between_occupied_footprints():
    half = np.array([.060, .095])
    belt = np.array([.52, .30, .02])
    occupied = [(np.array([-.14, 0.]), np.array([.09, .13])),
                (np.array([.18, 0.]), np.array([.09, .13]))]
    slots = free_release_slots(half, belt, occupied)
    assert slots
    assert all(.01 < along < .03 for _, along in slots)
    for across, along in slots:
        center = np.array([along, across])
        assert not overlaps_footprint(center, half, occupied)
        assert np.all(np.abs(center) + half < belt[:2] * .5 - .020)
    assert not free_release_slots(half, belt, [(np.zeros(2), belt[:2] * .5)])


def test_batched_drop_endpoints_keep_ik_branch_order_and_rejections():
    class Solver:
        def solve(self, poses, seed):
            x = poses[:, 0, 3]
            q = np.repeat(np.column_stack((x + 1., x, x + 2.))[:, :, None], 6, axis=2)
            return q, np.broadcast_to([True, True, False], (len(x), 3))

    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., .2, .3]
    seed = np.full(6, 1.1)
    ranked = ranked_branches(Solver(), poses, seed)
    for pose, branches in zip(poses, ranked):
        expected = ranked_branches(Solver(), pose[None], seed)[0]
        np.testing.assert_array_equal(branches, expected)
        assert len(branches) == 2
        assert branches[0][0] == pose[0, 3] + 1.
