from types import SimpleNamespace

import numpy as np

from p1_migration.route_probe import ArmHullBounds, SourceClearance, box_probe, convex_pair_gap, posed_hull, rigid_relative


def test_first_conflict_keeps_mount_exception_and_reports_real_obstacle():
    checker = SourceClearance.__new__(SourceClearance)
    identity = np.eye(4)
    dims = np.full(3, .1)
    checker.frames = SimpleNamespace(evaluate=lambda q, aperture: {'base_link': identity})
    checker.shapes = {'base_link': [(box_probe(dims), identity, None)]}
    checker.pairs = []
    checker.pair_indices = np.empty((0, 3), dtype=int)
    checker.arm_pair_count = 0
    bounds = np.array([-dims / 2, dims / 2])
    checker.world = [('/World/dizuo', identity, dims, bounds, None)]
    checker.world_bounds = np.array([bounds])

    clear = checker.screen(np.zeros(6), first_conflict=True)
    assert clear['fixed_mount_contact']
    assert not clear['world_unresolved']

    checker.world.append(('/World/obstacle', identity, dims, bounds, None))
    checker.world_bounds = np.array([bounds, bounds])
    full = checker.screen(np.zeros(6))
    first = checker.screen(np.zeros(6), first_conflict=True)
    assert first['world_unresolved'][0]['pair'] == full['world_unresolved'][0]['pair']
    assert first['world_unresolved'][0]['pair'] == ['base_link', '/World/obstacle']


def test_closure_checks_inner_knuckle_but_allows_pad_contact():
    checker = SourceClearance.__new__(SourceClearance)
    identity = np.eye(4)
    dims = np.full(3, .1)
    body = box_probe(dims)
    checker.frames = SimpleNamespace(evaluate=lambda q, aperture: {'rq_right_inner_knuckle': identity})
    far = identity.copy()
    far[0, 3] = .2
    checker.shapes = {'rq_right_inner_knuckle': [(body, far, None)],
                      'rq_right_inner_finger_pad': [(body, identity, None)]}
    assert checker.payload_knuckle_conflict(np.zeros(6), .2, identity, dims) is None
    checker.shapes['rq_right_inner_knuckle'] = [(body, identity, None)]
    assert checker.payload_knuckle_conflict(np.zeros(6), .2, identity, dims) == 'rq_right_inner_knuckle'


def test_short_lift_ignores_only_pad_contact_with_observed_neighbors():
    checker = SourceClearance.__new__(SourceClearance)
    identity = np.eye(4)
    dims = np.full(3, .1)
    hull = box_probe(dims)
    links = ('rq_left_inner_finger_pad', 'rq_left_inner_knuckle')
    far = identity.copy()
    far[0, 3] = .3
    checker.frames = SimpleNamespace(evaluate=lambda q, aperture:
                                     dict(zip(links, (identity, far if q[0] == 0 else identity))))
    checker.shapes = {link: [(hull, identity, None)] for link in links}
    checker.pairs = checker.hand_payload_pairs = []
    checker.arm_pair_count = 0
    checker.pair_indices = np.empty((0, 3), dtype=int)
    bounds = np.array([-dims / 2, dims / 2])
    neighbor = 'p1_observed_instance_13'
    checker.world = [(neighbor, identity, dims, bounds, None)]
    checker.world_bounds = np.array([bounds])
    q = np.zeros(6)
    assert checker.screen(q)['world_unresolved'][0]['pair'] == [links[0], neighbor]
    assert not checker.screen(q, allow_lift_pad_contact=True)['world_unresolved']
    assert checker.screen(np.ones(6), first_conflict=True,
                          allow_lift_pad_contact=True)['world_unresolved'][0]['pair'] == [links[1], neighbor]
    for obstacle in ('/World/source_belt', 'p1_delivered_1'):
        checker.world.append((obstacle, identity, dims, bounds, None))
        checker.world_bounds = np.array([bounds, bounds])
        assert checker.screen(q, first_conflict=True,
                              allow_lift_pad_contact=True)['world_unresolved'][0]['pair'] == [links[0], obstacle]
        checker.world.pop()


def test_loaded_clearance_reserve_applies_only_to_fixed_parcels():
    checker = SourceClearance.__new__(SourceClearance)
    identity = np.eye(4)
    dims = np.full(3, .1)
    checker.frames = SimpleNamespace(evaluate=lambda q, aperture: {'graspgen_base': identity})
    checker.shapes = {}
    checker.hull_bounds = SimpleNamespace(evaluate=lambda _: ([], np.empty((0, 2, 3))))
    checker.pairs = checker.hand_payload_pairs = []
    checker.arm_pair_count = 0
    checker.pair_indices = np.empty((0, 3), dtype=int)
    obstacle = identity.copy()
    obstacle[0, 3] = .105
    bounds = obstacle[:3, 3] + np.array([-dims / 2, dims / 2])
    checker.world = [(name, obstacle, dims, bounds, None) for name in
                     ('/World/conveyor_module/parcel_2', 'p1_delivered_1')]
    checker.world_bounds = np.array([bounds, bounds])
    checker.fixed_parcels = np.array([True, False])
    q = np.zeros(6)
    load = identity, dims
    assert checker.screen(q, payload=load)['world_unresolved'] == []
    issues = checker.screen(q, payload=load, placement_gap_m=.010)['world_unresolved']
    assert [issue['pair'][-1] for issue in issues] == ['/World/conveyor_module/parcel_2']
    assert np.isclose(issues[0]['witness_m'], .005)


def test_return_overlap_allowance_is_limited_to_pads_and_fixed_parcels():
    checker = SourceClearance.__new__(SourceClearance)
    identity = np.eye(4)
    dims = np.full(3, .1)
    hull = box_probe(dims)
    pad = 'rq_left_inner_finger_pad'
    knuckle = 'rq_left_inner_knuckle'
    checker.frames = SimpleNamespace(evaluate=lambda q, aperture: {pad: identity, knuckle: identity})
    checker.pairs = checker.hand_payload_pairs = []
    checker.arm_pair_count = 0
    checker.pair_indices = np.empty((0, 3), dtype=int)
    q = np.zeros(6)
    for link, depth, fixed, blocked in (
        (pad, .0049, True, False),
        (pad, .0051, True, True),
        (pad, .0049, False, True),
        (knuckle, .0049, True, True),
    ):
        checker.shapes = {link: [(hull, identity, None)]}
        checker.hull_bounds = ArmHullBounds(checker.shapes)
        name = '/World/conveyor_module/parcel_2' if fixed else '/World/source_belt'
        pose = identity.copy()
        pose[0, 3] = .1 - depth
        bounds = pose[:3, 3] + np.array([-dims / 2, dims / 2])
        checker.world = [(name, pose, dims, bounds, None)]
        checker.world_bounds = np.array([bounds])
        checker.fixed_parcels = np.array([fixed])
        assert checker.screen(q)['world_unresolved']
        for first in (False, True):
            result = checker.screen(q, first_conflict=first, allow_return_pad_overlap=True)
            assert bool(result['world_unresolved']) == blocked


def test_convex_fast_path_only_skips_narrowphase_for_certified_separation():
    body = box_probe(np.full(3, .1))
    calls = []
    first = SimpleNamespace(vertex_low=body.vertex_low, vertex_high=body.vertex_high,
                            sufficient_convex_gap=lambda *args, **kw: calls.append(1) or -.01)
    pose = np.eye(4)
    pose[0, 3] = .12
    assert np.isclose(convex_pair_gap(first, body, pose, 1e-6), .02)
    assert not calls
    pose[0, 3] = .1 + 1e-6
    assert convex_pair_gap(first, body, pose, 1e-6) == -.01
    assert calls == [1]


def test_rigid_relative_matches_linear_solve_for_rotated_poses():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(42)
    for _ in range(12):
        poses = np.tile(np.eye(4), (2, 1, 1))
        poses[:, :3, :3] = Rotation.random(2, random_state=rng).as_matrix()
        poses[:, :3, 3] = rng.normal(size=(2, 3))
        np.testing.assert_allclose(rigid_relative(*poses), np.linalg.solve(*poses), atol=1e-12)


def test_batched_bounds_match_scalar_geometry_and_preserve_hull_order():
    from scipy.spatial.transform import Rotation
    from p1_migration.route_probe import ConvexSeparationProbe

    rng = np.random.default_rng(17)
    box = box_probe(np.array([.07, .1, .2]))
    tetrahedron = ConvexSeparationProbe(np.eye(4, 3))

    def pose():
        transform = np.eye(4)
        transform[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        transform[:3, 3] = rng.normal(size=3)
        return transform

    shapes = {'arm': [(box, pose(), None), (tetrahedron, pose(), None)], 'pad': [(box, pose(), None)]}
    model = ArmHullBounds(shapes)
    for _ in range(8):
        poses = {link: pose() for link in shapes}
        entries, bounds = model.evaluate(poses)
        expected = [(link, *posed_hull(hull, poses[link] @ origin))
                    for link, parts in shapes.items() for hull, origin, _ in parts]
        for actual, scalar in zip(entries, expected):
            assert actual[0] == scalar[0] and actual[1] is scalar[1]
            np.testing.assert_array_equal(actual[2], scalar[2])
        np.testing.assert_array_equal(bounds, [entry[3] for entry in expected])
