import numpy as np

from p1_migration.contact_probe import (
    EMPTY_FINGER_CONTACT_N, LOW_LIFT_SLIP_M, PREGRASP_SETTLE_ENTRY_RAD,
    PREGRASP_TRACKING_RAD,
    can_realign_approach, in_feed_recovery_band, low_lift_slip_confirmed, low_slip_streak,
    approach_realign_contact_exceeded, may_settle_pregrasp, unexpected_grip_links,
)
from p1_migration.candidate_probe import distinct_from_failed_pose
from p1_migration.online_loop import can_retry_grip


def test_slip_recovery_requires_a_low_release_over_the_original_feed_zone():
    original = np.array([1.30, .15, .06])
    half = np.array([1.5, .5, .01])
    center = np.zeros(3)
    axes = np.eye(3)
    assert in_feed_recovery_band(original + [0., 0., .06], original, center, axes, half, .09)
    assert not in_feed_recovery_band(original + [0., 0., .10], original, center, axes, half, .09)
    assert not in_feed_recovery_band(original + [0., .046, .02], original, center, axes, half, .09)
    near_edge = original + [.14, 0., 0.]
    assert not in_feed_recovery_band(near_edge, near_edge, center, axes, half, .09)


def test_empty_grasp_recovery_can_reobserve_a_parcel_pushed_back_on_the_belt():
    original = np.array([1.34, .12, .06])
    current = original + [-.079, -.029, 0.]
    belt = (np.zeros(3), np.eye(3), np.array([1.5, .5, .01]), .10)
    assert not in_feed_recovery_band(current, original, *belt)
    assert in_feed_recovery_band(current, original, *belt, max_planar_drift_m=.100)
    assert not in_feed_recovery_band(original + [.085, 0., 0.], original, *belt, max_planar_drift_m=.100)


def test_low_slip_streak_needs_sustained_drift_and_a_recoverable_pose():
    above = LOW_LIFT_SLIP_M + .001
    count = low_slip_streak(0, above, recoverable=True)
    assert count == 1
    assert low_slip_streak(count, LOW_LIFT_SLIP_M, recoverable=True) == 0
    assert low_slip_streak(count, above, recoverable=False) == 0
    for _ in range(2):
        count = low_slip_streak(count, above, recoverable=True)
    assert count == 3


def test_fast_lift_slip_stops_earlier_but_does_not_react_to_a_single_sample():
    dt = 1 / 120
    assert not low_lift_slip_confirmed(1, dt, .016, .010)
    assert low_lift_slip_confirmed(2, dt, .016, .011)
    assert not low_lift_slip_confirmed(2, dt, .016, .015)
    assert low_lift_slip_confirmed(3, dt, .016, .015)


def test_pregrasp_settle_checks_position_and_speed():
    small = PREGRASP_TRACKING_RAD + .005
    assert may_settle_pregrasp('to_pregrasp', small)
    assert not may_settle_pregrasp('to_pregrasp', PREGRASP_TRACKING_RAD)
    assert not may_settle_pregrasp('to_pregrasp', PREGRASP_SETTLE_ENTRY_RAD + .001)
    assert not may_settle_pregrasp('approach', small)
    assert may_settle_pregrasp('to_pregrasp', .031, .58)
    assert not may_settle_pregrasp('to_pregrasp', .031, .19)


def test_approach_realign_retains_its_contact_guard():
    finger = 'rq_left_inner_finger'
    assert not approach_realign_contact_exceeded([finger], [EMPTY_FINGER_CONTACT_N])
    assert approach_realign_contact_exceeded([finger], [EMPTY_FINGER_CONTACT_N + .01])
    assert approach_realign_contact_exceeded(['link_4'], [5.01])


def test_inner_knuckle_contact_is_ignored_while_lifting_or_transporting():
    finger, knuckle, arm = 'rq_left_inner_finger', 'rq_left_inner_knuckle', 'link_4'
    assert unexpected_grip_links([finger, knuckle, arm], [100., 65., 0.]) == [knuckle]
    assert not unexpected_grip_links([finger, knuckle, arm], [100., 65., 0.], lifting=True)
    assert unexpected_grip_links([finger, knuckle, arm], [100., 65., 9.], lifting=True) == [arm]
    assert unexpected_grip_links([finger, knuckle, arm], [100., 65., 9.], transporting=True) == [arm]


def test_retry_excludes_same_approach_with_opposite_equivalent_jaws():
    failed = np.eye(4)
    swapped_jaws = np.diag([-1., -1., 1., 1.])
    nearby = failed.copy()
    nearby[0, 3] = .026
    different_approach = np.diag([1., -1., -1., 1.])
    keep = distinct_from_failed_pose(np.array([failed, swapped_jaws, nearby, different_approach]), failed)
    np.testing.assert_array_equal(keep, [False, False, True, True])


def test_second_recovery_excludes_both_failed_grasp_poses():
    first = np.eye(4)
    second = first.copy()
    second[0, 3] = .07
    third = first.copy()
    third[0, 3] = .14
    np.testing.assert_array_equal(
        distinct_from_failed_pose(np.array([first, second, third]), [first, second]),
        [False, False, True],
    )


def test_only_consecutive_verified_low_lift_recoveries_get_a_second_retry():
    recovered = 'low_lift_slip_recovered'
    attempt = {'trigger': recovered}
    assert can_retry_grip(recovered, [])
    assert can_retry_grip(recovered, [attempt])
    assert not can_retry_grip(recovered, [attempt, attempt])
    assert not can_retry_grip(recovered, [{'trigger': 'empty_grip_recovered'}])
    assert not can_retry_grip('transport_interrupted', [attempt])


def test_approach_realign_requires_both_routes_to_clear_and_only_small_target_mismatch():
    start, nominal, goal = np.array([[.002, 0.], [0., 0.], [0., .1]])
    rejection = {'self_unresolved': [], 'world_unresolved': [{'pair': ['pad', 'observed_target_core']}]}
    calls = []

    def clear(samples):
        calls.append((samples[0].tolist(), samples[-1].tolist()))
        return None

    assert can_realign_approach(start, nominal, goal, rejection, clear)
    assert calls == [([0., 0.], [0., .1]), ([.002, 0.], [0., 0.])]
    assert not can_realign_approach(start * 6, nominal, goal, rejection, clear)
    assert not can_realign_approach(start, nominal, goal, rejection, lambda samples: rejection
                                   if np.array_equal(samples[0], start) else None)
    rejection['world_unresolved'][0]['pair'][1] = 'fixture'
    assert not can_realign_approach(start, nominal, goal, rejection, clear)


def test_recovery_self_filter_uses_measured_arm_and_jaw_angles():
    from p1_migration.rgbd import self_filter_request

    class Geometry:
        urdf_sha256 = 'fixture'

        def boxes(self, measured):
            assert measured == {'joint_1': .25, 'rq_finger_joint': .125}
            return [{'name': 'robot_self_link_1'}]

    request = self_filter_request(Geometry(), ['joint_1', 'rq_finger_joint'], [.25, .125])
    assert request['robot_exclusion_boxes_robot_m'] == [{'name': 'robot_self_link_1'}]
    assert request['robot_self_filter_urdf_sha256'] == 'fixture'

