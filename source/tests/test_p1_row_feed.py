from math import isclose

import numpy as np

from p1_migration.online_loop import feed_motion_boundary
from p1_migration.row_feed import FeedMotionWindow, RowFeed


def test_row_feed_counts_only_authorized_physics_steps_and_completes_after_settle():
    commands = []
    move = RowFeed(.01, .04, commands.append)
    move.step(False)
    assert not commands
    move.step(True)
    assert move.ticks == 0 and commands == [.16]
    move.step(False)
    assert move.ticks == 1 and commands[-1] == 0.
    move.step(False)
    assert move.ticks == 1
    move.step(True)
    assert move.ticks == 1
    for _ in range(move.drive_ticks - 1):
        move.step(True)
    assert commands[-1] == 0. and not move.done
    for _ in range(move.total_ticks - move.drive_ticks):
        move.step(True)
    assert move.done


def test_paused_row_feed_resumes_without_counting_unscheduled_steps():
    commands = []
    move = RowFeed(.01, .04, commands.append)
    move.step(True)
    move.step(True)
    move.pause()
    assert commands[-1] == 0.
    move.step(True)
    assert commands[-1] == .16 and move.ticks == 1


def test_measured_settle_requires_a_sustained_stationary_window_and_never_times_out_as_ready():
    move = RowFeed(.01, .04, lambda _: None, event_settle=True)
    move.step(True)
    for _ in range(move.drive_ticks):
        move.step(True, stationary=True)
    assert not move.settled
    for _ in range(7):
        move.step(True, stationary=True)
    move.step(True)
    for _ in range(4):
        move.step(True, stationary=True)
    assert not move.done
    move.step(True, stationary=True)
    assert move.done and move.settled

    move = RowFeed(.01, .04, lambda _: None, event_settle=True)
    move.step(True)
    for _ in range(move.total_ticks):
        move.step(True)
    assert move.done and not move.settled


def test_row_feed_brakes_without_changing_commanded_travel():
    plain = RowFeed(.01, .23, lambda _: None)
    ramp = RowFeed(.01, .23, lambda _: None, ramp_s=.20)
    ramp.step(True)
    speeds = []
    for _ in range(ramp.drive_ticks):
        speeds.append(ramp.current_speed)
        ramp.step(True)
    assert ramp.current_speed == 0.
    assert isclose(sum(speeds), plain.speed * plain.drive_ticks)
    assert all(a > b > 0. for a, b in zip(speeds[-20:], speeds[-19:]))


def test_feed_boundary_includes_physical_belt_and_visible_workspace():
    feed = dict(robot_axes_world=np.eye(3), robot_base_m=[1., 0., 0.],
                feed_center_m=[3., 0., 0.], feed_dimensions_m=[2., 1., .02],
                feed_axes_world=[[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    normal = np.array([1., 0., 0.])
    assert isclose(feed_motion_boundary(feed, normal, 2.2), 2.525)
    assert isclose(feed_motion_boundary(feed, normal, 2.7), 2.725)


def test_smooth_brake_keeps_travel_and_reduces_last_speed_jump():
    profiles = []
    for smooth in (False, True):
        row = RowFeed(1 / 120, .23, lambda _: None, ramp_s=.20, smooth_brake=smooth)
        row.step(True)
        speeds = []
        for _ in range(row.drive_ticks):
            speeds.append(row.current_speed)
            row.step(True)
        profiles.append(speeds)
        assert row.current_speed == 0.
    assert len(profiles[0]) == len(profiles[1])
    assert isclose(sum(profiles[0]), sum(profiles[1]))
    assert profiles[1][-1] < profiles[0][-1]


def test_forward_feed_compensation_changes_only_positive_travel():
    slow = RowFeed(.01, .23, lambda _: None, ramp_s=.20, forward_compensation_s=.13)
    normal = RowFeed(.01, .23, lambda _: None, ramp_s=.20, forward_compensation_s=.03)
    assert slow.drive_ticks - normal.drive_ticks == 10
    reverse = [RowFeed(.01, -.23, lambda _: None, forward_compensation_s=s).drive_ticks
               for s in (.13, .03)]
    assert reverse[0] == reverse[1]
    stationary = RowFeed(.01, 0., lambda _: None)
    assert stationary.drive_ticks == 0


def test_window_separates_bounded_rocking_from_translation_and_rotation_drift():
    for sweep, expected in ((.001, True), (.006, False), (.001, False)):
        window = FeedMotionWindow(.01, [.10])
        for phase in np.linspace(0., 1., 21):
            angle = .04 * phase if not expected and sweep == .001 else .004 * np.sin(phase * 9.)
            sign = -1. if phase > .5 else 1.
            window.observe([[sweep * phase, 0., 0.]],
                           [[sign * np.cos(angle / 2), sign * np.sin(angle / 2), 0., 0.]])
        assert window.bounded() is expected


def test_window_bounds_pose_pairs_without_doubling_single_axis_rocking():
    window = FeedMotionWindow(.01, [.10])
    for fraction in np.linspace(0., 1., 21):
        angle = .025 * fraction
        window.observe([[.001 * fraction, 0., 0.]], [[np.cos(angle / 2), np.sin(angle / 2), 0., 0.]])
    np.testing.assert_allclose(window.bound_m(), [.001 + .20 * np.sin(.025 / 2)])
    assert window.bounded()


def test_partial_window_reports_frame_drift_without_allowing_early_index():
    window = FeedMotionWindow(.01, [.10], window_s=.25)
    window.observe([[0., 0., 0.]], [[1., 0., 0., 0.]])
    window.observe([[.005, 0., 0.]], [[1., 0., 0., 0.]])
    assert not window.bounded()
    np.testing.assert_allclose(window.bound_m(require_full=False), [.005])
