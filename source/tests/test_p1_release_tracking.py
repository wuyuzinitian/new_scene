import numpy as np

from p1_migration.contact_probe import release_hold_clear, release_inset_shift, release_tracking_targets, release_wrist_targets
from p1_migration.transport_probe import LOADED_RELEASE_SAG_RAD, WAYPOINT_WRIST_DRIFT_RAD, release_tracking_conflict


def test_release_tracking_trim_counters_combined_drift_inside_limits():
    planned = np.zeros(6)
    actual = np.array([0., 0., -.004, .04, -.03, .01])
    limits = np.tile([-.026, .026], (6, 1))
    candidates = list(release_tracking_targets(planned, actual, limits))
    assert len(candidates) == 2
    np.testing.assert_allclose(candidates[0] + actual, .5 * actual)
    np.testing.assert_allclose(candidates[1] + actual, .75 * actual)


def test_release_tracking_screens_both_disturbance_signs_without_widening_limits():
    samples = []

    class Planner:
        def screen(self, q, *, aperture, self_only):
            assert self_only and aperture == .2
            samples.append(q)
            conflict = [dict(pair=['link_2', 'link_4'])] if q[3] < 0. else []
            return dict(self_unresolved=conflict)

    limits = np.array([[-.04] * 6, [.04] * 6])
    pair = release_tracking_conflict(Planner(), np.zeros(6), .2, limits)
    assert pair == ['link_2', 'link_4']
    np.testing.assert_allclose(samples[0], -samples[1])
    assert samples[0][3] == .04


def test_release_inset_corrects_edge_error_without_authorizing_large_shift():
    belt = np.array([2.4, .6, .02])
    half = np.array([.06, .067, .037])
    np.testing.assert_allclose(release_inset_shift([.39, -.215, .13], half, belt), [0., .005])
    assert release_inset_shift([.39, -.24, .13], half, belt) is None


def test_transport_waypoint_checks_observed_opposing_wrist_drift_with_payload():
    calls = []
    payload = object()

    class Checker:
        def screen(self, q, *, aperture, payload, first_conflict):
            assert first_conflict
            calls.append(q)
            issue = [dict(pair=['link_2', 'link_4'])] if q[3] < -.075 and q[5] > .070 else []
            return dict(self_unresolved=issue, world_unresolved=[])

    limits = np.repeat([[-1.], [1.]], 6, axis=1)
    assert release_tracking_conflict(Checker(), np.zeros(6), .2, limits, payload=payload) is None
    assert release_tracking_conflict(Checker(), np.zeros(6), .2, limits, payload=payload,
                                     offset=WAYPOINT_WRIST_DRIFT_RAD) == ['link_2', 'link_4']
    np.testing.assert_array_equal(calls[-1], WAYPOINT_WRIST_DRIFT_RAD)


def test_release_rejects_open_hold_that_drifts_into_self_collision():
    class Checker:
        def screen(self, q, *, self_only, first_conflict):
            assert self_only and first_conflict
            return dict(self_unresolved=['link_2 vs link_4'] if q[3] > .010 else [])

    joints = np.zeros(6)
    limits = np.tile([-1., 1.], (6, 1))
    assert not release_hold_clear(Checker(), joints, limits)
    joints[3] = -.03
    assert release_hold_clear(Checker(), joints, limits)


def test_loaded_release_samples_combined_shoulder_and_wrist_error():
    calls = []

    class Checker:
        def screen(self, q, *, aperture, payload, first_conflict):
            calls.append(q)
            issues = [dict(pair=['payload', 'placement_rail'])] if q[1] > .02 and q[5] < -.04 else []
            return dict(self_unresolved=[], world_unresolved=issues)

    limits = np.repeat([[-1.], [1.]], 6, axis=1)
    pair = release_tracking_conflict(Checker(), np.zeros(6), .2, limits, payload=object())
    assert pair == ['payload', 'placement_rail']
    assert len(calls) == 3
    np.testing.assert_array_equal(calls[-1], LOADED_RELEASE_SAG_RAD)


def test_release_compensation_opposes_measured_wrist_bias_only():
    planned = np.zeros(6)
    actual = np.full(6, .06)
    limits = np.tile([-.04, .04], (6, 1))
    targets = list(release_wrist_targets(planned, actual, limits))
    np.testing.assert_allclose([target[3] for target in targets], [-.03, -.015])
    assert all(np.count_nonzero(target) == 1 for target in targets)
