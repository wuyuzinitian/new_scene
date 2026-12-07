import numpy as np

from p1_migration.contact_probe import (
    finger_setpoint, grip_window_converging, grip_window_ready,
    needs_progressive_grip, needs_ramped_release, pad_force_components,
    progressive_grip_target, release_in_belt, weak_at_closed_stop,
)


def test_finger_setpoint_uses_the_same_rate_in_both_directions():
    assert finger_setpoint(0., .7, .05) == .10
    assert finger_setpoint(.7, 0., .40) == 0.
    assert finger_setpoint(.1, .7, .40) == .7


def test_grip_window_tolerates_a_single_dropout_without_accepting_a_drifting_grip():
    forces = np.full((9, 2, 3), 30.)
    forces[5, 0] = 0.
    apertures = [.25, .251, .249, .25, .254, .25, .25, .248, .25]
    assert grip_window_ready(forces, apertures)
    assert not grip_window_ready(forces, np.linspace(.25, .257, 9))


def test_grip_window_rejects_stale_or_repeatedly_missing_contact():
    forces = np.full((9, 2, 3), 30.)
    apertures = [.25, .25, .249, .25, .25, .254, .25, .248, .25]
    forces[-1, 1] = 0.
    assert not grip_window_ready(forces, apertures)
    forces[-1, 1] = 30.
    forces[-2:-4:-1, 0] = 0.
    assert not grip_window_ready(forces, apertures)


def test_grip_timeout_extension_needs_continuous_bilateral_contact_and_convergence():
    forces = np.full((9, 2, 3), 30.)
    apertures = [.2616, .2576, .2541, .2517, .2503, .2486, .2470, .2458, .2444]
    assert not grip_window_ready(forces, apertures)
    assert grip_window_converging(forces, apertures)
    assert not grip_window_converging(forces, apertures[::-1])
    forces[-1, 1] = 0.
    assert not grip_window_converging(forces, apertures)


def test_small_rebound_only_extends_the_bilateral_closing_window():
    aperture = [.27189, .27073, .26634, .26563, .26454, .26324, .26583, .25977, .25851]
    forces = np.repeat([[[96., 0., 0.], [-89., 0., 0.]]], len(aperture), axis=0)
    assert grip_window_converging(forces, aperture)
    assert not grip_window_ready(forces, aperture)
    forces[-1, 1] = 0.
    assert not grip_window_converging(forces, aperture)


def test_weak_contacts_at_full_closure_trigger_recovery_not_lift():
    forces = np.repeat([[[1., 0., 0.], [-3., 0., 0.]]], 9, axis=0)
    aperture = np.full(9, .696)
    assert weak_at_closed_stop(forces, aperture)
    assert not grip_window_ready(forces, aperture)
    assert not weak_at_closed_stop(forces, np.full(9, .4))
    assert not weak_at_closed_stop(forces * 10, aperture)


def test_progressive_grip_limits_position_lead_and_keeps_mechanical_stop():
    np.testing.assert_allclose([progressive_grip_target(angle) for angle in (0., .05, .30, .65)],
                               [.10, .15, .40, .70])


def test_progressive_grip_is_automatic_for_low_pad_coverage():
    assert needs_progressive_grip({'estimated_pad_coverage': .494})
    assert needs_progressive_grip({'estimated_pad_coverage': .722})
    assert needs_progressive_grip({'core_opening_fallback': True, 'estimated_pad_coverage': .9})
    assert not needs_progressive_grip({'estimated_pad_coverage': .8})
    assert not needs_progressive_grip({'rank': 180})


def test_release_checks_belt_bounds_drop_and_open_jaws_without_a_speed_gate():
    half = np.array([1.2, .3])
    local = np.array([.02, .11, .05])
    assert release_in_belt(local, half, .08, True)
    assert release_in_belt(local + [.20, 0., 0.], half, .08, True)
    assert not release_in_belt(local + [0., .3, 0.], half, .08, True)
    assert not release_in_belt(local, half, .08, False)
    assert not release_in_belt(local, half, .005, True)


def test_ramped_release_responds_to_asymmetry_not_high_force_alone():
    assert needs_ramped_release(np.array([81.5, 60.5])) is True
    assert needs_ramped_release([60.5, 81.5])
    assert not needs_ramped_release([113.6, 92.7])
    assert not needs_ramped_release([24.3, 20.6])
    assert not needs_ramped_release(None)


def test_pad_force_components_keep_opposite_axial_signs_and_tangent_magnitude():
    result = pad_force_components(np.array([[[10., 3., 4.], [-7., 0., 2.]]]), np.array([1., 0., 0.]))
    assert result == dict(signed_axial_n=[10., -7.], tangential_n=[5., 2.])
