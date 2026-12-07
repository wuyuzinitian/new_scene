import numpy as np
import pytest

from p1_migration.phase_clock import EffortPhaseClock
from p1_migration.motion_limits import ARM_ACCELERATION_RAD_S2, quintic_motion_ticks


def test_grip_slip_requests_slower_motion_without_effort_saturation():
    clock = EffortPhaseClock(1 / 120, 120)
    caps = np.full(2, 100.)
    for _ in range(10):
        clock.observe(np.zeros(2), caps, np.zeros(2), grip_slip_m=.003)
    clock.observe(np.zeros(2), caps, np.zeros(2), grip_slip_m=.003)
    assert clock.requested_rate == 1.
    for _ in range(100):
        clock.observe(np.zeros(2), caps, np.zeros(2), grip_slip_m=.018)
    assert clock.requested_rate == pytest.approx(.5)


def test_rising_slip_warns_before_displacement_threshold_but_steady_slip_does_not():
    clock = EffortPhaseClock(1 / 120, 120, initial_slip_m=.006)
    zeros = np.zeros(2)
    caps = np.full(2, 100.)
    clock.observe(zeros, caps, zeros, grip_slip_m=.006)
    assert clock.grip_warning_at_s is None
    clock.observe(zeros, caps, zeros, grip_slip_m=.0075)
    assert clock.requested_rate < 1.
    assert clock.grip_warning_at_s == 0.


def test_next_loaded_segment_inherits_the_grip_slip_rate():
    clock = EffortPhaseClock(1 / 120, 120, initial_slip_m=.018)
    assert clock.rate == pytest.approx(.5)
    assert clock.minimum_rate == pytest.approx(.5)


def test_sustained_one_sided_pad_unloading_slows_before_slip():
    clock = EffortPhaseClock(1 / 120, 120, initial_pad_forces_n=[60., 40.])
    zeros = np.zeros(2)
    caps = np.full(2, 100.)
    clock.observe(zeros, caps, zeros, pad_forces_n=[60., 0.])
    assert clock.requested_rate == 1.
    for _ in range(4):
        clock.observe(zeros, caps, zeros, pad_forces_n=[60., 0.])
    assert clock.requested_rate < 1.
    assert clock.pad_warning_at_s is not None
    assert clock.grip_warning_at_s is None
    for _ in range(7):
        clock.observe(zeros, caps, zeros, pad_forces_n=[60., 40.])
    assert clock.requested_rate == 1.


def test_only_a_saturated_joint_correcting_its_own_error_slows_progress():
    clock = EffortPhaseClock(1 / 120, 120)
    caps = np.array([100., 100.])
    clock.observe(np.array([100., 10.]), caps, np.array([-.002, -.06]))
    assert clock.requested_rate == 1.
    clock.observe(np.array([100., 10.]), caps, np.array([.06, 0.]))
    assert clock.requested_rate == 1.
    clock.observe(np.array([100., 10.]), caps, np.array([-.06, 0.]))
    assert clock.requested_rate == .25
    clock.observe(np.array([92., 10.]), caps, np.array([-.06, 0.]))
    assert clock.requested_rate == 1.


def test_adaptive_lift_retains_acceleration_bound_and_finishes_exactly():
    clock = EffortPhaseClock(1 / 120, 120)
    displacement = np.array([-.45, .60])

    def sample(u):
        return (displacement * u**3 * (10 - 15 * u + 6 * u**2),
                displacement * 30 * u**2 * (1 - u)**2,
                displacement * 60 * u * (1 - u) * (1 - 2 * u))

    for i in range(480):
        position, velocity, acceleration = clock.step(sample)
        assert np.max(np.abs(acceleration)) <= ARM_ACCELERATION_RAD_S2 + 1e-9
        clock.observe(np.array([100., 0.]), np.array([100., 100.]),
                      np.array([-.07 if 25 < i < 50 else 0., 0.]))
        if clock.time == clock.nominal_s:
            break
    assert clock.time == clock.nominal_s
    assert clock.minimum_rate < 1.
    assert np.allclose(position, displacement)
    assert np.allclose(velocity, 0.)


def test_quintic_ticks_use_acceleration_for_short_motion_and_keep_velocity_limit():
    dt = .001
    assert quintic_motion_ticks(.1, dt) * dt >= np.sqrt(5.774 * .1 / ARM_ACCELERATION_RAD_S2)
    assert quintic_motion_ticks(4., dt) * dt >= 1.875 * 4. / 5.


def test_loaded_clock_responds_before_saturation_only_if_already_lagging():
    clock = EffortPhaseClock(1 / 120, 120, effort_warning_ratio=.90)
    effort, caps = np.array([92., 10.]), np.array([100., 100.])
    clock.observe(effort, caps, np.array([-.005, 0.]))
    assert clock.requested_rate == 1.
    clock.observe(effort, caps, np.array([-.03, 0.]))
    assert clock.requested_rate == pytest.approx(.6)


def test_terminal_brake_leaves_the_early_path_fast_and_preserves_the_endpoint():
    clock = EffortPhaseClock(.01, 100, terminal_brake=True)
    def sample(u):
        return (np.array([.5 * u**3 * (10. - 15.*u + 6.*u*u)]),
                np.array([15. * u*u * (1.-u)**2]),
                np.array([30. * u * (1.-u) * (1.-2.*u)]))

    for _ in range(70):
        clock.step(sample)
    assert clock.minimum_rate == 1.
    for _ in range(100):
        position, velocity, acceleration = clock.step(sample)
        assert np.max(np.abs(acceleration)) <= ARM_ACCELERATION_RAD_S2 + 1e-9
        if clock.time == clock.nominal_s:
            break
    assert clock.minimum_rate == pytest.approx(.45)
    np.testing.assert_allclose(position, [.5])
    np.testing.assert_allclose(velocity, [0.])


def test_effort_duration_stretches_blend_without_changing_geometry():
    from p1_migration.transport_blend import make_blend

    points = [[0., 0.], [.2, .1], [.5, -.1]]
    bounds = np.tile([-1., 1.], (2, 1))
    ticks, _, native = make_blend(points, .01, bounds)
    slow_ticks, _, slow = make_blend(points, .01, bounds, minimum_s=2.)
    assert slow_ticks == 200 and ticks < slow_ticks
    u = np.linspace(0., 1., 101)
    for power, (base, stretched) in enumerate(zip(native(u), slow(u))):
        np.testing.assert_allclose(stretched, base * (ticks / slow_ticks)**power, atol=1e-12)
