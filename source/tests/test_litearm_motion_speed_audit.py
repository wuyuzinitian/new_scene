import numpy as np

from litearm_migration.motion_speed_audit import speed_duty, tcp_positions, acceleration_duty
from litearm_migration.kinematics import LiteArmKinematics
from litearm_migration.runtime_assets import URDF


def test_speed_duty_counts_threshold_crossings_and_union():
    result = speed_duty(np.array([[0., 5.]]), np.array([[5., 0.]]),
                        np.array([1.]), np.array([5., 5.]), .99)
    np.testing.assert_allclose(result['per_joint'], [.01, .01], atol=1e-12)
    assert np.isclose(result['any_joint'], .02)


def test_speed_duty_uses_duration_not_number_of_samples():
    result = speed_duty(np.array([[5.], [0.]]), np.array([[5.], [0.]]),
                        np.array([1., 3.]), np.array([5.]))
    assert result['any_joint'] == .25


def test_speed_duty_does_not_count_sign_reversal_as_full_saturation():
    result = speed_duty(np.array([[-5.]]), np.array([[5.]]), np.array([1.]), np.array([5.]))
    assert np.isclose(result['any_joint'], .01)


def test_vectorized_tcp_matches_individual_urdf_fk():
    model = LiteArmKinematics(URDF)
    rows = np.random.default_rng(4).uniform(model.lower, model.upper, (12, 7))
    expected = np.asarray([model.fk(row)[:3, 3] for row in rows])
    np.testing.assert_allclose(tcp_positions(model, rows), expected, atol=1e-12)


def test_acceleration_duty_includes_braking_and_uses_time_weights():
    result = acceleration_duty([[0.], [1.], [1.]], [[1.], [0.], [1.]],
                               [.1, .1, .8], [10.])
    assert np.isclose(result['any_joint'], .2)
    np.testing.assert_allclose(result['per_joint'], [.2])
    np.testing.assert_allclose(result['peak_rad_s2'], [10.])


def test_acceleration_duty_union_does_not_double_count_two_joints():
    result = acceleration_duty([[0., 0.]], [[1., -1.]], [.1], [10., 10.])
    assert result['any_joint'] == 1.
    assert result['per_joint'] == [1., 1.]


def test_constant_maximum_speed_is_not_maximum_acceleration():
    result = acceleration_duty([[5.]], [[5.]], [1.], [10.])
    assert result['any_joint'] == 0.
