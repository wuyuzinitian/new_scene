import numpy as np

from p1_migration.contact_probe import allocate_effort


def test_effort_saturation_preserves_free_joint_acceleration():
    mass = np.array([[4., 2.], [2., 3.]])
    desired = np.array([12., 6.])
    applied = allocate_effort(mass, desired, np.array([8., 8.]))
    np.testing.assert_allclose(applied, [8., 4.])
    np.testing.assert_allclose(np.linalg.solve(mass, applied - desired), [-1., 0.])


def test_effort_saturation_respects_both_signed_limits():
    mass = np.array([[4., 2.], [2., 3.]])
    applied = allocate_effort(mass, np.array([12., -10.]), np.array([8., 4.]))
    np.testing.assert_allclose(applied, [8., -4.])
