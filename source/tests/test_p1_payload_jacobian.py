import numpy as np
from scipy.spatial.transform import Rotation

from p1_migration.reachability import ArmIK


def test_offset_jacobian_matches_finite_differences_with_a_rotated_payload():
    arm = ArmIK.__new__(ArmIK)
    transforms = np.repeat(np.eye(4)[None], 4, axis=0)
    transforms[:, :3, :3] = Rotation.from_rotvec(
        [[.2, .3, 0.], [-.1, 0., .2], [.2, 0., 0.], [0., .1, -.2]]).as_matrix()
    transforms[:, :3, 3] = [[.1, .2, .4], [.3, 0., .2], [0., 0., .2], [.2, .1, .1]]
    arm.chain = [(transforms[0], None, None), (transforms[1], 0, np.array([0., 0., 1.])),
                 (transforms[2], 1, np.array([0., 1., 0.]))]
    q = np.array([.5, -1.])
    linear, angular, rotation = arm.offset_jacobian(q, transforms[3])
    nominal = arm.fk(q) @ transforms[3]
    gradients = np.stack([(arm.fk(q + d) - arm.fk(q - d)) @ transforms[3] / 2e-6
                          for d in np.eye(2) * 1e-6])
    rotation_gradients = gradients[:, :3, :3] @ nominal[:3, :3].T
    np.testing.assert_allclose(linear, gradients[:, :3, 3].T, atol=1e-9)
    np.testing.assert_allclose(angular, rotation_gradients[:, (2, 0, 1), (1, 2, 0)].T, atol=1e-9)
    np.testing.assert_array_equal(rotation, nominal[:3, :3])
