import numpy as np
from scipy.spatial.transform import Rotation

from litearm_migration.kinematics import LiteArmKinematics
from litearm_migration.native_ik import POSITION_THRESHOLD_M, ROTATION_THRESHOLD_RAD
from litearm_migration.runtime_assets import URDF
from litearm_migration.wrist_reach import WristReach, possible_endpoint_pairs


def excludes(reach, poses):
    return reach.excludes_batch(poses, position_tolerance_m=POSITION_THRESHOLD_M,
                                rotation_tolerance_rad=ROTATION_THRESHOLD_RAD)


def test_actual_fk_never_outside_wrist_bound():
    arm = LiteArmKinematics(URDF)
    reach = WristReach.from_chain(arm.chain)
    rows = np.random.default_rng(42).uniform(arm.lower, arm.upper, (256, 7))
    poses = np.stack([arm.fk(row) for row in rows])
    assert np.all(reach.clearance_m(poses) >= -1e-10)


def test_full_batch_only_and_rotation_tolerance():
    reach = WristReach(np.zeros(3), np.array([0., 0., -.08]), .64)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[0, 0, 3] = .80
    poses[1, :3, :3] = Rotation.from_euler('y', np.pi / 2.).as_matrix()
    poses[1, 0, 3] = .64 + .08 + .003
    assert excludes(reach, poses[:1])
    assert not excludes(reach, poses)
    poses[1, 0, 3] += .001
    assert excludes(reach, poses)
    poses[1, 0, 3] = np.nan
    assert not excludes(reach, poses)


def test_requires_both_endpoints_before_score_truncation():
    arm = LiteArmKinematics(URDF)
    pose = arm.fk((arm.lower + arm.upper) / 2.)
    impossible = pose.copy()
    impossible[:3, 3] += [3., 0., 0.]
    assert possible_endpoint_pairs([impossible, pose], .01).tolist() == [False, True]
    assert possible_endpoint_pairs([pose], 3.).tolist() == [False]
