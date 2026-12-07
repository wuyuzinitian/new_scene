import xml.etree.ElementTree as ET
import numpy as np
import pytest
import zipfile
from litearm_migration.assets import (prepare, frames, ARM_SOURCE, TOOL_SOURCE, JOINT_NAMES)
from litearm_migration.kinematics import LiteArmKinematics


@pytest.fixture(scope='module')
def assets(tmp_path_factory):
    return prepare(tmp_path_factory.mktemp('litearm'))


def test_seven_axes_and_vendor_limits_preserved(assets):
    source = ET.parse(ARM_SOURCE).getroot()
    robot = ET.parse(assets['robot_urdf']).getroot()
    for name in JOINT_NAMES:
        a, b = [root.find(f'joint[@name="{name}"]') for root in (source, robot)]
        assert ET.tostring(a) == ET.tostring(b)
    assert [robot.find(f'joint[@name="joint{i}"]/axis').get('xyz') for i in (4, 6, 7)] == ['0 0 -1'] * 3


def test_user_simulation_velocity_override_preserves_efforts(assets):
    limits = [assets['urdf_limits'][name] for name in JOINT_NAMES]
    assert [row['velocity'] for row in limits] == [5.] * 7
    assert [row['effort'] for row in limits] == [97., 97., 27., 27., 12.5, 12.5, 12.5]
    assert 'simulation' in assets['limits_note']


def test_tool_transform_and_mimics_unchanged(assets):
    original = frames(ET.parse(TOOL_SOURCE).getroot())
    robot = ET.parse(assets['robot_urdf']).getroot()
    new = frames(robot)
    for link in ('graspgen_base', 'grasp_tcp', 'rq_left_inner_finger_pad', 'rq_right_inner_finger_pad'):
        np.testing.assert_allclose(np.linalg.inv(original['link6']) @ original[link],
            np.linalg.inv(new['ee_link']) @ new[link], atol=1e-12)
    assert len(robot.findall('joint/mimic')) == 5


def test_scene_only_removes_fixed_demo_parcels(assets):
    root = ET.parse(assets['scene_urdf']).getroot()
    assert root.find("link[@name='parcel_1']") is None
    assert set(assets['removed_fixed_demo_parcels']) == {'parcel_1', 'parcel_2'}
    poses = frames(root)
    assert {'conveyor_belt', 'placement_belt', 'guard_left', 'guard_right'} <= poses.keys()
    assert len(assets['static_cuboids']) > 20


def test_fk_ik_roundtrip(assets):
    robot = ET.parse(assets['robot_urdf']).getroot()
    solver = LiteArmKinematics(assets['robot_urdf'])
    rng = np.random.default_rng(17)
    for q in rng.uniform(solver.lower, solver.upper, (10, 7)):
        expected = frames(robot, dict(zip(JOINT_NAMES, q)))['graspgen_base']
        np.testing.assert_allclose(solver.fk(q), expected, atol=1e-12)
        solutions = solver.solve(expected, q + .005, seeds=1)
        assert solutions
        np.testing.assert_allclose(solver.fk(solutions[0]), expected, atol=.002)


def test_centered_parcel_usd_does_not_apply_source_center_twice(assets):
    from types import SimpleNamespace
    from litearm_migration.scene import parcel_poses
    a = SimpleNamespace(dimensions_m=(.15, .12, .08), mesh_center_m=(0., 0., 0.))
    b = SimpleNamespace(dimensions_m=a.dimensions_m, mesh_center_m=(.12, -.17, .04))
    assert parcel_poses([a], assets['scene_urdf']) == parcel_poses([b], assets['scene_urdf'])


def test_v2_reference_runtime_unchanged():
    from litearm_migration.v2_contract import verify
    assert verify()['unchanged']


def test_right_belt_moves_as_one_rigid_assembly(assets):
    from litearm_migration.assets import ROOT, PLACEMENT_OFFSET_M, SCENE_SCALE
    with zipfile.ZipFile(ROOT / 'urdf.zip') as archive:
        original = ET.fromstring(archive.read('urdf/conveyor_module.urdf'))
    shifted = ET.parse(assets['scene_urdf']).getroot()
    before, after = frames(original), frames(shifted)
    for name, pose in after.items():
        expected = before[name].copy()
        if name.startswith('placement_'):
            expected[:3, 3] += PLACEMENT_OFFSET_M
        expected[:3, 3] *= SCENE_SCALE
        np.testing.assert_allclose(pose, expected, atol=1e-9)
    for link in shifted.findall('link'):
        source = original.find(f'link[@name="{link.get("name")}"]')
        for tag in ('visual', 'collision'):
            for a, b in zip(source.findall(tag), link.findall(tag)):
                for old, new in zip(a.find('geometry'), b.find('geometry')):
                    for key, value in old.attrib.items():
                        np.testing.assert_allclose(np.fromstring(new.get(key), sep=' '),
                            np.fromstring(value, sep=' ') * SCENE_SCALE, atol=1e-10)


def test_requested_robot_mount_translation():
    from litearm_migration.scene import BASE_POSITION
    np.testing.assert_allclose(BASE_POSITION, [.57, -.56, 1.12])


def test_side_mount_matches_requested_column_and_face():
    from litearm_migration.scene import SUPPORT_CENTER_XY, SUPPORT_SIZE, world_from_base, support_cuboid
    np.testing.assert_allclose(SUPPORT_CENTER_XY, np.array([.72, -.50]) - [.15, .15])
    assert SUPPORT_SIZE[2] == .78 + .50
    pose = world_from_base()
    np.testing.assert_allclose(pose[:3, 2], [0., 1., 0.], atol=1e-12)
    assert np.isclose(pose[1, 3], SUPPORT_CENTER_XY[1] + SUPPORT_SIZE[1] / 2)
    assert np.isclose(support_cuboid()['position_m'][2] - SUPPORT_SIZE[2] / 2, 0.)
    assert np.isclose(SUPPORT_SIZE[2] - pose[2, 3], .16)
