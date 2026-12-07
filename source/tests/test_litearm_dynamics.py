import xml.etree.ElementTree as ET

import numpy as np
import pytest

from litearm_migration import dynamics
from litearm_migration.assets import prepare, JOINT_NAMES, frames, acceleration_limits


@pytest.fixture
def assembly(tmp_path, monkeypatch):
    result = prepare(tmp_path)
    monkeypatch.setattr(dynamics, 'OUTPUT', tmp_path)
    root = ET.parse(result['robot_urdf']).getroot()
    hand = {j.get('name'): 0. for j in root.findall('joint')
            if j.get('type') == 'revolute' and j.get('name') not in JOINT_NAMES}
    return root, hand


def test_seven_axis_limits_and_gravity(assembly):
    root, hand = assembly
    transform = np.eye(4)
    transform[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    params = dynamics.parameters(hand, transform)
    assert params['joint_names'] == list(JOINT_NAMES)
    for key, attribute in [('effort_limits_nm', 'effort'), ('velocity_limits_rad_s', 'velocity'),
                           ('joint_acceleration_limits_rad_s2', 'acceleration')]:
        expected = [float(root.find(f'joint[@name="{n}"]/limit').get(attribute)) for n in JOINT_NAMES]
        assert params[key] == expected
    assert params['joint_acceleration_limits_rad_s2'] == [5.] * 7
    assert params['armature_kg_m2'] == [0.] * 7
    np.testing.assert_allclose(params['gravity_base_m_s2'], [0, -9.81, 0])


def test_body_alias_preserves_geometry_and_fk(assembly):
    original, _ = assembly
    adapted = ET.parse(dynamics.dynamics_urdf()).getroot()
    assert not ({n.get('name') for n in adapted.findall('link')} &
                {n.get('name') for n in adapted.findall('joint')})
    q = dict(zip(JOINT_NAMES, [.1, -.4, .2, -1., .1, .3, -.2]))
    np.testing.assert_allclose(frames(original, q)['graspgen_base'],
                               frames(adapted, q)['graspgen_base'], atol=1e-12)
    for old, new in zip(original.findall('link'), adapted.findall('link')):
        for tag in ('inertial', 'visual', 'collision'):
            assert [ET.tostring(e) for e in old.findall(tag)] == [ET.tostring(e) for e in new.findall(tag)]


def test_acceleration_parameter_follows_urdf_not_a_literal(assembly):
    root, hand = assembly
    root.find('joint[@name="joint3"]/limit').set('acceleration', '7.5')
    ET.ElementTree(root).write(dynamics.OUTPUT/'litearm_robotiq.urdf')
    expected = [5., 5., 7.5, 5., 5., 5., 5.]
    assert acceleration_limits(root) == expected
    assert dynamics.parameters(hand)['joint_acceleration_limits_rad_s2'] == expected


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf'])
def test_reject_invalid_acceleration_extension(assembly, value):
    root, _ = assembly
    root.find('joint[@name="joint1"]/limit').set('acceleration', value)
    with pytest.raises(ValueError, match='acceleration'):
        acceleration_limits(root)


def test_reject_missing_hand_and_invalid_rotation(assembly):
    _, hand = assembly
    with pytest.raises(ValueError, match='hand joints'):
        dynamics.parameters({})
    with pytest.raises(ValueError, match='rotation'):
        dynamics.parameters(hand, np.zeros((4, 4)))
