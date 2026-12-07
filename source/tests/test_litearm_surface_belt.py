import xml.etree.ElementTree as ET

import numpy as np

from litearm_migration.assets import build_scene, frames, transform
from litearm_migration.surface_belt import split_surface


def test_surface_is_split_without_duplicate_collider_or_scene_geometry_change(tmp_path):
    root, _, _ = build_scene(tmp_path)
    before = ET.tostring(root)
    path = tmp_path/'physical.urdf'
    spec = split_surface(root, path)
    assert before == ET.tostring(root)
    physical = ET.parse(path).getroot()
    belt = physical.find('link[@name="placement_belt"]')
    assert not belt.findall('visual') and not belt.findall('collision')
    assert not belt.findall('inertial')
    assert spec['mass_kg'] == float(root.find('link[@name="placement_belt"]/inertial/mass').get('value'))
    for link in physical.findall('link'):
        if link.get('name') != 'placement_belt':
            assert ET.tostring(link) == ET.tostring(root.find(f'link[@name="{link.get("name")}"]'))
    visual = root.find('link[@name="placement_belt"]/visual')
    pose = frames(root)['placement_belt']@transform(visual.find('origin'))
    np.testing.assert_allclose(spec['position_m'], pose[:3, 3])
    np.testing.assert_array_equal(spec['dimensions_m'], [1.2, .3, .01])
