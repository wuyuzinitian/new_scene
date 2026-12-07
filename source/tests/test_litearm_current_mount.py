import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np

from litearm_migration.assets import prepare
from litearm_migration.audit_current_mount import diagnostic_goals
from litearm_migration.scene import parcel_poses


def test_current_mount_targets_follow_scaled_geometry(tmp_path):
    manifest = prepare(tmp_path)
    assets = [SimpleNamespace(dimensions_m=(.12, .10, .08)) for _ in range(8)]
    poses = parcel_poses(assets, manifest['scene_urdf'])
    observation = dict(parcel_positions=[p for p, q in poses],
        parcel_quaternions_wxyz=[q for p, q in poses],
        parcel_dimensions_m=[a.dimensions_m for a in assets])
    goals, labels = diagnostic_goals(observation, ET.parse(manifest['scene_urdf']).getroot())
    assert goals.shape == (120, 4, 4)
    assert len(labels) == 120
    np.testing.assert_allclose(np.linalg.norm(goals[1, :3, 3] - goals[0, :3, 3]), .12)
    np.testing.assert_allclose(np.linalg.norm(goals[2, :3, 3] - goals[0, :3, 3]), .10)
    release = [row['tcp_world_m'] for row in labels if row['stage'] == 'release']
    assert len(release) == 24
    assert all(.6 < p[2] < .9 for p in release)
