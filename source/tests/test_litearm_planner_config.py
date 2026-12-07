import xml.etree.ElementTree as ET
import json
from pathlib import Path
import numpy as np
import pytest
import trimesh
import yaml

from litearm_migration.assets import ROOT, JOINT_NAMES, transform, frames
from litearm_migration.planner_config import build
from litearm_migration.scene import HOME


@pytest.fixture(scope='module')
def native_config(tmp_path_factory):
    path = build(tmp_path_factory.mktemp('litearm_planner'))
    config = yaml.safe_load(path.read_text())['robot_cfg']['kinematics']
    spheres = yaml.safe_load(Path(config['collision_spheres']).read_text())['collision_spheres']
    return config, spheres


def test_preserves_hand_cover_and_payload_slots(native_config):
    config, spheres = native_config
    source = yaml.safe_load((ROOT / 'isaaclab_pipeline/config/piper_grasp_convex_clipped_spheres.yml').read_text())['collision_spheres']
    for name, cells in source.items():
        if not name.startswith('link'):
            assert spheres[name] == cells
    assert config['extra_collision_spheres'] == {'graspgen_base': 128}
    assert sum(map(len, spheres.values())) + 127 < 1024
    assert config['cspace']['joint_names'] == list(JOINT_NAMES)


def test_wrist_pair_not_excluded_and_home_has_no_sphere_overlap(native_config):
    config, spheres = native_config
    assert 'joint7' not in config['self_collision_ignore']['joint5']
    assert 'joint5' not in config['self_collision_ignore']['joint7']
    pose = frames(ET.parse(config['urdf_path']).getroot(), dict(zip(JOINT_NAMES, HOME)))
    xyz, radii = [], []
    for name in ('joint5', 'joint7'):
        xyz.append(np.array([s['center'] for s in spheres[name]]) @ pose[name][:3, :3].T + pose[name][:3, 3])
        radii.append(np.array([s['radius'] for s in spheres[name]]))
    gap = np.linalg.norm(xyz[0][:, None] - xyz[1][None, :], axis=-1) - radii[0][:, None] - radii[1][None, :]
    assert gap.min() > 0.


def test_refined_spheres_cover_vertices_and_convex_samples(native_config):
    config, spheres = native_config
    root = ET.parse(config['urdf_path']).getroot()
    rng = np.random.default_rng(21)
    for name in ('base_link', 'joint2', 'joint5', 'joint7'):
        collision = root.find(f'link[@name="{name}"]/collision')
        vertices = trimesh.load_mesh(collision.find('geometry/mesh').get('filename')).vertices
        weights = rng.dirichlet(np.ones(4), 2000)
        sampled = (vertices[rng.integers(len(vertices), size=(2000, 4))] * weights[:, :, None]).sum(1)
        points = np.vstack((vertices, sampled))
        t = transform(collision.find('origin'))
        points = points @ t[:3, :3].T + t[:3, 3]
        centers = np.asarray([s['center'] for s in spheres[name]])
        radii = np.asarray([s['radius'] for s in spheres[name]])
        gap = np.linalg.norm(points[:, None] - centers[None, :], axis=-1) - radii
        assert np.max(gap.min(1)) <= 1e-8


def test_recorded_false_collisions_are_clear_without_pair_exclusions(native_config):
    from litearm_migration import planner_config
    config, spheres = native_config
    root = ET.parse(config['urdf_path']).getroot()
    rows = json.loads(Path(planner_config.__file__).with_name('collision_regression.json').read_text())['cases']
    for row in rows:
        a, b = row['links']
        assert b not in config['self_collision_ignore'][a]
        assert a not in config['self_collision_ignore'][b]
        pose = frames(root, dict(zip(JOINT_NAMES, row['joints'])))
        centers = [np.asarray([s['center'] for s in spheres[name]])@pose[name][:3, :3].T+pose[name][:3, 3]
                   for name in (a, b)]
        radii = [np.asarray([s['radius'] for s in spheres[name]]) for name in (a, b)]
        assert (np.linalg.norm(centers[0][:, None]-centers[1][None], axis=-1)
                -radii[0][:, None]-radii[1][None]).min() >= 0
