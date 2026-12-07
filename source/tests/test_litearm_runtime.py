import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from litearm_migration.assets import ROOT, JOINT_NAMES
from litearm_migration.runtime_assets import CONFIG, URDF, static_boxes
from litearm_migration.fixed_mount import base_box, validate_world
from litearm_migration.runtime_overlay import build, DIRECTORY
from litearm_migration.workspace import belt_frame, release_position_valid


def test_placement_markers_removed_without_changing_other_geometry(tmp_path):
    from litearm_migration.assets import build_scene
    scene, _, _ = build_scene(tmp_path)
    original = ET.parse(tmp_path/'urdf/conveyor_module.urdf').getroot()
    markers = {f'placement_zone_{i}' for i in (1, 2, 3)}
    for link in scene.findall('link'):
        source = original.find(f'link[@name="{link.get("name")}"]')
        assert len(link.findall('visual')) == (0 if link.get('name') in markers
                                               else len(source.findall('visual')))
        assert len(link.findall('collision')) == (0 if link.get('name') in markers
                                                  else len(source.findall('collision')))
    assert sum(len(original.find(f'link[@name="{name}"]').findall('collision'))
               for name in markers) == 12


def test_launcher_enables_shared_opening_during_return():
    from litearm_migration.runtime_overlay import SUBSTITUTIONS
    launcher = (ROOT/'scripts/run_litearm_sort.sh').read_text()
    assert 'export GRASP_PARALLEL_OPENING=1' in launcher
    old, new = next((old, new) for old, new in SUBSTITUTIONS['grasp_parallel_opening.py']
                    if 'shape!=(6,)' in old)
    assert 'shape!=(7,)' in new


def test_release_uses_actual_envelope_and_retains_margins():
    from litearm_migration.workspace import release_center_is_safe, belt_geometry
    frame = belt_frame()
    pose, size = belt_geometry('placement_belt')
    top = pose[2, 3]+size[2]/2
    dimensions = np.array([.1708127786736, .0911560139352, .1212550121304])
    half = dimensions/2
    assert np.linalg.norm(dimensions)/2 + .04 > size[1]/2
    def check(x=.34, y=0., z=None, extent=half):
        center = frame[:3, :3]@np.array([x, y, top+half[2]+.035 if z is None else z])+frame[:3, 3]
        return release_center_is_safe(center, dimensions, extent, top, size[1])
    assert check()
    assert not check(y=.10)
    assert not check(x=.10)
    assert not check(x=size[0])
    assert not check(z=top)
    assert not check(extent=np.array([np.nan, .1, .1]))
    assert not check(extent=-half)


def test_fixed_mount_touches_support_without_world_penetration():
    validate_world(static_boxes())
    center, _, half = base_box()
    with pytest.raises(ValueError, match='Fixed source base'):
        validate_world([dict(name='test_obstacle', center=center,
            dimensions=[.01]*3, quaternion_wxyz=[1., 0., 0., 0.])])


def test_base_kept_in_self_collision_model():
    kin = yaml.safe_load(CONFIG.read_text())['robot_cfg']['kinematics']
    assert 'base_link' in kin['collision_link_names']
    assert 'joint7' not in kin['self_collision_ignore']['base_link']
    assert kin['base_link'] == 'world_up_base'
    root = ET.parse(URDF).getroot()
    assert all(root.find(f'joint[@name="{n}"]') is not None for n in JOINT_NAMES)


def test_runtime_view_does_not_edit_source():
    protected = ROOT/'isaaclab_pipeline/piper_task_runtime.py'
    before = hashlib.sha256(protected.read_bytes()).hexdigest()
    report = build()
    assert report['source_files_edited'] is False
    assert hashlib.sha256(protected.read_bytes()).hexdigest() == before
    for filename in report['substitutions']:
        compile((DIRECTORY/filename).read_text(), filename, 'exec')


def test_destination_frame_and_region():
    frame = belt_frame()
    np.testing.assert_allclose(frame[:3, :3].T@frame[:3, :3], np.eye(3), atol=1e-8)
    inside = frame[:3, :3]@np.array([.34, 0., .8])+frame[:3, 3]
    assert release_position_valid(inside)
    outside = frame[:3, :3]@np.array([.34, .4, .8])+frame[:3, 3]
    assert not release_position_valid(outside)


def test_release_clearances_separate_side_and_bottom_rejection():
    from litearm_migration.workspace import release_center_is_safe, release_clearances

    frame = belt_frame()
    half = np.full(3, .05)
    centered = frame[:3, :3]@np.array([.34, 0., .78])+frame[:3, 3]
    near_edge = frame[:3, :3]@np.array([.34, .07, .78])+frame[:3, 3]
    too_low = frame[:3, :3]@np.array([.34, 0., .68])+frame[:3, 3]
    assert release_center_is_safe(centered, half*2, half, .70, .3)
    assert release_clearances(near_edge, half, .70)['side_m'] < 0
    assert release_clearances(near_edge, half, .70)['bottom_m'] > 0
    assert release_clearances(too_low, half, .70)['bottom_m'] < 0


def test_rebound_relaxes_only_side_margin_and_only_when_enabled(monkeypatch):
    from litearm_migration.workspace import rebound_release_margin_passes

    measured = dict(inlet_m=.119, outlet_m=.757, side_m=-.00258, bottom_m=.0146)
    monkeypatch.delenv('LITEARM_REBOUND_RELEASE_SIDE_MARGIN', raising=False)
    assert not rebound_release_margin_passes(measured)
    monkeypatch.setenv('LITEARM_REBOUND_RELEASE_SIDE_MARGIN', '1')
    assert rebound_release_margin_passes(measured)
    assert not rebound_release_margin_passes(dict(measured, side_m=-.006))
    assert not rebound_release_margin_passes(dict(measured, bottom_m=-.001))
    assert not rebound_release_margin_passes(dict(measured, inlet_m=-.001))
    assert not rebound_release_margin_passes(dict(measured, outlet_m=-.001))
    assert not rebound_release_margin_passes(dict(measured, side_m=float('nan')))


def test_pickup_plane_uses_source_not_destination_height():
    from litearm_migration.workspace import pickup_plane, belt_geometry
    height, angle = pickup_plane()
    pose, dimensions = belt_geometry('conveyor_belt')
    for x in (-dimensions[0]/2, dimensions[0]/2):
        point = pose[:3, :3]@np.array([x, 0., dimensions[2]/2])+pose[:3, 3]
        assert np.tan(angle)*point[0]+point[2] == pytest.approx(height)


def test_scene_aliases_preserve_belt_volume():
    from litearm_migration.workspace import belt_geometry
    boxes = {b['name']: b for b in static_boxes()}
    assert 'feed_slope' in boxes
    _, dimensions = belt_geometry('placement_belt')
    split_volume = sum(np.prod(boxes['conveyor_section_'+key]['dimensions']) for key in ('a', 'b'))
    assert split_volume == pytest.approx(np.prod(dimensions))


def test_fixed_mount_cpu_queries_keep_moving_sphere_collisions(monkeypatch):
    from isaaclab_pipeline import contact_escape
    from litearm_migration.fixed_mount import install_cpu_world_queries
    from litearm_migration.scene import world_from_base
    original = contact_escape.obstacle_sphere_penetrations
    monkeypatch.setattr(contact_escape, 'obstacle_sphere_penetrations', original)
    kin = yaml.safe_load(CONFIG.read_text())['robot_cfg']['kinematics']
    with open(kin['collision_spheres']) as stream:
        rows = yaml.safe_load(stream)['collision_spheres']['base_link']
    points = np.asarray([r['center'] for r in rows])@world_from_base()[:3, :3].T
    spheres = np.column_stack([points, [r['radius'] for r in rows]])[None]
    support = next(b for b in static_boxes() if b['name'] == 'robot_support')
    inverse = [*(-np.asarray(support['center'])), 1., 0., 0., 0.]
    assert original(spheres, inverse, support['dimensions']).max() > .001
    install_cpu_world_queries()
    assert np.isneginf(contact_escape.obstacle_sphere_penetrations(
        spheres, inverse, support['dimensions'])).all()
    moving = np.array([[*support['center'], .03]])
    assert contact_escape.obstacle_sphere_penetrations(moving, inverse, support['dimensions'])[0] > 0.
