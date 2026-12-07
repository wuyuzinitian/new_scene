import json

import numpy as np

from p1_migration.rgbd import export_capture, read_capture, same_pick_depth


def test_prefetch_exports_trigger_frame_after_camera_reuses_storage(tmp_path):
    from types import SimpleNamespace
    import cv2

    class Array:
        def __init__(self, value):
            self.value = np.asarray(value)

        def __getitem__(self, key):
            return Array(self.value[key])

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    rgb = np.full((1, 720, 1280, 3), [14, 29, 61], dtype=np.uint8)
    depth = np.full((1, 720, 1280, 1), .42, dtype=np.float32)
    pos, quat = Array([[0., 0., 0.]]), Array([[1., 0., 0., 0.]])
    frame = SimpleNamespace(output={'rgb': Array(rgb), 'distance_to_image_plane': Array(depth)},
                            intrinsic_matrices=Array([np.eye(3)]), quat_w_ros=quat, pos_w=pos)
    camera = SimpleNamespace(data=frame, update=lambda *a, **k: None)
    sim = SimpleNamespace(render=lambda: None, get_physics_dt=lambda: 1 / 120)
    robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=pos, root_quat_w=quat))
    feed = dict(feed_axes_world=np.eye(3), feed_center_m=[0., 0., 0.], feed_dimensions_m=[3., 1., .02])
    captured = read_capture(camera, sim, robot, feed, tmp_path)
    rgb[:] = 0
    depth[:] = 2.
    export_capture(tmp_path, captured, background=True)
    assert list(cv2.imread(str(tmp_path / 'rgb.png'))[0, 0]) == [61, 29, 14]
    np.testing.assert_allclose(np.load(tmp_path / 'depth.npy'), .42)
    assert json.loads((tmp_path / 'capture_timing.json').read_text())['export_background']


def test_depth_reuse_needs_registered_and_unchanged_pickup_region(tmp_path):
    reference, current = tmp_path / 'prefetch', tmp_path / 'current'
    (reference / 'perception').mkdir(parents=True)
    current.mkdir()
    request = dict(camera_params={'fx': 900.}, camera_to_robot={
        'translation_m': [0., 0., 0.], 'quaternion_xyzw': [0., 0., 0., 1.]})
    for frame in (reference, current):
        (frame / 'perception_request.json').write_text(json.dumps(request))
    (reference / 'perception/grasp_metadata.json').write_text(json.dumps(dict(
        projection_roi_xyxy=[2, 2, 8, 8])))
    depth = np.ones((10, 10), dtype=np.float32)
    np.save(reference / 'depth.npy', depth)
    depth[0] = 0.
    depth[3, 3] = .8
    np.save(current / 'depth.npy', depth)
    assert same_pick_depth(reference, current)

    depth[4:6, 4:7] -= .005
    np.save(current / 'depth.npy', depth)
    assert not same_pick_depth(reference, current)

    np.save(current / 'depth.npy', np.ones_like(depth))
    request['camera_to_robot']['translation_m'][0] = .01
    (current / 'perception_request.json').write_text(json.dumps(request))
    assert not same_pick_depth(reference, current)
