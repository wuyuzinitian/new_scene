from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from litearm_migration.perception_worker import load_masked_backend
from litearm_migration.runtime_overlay import build


def test_masks_keep_the_same_input_clouds_after_workspace_and_fixture_filter(tmp_path, monkeypatch):
    build()
    backend = load_masked_backend()
    depth = np.ones((20, 20), dtype=np.float32)
    depth[7, 7] = 0.
    mask = np.zeros((2, 20, 20), dtype=bool)
    mask[0, 2:13, 2:13] = True
    mask[1, 7:18, 7:18] = True
    np.save(tmp_path/'depth.npy', depth)
    task = backend.GraspPerception.__new__(backend.GraspPerception)
    task.projector = backend.CachedProjector()
    task.sam = SimpleNamespace(segment=lambda _: (dict(masks=mask, scores=[.8, .9]), {}))
    request = dict(depth_npy=tmp_path/'depth.npy', camera_params=dict(fx=100., fy=100.,
        cx=10., cy=10., depth_encoding='metric', depth_scale=1.),
        camera_to_robot=dict(translation_m=[0., 0., 0.], quaternion_xyzw=[0., 0., 0., 1.]),
        static_exclusion_boxes_robot_m=[dict(center=[-.07, -.07, 1.],
            dimensions=[.012, .012, .01], quaternion_wxyz=[1., 0., 0., 0.])],
        robot_exclusion_boxes_robot_m=[dict(center=[.05, .05, 1.],
            dimensions=[.012, .012, .01], quaternion_wxyz=[1., 0., 0., 0.])])
    with ThreadPoolExecutor(max_workers=1) as task.executor:
        monkeypatch.setenv('LITEARM_MASKED_GRASP_GEOMETRY', '0')
        full = task.prepare_observation(request)
        monkeypatch.setenv('LITEARM_MASKED_GRASP_GEOMETRY', '1')
        cropped = task.prepare_observation(request)
    keep = mask.any(axis=0)[full['pixels'][:, 1], full['pixels'][:, 0]]
    assert keep.sum() < len(keep)
    for key in ('pixels', 'points_camera', 'points_robot'):
        np.testing.assert_array_equal(cropped[key], full[key][keep])
    for a, b in zip(cropped['object_points'], full['object_points'], strict=True):
        np.testing.assert_array_equal(a, b)
    for key in ('indices', 'heights', 'unique', 'instance_support'):
        np.testing.assert_array_equal(cropped[key], full[key])
