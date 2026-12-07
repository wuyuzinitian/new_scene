"""P1 pick-zone camera and V2-compatible RGB-D observation export."""

from itertools import product
import json
import time
from typing import NamedTuple

import numpy as np

from isaaclab_pipeline.geometry import camera_to_robot_extrinsic
from isaaclab_pipeline.scene import D435_INTRINSICS, ros_camera_look_at_quaternion


def create_camera(feed):
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    target = np.asarray(feed['feed_center_m']) + np.asarray(feed['feed_axes_world'])[0] * 1.30
    eye = target + np.array([.30, -.68, 1.02])
    return Camera(CameraCfg(
        prim_path='/World/P1PickCamera', width=1280, height=720,
        data_types=['rgb', 'distance_to_image_plane'], depth_clipping_behavior='zero',
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=tuple(eye), rot=tuple(ros_camera_look_at_quaternion(eye, target)),
                                   convention='ros'),
        spawn=PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=D435_INTRINSICS, width=1280, height=720, clipping_range=(.05, 6.))))


def self_filter_request(geometry, joint_names, joint_positions):
    measured = dict(zip(joint_names, map(float, joint_positions), strict=True))
    return dict(robot_exclusion_boxes_robot_m=geometry.boxes(measured),
                robot_self_filter_urdf_sha256=geometry.urdf_sha256,
                robot_self_filter_source='URDF bounds and measured robot joints')


def same_pick_depth(reference, current):
    """Conservatively compare registered pickup depth before reusing a failed plan."""
    try:
        requests = [json.loads((frame / 'perception_request.json').read_text())
                    for frame in (reference, current)]
        if requests[0]['camera_params'] != requests[1]['camera_params']:
            return False
        for key in ('translation_m', 'quaternion_xyzw'):
            if not np.allclose(*(request['camera_to_robot'][key] for request in requests), atol=1e-6, rtol=0.):
                return False
        metadata = json.loads((reference / 'perception/grasp_metadata.json').read_text())
        x0, y0, x1, y1 = map(int, metadata['projection_roi_xyxy'])
        frames = [np.load(frame / 'depth.npy', mmap_mode='r', allow_pickle=False)
                  for frame in (reference, current)]
        if frames[0].shape != frames[1].shape or frames[0].ndim != 2:
            return False
        height, width = frames[0].shape
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            return False
        old, new = (image[y0:y1, x0:x1] for image in frames)
        if not (np.isfinite(old).all() and np.isfinite(new).all() and np.any(old > 0.)):
            return False
        changed = ((old > 0.) != (new > 0.)) | (np.abs(old - new) > .002)
        return np.count_nonzero(changed) <= 4
    except (OSError, KeyError, TypeError, ValueError):
        return False


class CapturedFrame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    request: dict
    started: float
    readout_s: float


def read_capture(camera, sim, robot, feed, out, *, self_geometry=None):
    from scipy.spatial.transform import Rotation

    out = out.resolve()
    start = time.perf_counter()
    sim.render()
    camera.update(sim.get_physics_dt(), force_recompute=True)
    frame = camera.data
    # The camera can reuse its storage as soon as the simulation advances.
    rgb = frame.output['rgb'][0].cpu().numpy()[..., :3].copy()
    depth = frame.output['distance_to_image_plane'][0].cpu().numpy().squeeze().astype(np.float32)
    depth[~np.isfinite(depth)] = 0.
    readout_s = time.perf_counter() - start
    if rgb.shape != (720, 1280, 3) or depth.shape != rgb.shape[:2] or not np.any(depth > 0.):
        raise RuntimeError(f'Invalid P1 camera frame: RGB {rgb.shape}, depth {depth.shape}')
    k = frame.intrinsic_matrices[0].cpu().numpy()
    camera_quat = frame.quat_w_ros[0].cpu().numpy()
    if not np.isfinite(k).all() or not np.isclose(np.linalg.norm(camera_quat), 1., atol=1e-5):
        raise RuntimeError('P1 camera did not report valid intrinsics and a world pose')
    extrinsic = camera_to_robot_extrinsic(
        frame.pos_w[0].cpu().numpy(), camera_quat,
        robot.data.root_pos_w[0].cpu().numpy(), robot.data.root_quat_w[0].cpu().numpy())
    base = robot.data.root_pos_w[0].cpu().numpy()
    base_wxyz = robot.data.root_quat_w[0].cpu().numpy()
    base_rotation = Rotation.from_quat(base_wxyz[[1, 2, 3, 0]])
    corners = np.asarray(list(product((1.06, 1.49), (-.44, .44), (.01, .28))))
    corners = corners @ feed['feed_axes_world'] + feed['feed_center_m']
    local = base_rotation.inv().apply(corners - base)
    belt_rotation = base_rotation.inv() * Rotation.from_matrix(np.asarray(feed['feed_axes_world']).T)
    belt_quat = belt_rotation.as_quat()[[3, 0, 1, 2]]
    feed_box = dict(name='p1_feed_belt', center=base_rotation.inv().apply(
        np.asarray(feed['feed_center_m']) - base).tolist(),
        dimensions=list(feed['feed_dimensions_m']), quaternion_wxyz=belt_quat.tolist())
    params = dict(fx=float(k[0, 0]), fy=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]),
                  depth_encoding='metric', depth_scale=1.)
    request = dict(id='p1_camera_probe', rgb=str(out / 'rgb.png'), depth_npy=str(out / 'depth.npy'),
                   camera_params=params, camera_to_robot=extrinsic, out_dir=str(out / 'perception'),
                   grasp_input_mode='official-filtered-batch',
                   stable_point_sampling=True,
                   static_exclusion_boxes_robot_m=[feed_box],
                   workspace_bounds_robot_m=dict(min=local.min(0).tolist(), max=local.max(0).tolist()))
    if self_geometry is not None:
        request.update(self_filter_request(
            self_geometry, robot.joint_names, robot.data.joint_pos[0].cpu().numpy()))
    return CapturedFrame(rgb, depth, request, start, readout_s)


def export_capture(out, frame, *, background=False):
    import cv2

    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rgb, depth, request, start, readout_s = frame
    export_started = time.perf_counter()
    if not cv2.imwrite(str(out / 'rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError('Failed to write P1 RGB frame')
    np.save(out / 'depth.npy', depth, allow_pickle=False)
    (out / 'perception_request.json').write_text(json.dumps(request, indent=2, allow_nan=False) + '\n')
    (out / 'capture_timing.json').write_text(json.dumps(dict(
        render_readout_wall_s=readout_s, capture_and_export_wall_s=time.perf_counter() - start,
        export_wall_s=time.perf_counter() - export_started, export_background=background,
        valid_depth_pixels=int((depth > 0.).sum()), image_shape=list(depth.shape)), indent=2) + '\n')


def capture(camera, sim, robot, feed, out, *, self_geometry=None):
    export_capture(out, read_capture(camera, sim, robot, feed, out, self_geometry=self_geometry))
