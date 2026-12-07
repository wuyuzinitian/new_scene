"""Conservative deployment RGB-D geometry acceleration, independent of simulator GT."""
import itertools
import json

import numpy as np

from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline.perception_geometry import estimate_support_plane


def workspace_roi(shape, intrinsics, extrinsic, bounds, padding_px=3):
    """Project all AABB vertices; fall back to full image at the camera plane."""
    height, width = shape
    if extrinsic is None or bounds is None:
        return (0, 0, width, height)
    lo, hi = np.asarray(bounds["min"], float).copy(), np.asarray(bounds["max"], float).copy()
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(lo < hi):
        raise ValueError("Invalid workspace bounds")
    lo[2] = min(lo[2], 0.10)  # Include the original support-plane fitting domain.
    lo -= 0.002
    hi += 0.002
    corners = np.array(list(itertools.product(*zip(lo, hi))))
    x, y, z, w = extrinsic["quaternion_xyzw"]
    rotation = quat_wxyz_to_matrix((w, x, y, z))
    camera = (corners - np.asarray(extrinsic["translation_m"])) @ rotation
    if not np.isfinite(camera).all() or np.any(camera[:, 2] <= 1e-5):
        return (0, 0, width, height)
    uv = camera[:, :2] / camera[:, 2, None]
    uv = uv * [intrinsics["fx"], intrinsics["fy"]] + [intrinsics["cx"], intrinsics["cy"]]
    lower = np.floor(uv.min(0)).astype(int) - padding_px
    upper = np.ceil(uv.max(0)).astype(int) + padding_px + 1
    x0, y0 = np.maximum(lower, [0, 0])
    x1, y1 = np.minimum(upper, [width, height])
    if x0 >= x1 or y0 >= y1:
        return (0, 0, width, height)
    return int(x0), int(y0), int(x1), int(y1)


def workspace_xy_mask(points, minimum, maximum):
    """Equivalent XY/upper-Z domain without Nx2/Nx3 boolean temporaries."""
    x, y, z = np.asarray(points).T
    keep = np.isfinite(x)
    keep &= np.isfinite(y)
    keep &= np.isfinite(z)
    keep &= x >= minimum[0]
    keep &= x <= maximum[0]
    keep &= y >= minimum[1]
    keep &= y <= maximum[1]
    keep &= z <= maximum[2]
    return keep


class CachedProjector:
    def __init__(self):
        self.key = None

    def project(self, depth, params, intrinsics, roi):
        key = (depth.shape, tuple(float(intrinsics[k]) for k in ("fx", "fy", "cx", "cy")))
        if key != self.key:
            v, u = np.indices(depth.shape, dtype=np.int32)
            self.pixels = np.stack((u, v), axis=-1)
            self.dx = u.astype(np.float64) - intrinsics["cx"]
            self.dy = v.astype(np.float64) - intrinsics["cy"]
            self.ray_scale = np.sqrt(1 + (self.dx/intrinsics["fx"])**2 + (self.dy/intrinsics["fy"])**2)
            self.buffer = np.empty((depth.size, 3), dtype=np.float32)
            self.key = key
        x0, y0, x1, y1 = roi
        region = np.s_[y0:y1, x0:x1]
        view = depth[region]
        valid = np.isfinite(view) & (view > 0)
        raw = view[valid].astype(np.float64)
        if not len(raw):
            raise ValueError("No valid depth inside workspace ROI")
        encoding = params.get("depth_encoding")
        if encoding is None:
            encoding = "normalized_range" if all(k in params for k in ("clip_start", "clip_end", "max_val_in_depth")) else "metric"
        if encoding == "metric":
            z = raw * float(params["depth_scale"])
        elif encoding == "normalized_range":
            z = (float(params["clip_start"]) + raw / float(params["max_val_in_depth"]) *
                 (float(params["clip_end"]) - float(params["clip_start"]))) / self.ray_scale[region][valid]
        else:
            raise ValueError(f"Unsupported depth encoding: {encoding}")
        z *= 1000.0
        points = self.buffer[:len(z)]
        # Retain the reference multiply/divide order before the float32 cast.
        points[:, 0] = self.dx[region][valid] * z / intrinsics["fx"]
        points[:, 1] = self.dy[region][valid] * z / intrinsics["fy"]
        points[:, 2] = z
        return points, self.pixels[region][valid], encoding


class CheckedSupportPlane:
    """Reuse only with observed support distributed over the previous footprint."""
    def __init__(self, maximum_age=8):
        self.maximum_age = maximum_age
        self.record = None
        self.age = 0

    def estimate(self, points, calibration_key):
        points = np.asarray(points, dtype=np.float64)
        key = json.dumps(calibration_key, sort_keys=True)
        reason = "empty_cache"
        if self.record is not None and key == self.key and self.age < self.maximum_age:
            sample = points[::max(1, len(points)//12000)]
            plane = np.asarray(self.record["plane_abcd"])
            distance = sample @ plane[:3] + plane[3]
            near = np.abs(distance) < 0.004
            fraction = float(np.mean(near)) if len(sample) else 0.0
            negative_fraction = float(np.mean(distance < -0.006)) if len(sample) else 1.0
            observed = sample[near]
            coverage = 0.0
            if len(observed) >= 100:
                span = np.ptp(observed[:, :2], axis=0)
                coverage = float(np.min(span / np.maximum(self.span, 0.01)))
            residual = float(np.median(np.abs(distance[near]))) if np.any(near) else float("inf")
            # Occlusion and a displaced surface must refit, never silently
            # substitute a horizontal or simulator-provided plane.
            if fraction >= 0.15 and negative_fraction <= 0.02 and coverage >= 0.6 and residual <= 0.0015:
                self.age += 1
                return dict(self.record), {"hit": True, "age": self.age, "support_fraction": fraction,
                                          "coverage": coverage, "residual_m": residual}
            reason = "support_observation_failed"
        elif self.record is not None:
            reason = "calibration_changed" if key != self.key else "periodic_refresh"
        result = estimate_support_plane(points)
        plane = np.asarray(result["plane_abcd"])
        observed = points[np.abs(points @ plane[:3] + plane[3]) < 0.004]
        if result["method"] == "open3d_ransac" and len(observed) >= 100:
            self.record, self.key, self.age = dict(result), key, 0
            self.span = np.ptp(observed[:, :2], axis=0)
        else:
            self.record = None
        return result, {"hit": False, "reason": reason, "age": 0}
