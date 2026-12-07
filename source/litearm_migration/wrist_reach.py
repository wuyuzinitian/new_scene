"""Necessary wrist reach bound, independent of seed and collision geometry."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class WristReach:
    shoulder_m: np.ndarray
    tool_to_wrist_m: np.ndarray
    radius_m: float

    @classmethod
    def from_chain(cls, chain):
        actuated = [i for i, (_, joint, _) in enumerate(chain) if joint is not None]
        first, last = actuated[0], actuated[-1]
        shoulder = np.eye(4)
        for origin, _, _ in chain[:first + 1]:
            shoulder = shoulder @ origin
        tool = np.eye(4)
        for origin, _, _ in chain[last + 1:]:
            tool = tool @ origin
        radius = sum(np.linalg.norm(origin[:3, 3]) for origin, _, _ in chain[first + 1:last + 1])
        return cls(shoulder[:3, 3], np.linalg.inv(tool)[:3, 3], float(radius))

    def clearance_m(self, poses):
        wrist = poses[:, :3, 3] + poses[:, :3, :3] @ self.tool_to_wrist_m
        return self.radius_m - np.linalg.norm(wrist - self.shoulder_m, axis=1)

    def excludes_batch(self, poses, *, position_tolerance_m, rotation_tolerance_rad):
        if not len(poses) or not np.isfinite(poses).all():
            return False
        # The target-to-actual wrist displacement includes the rotation of
        # the fixed tool offset, not just the Cartesian TCP position error.
        tolerance = position_tolerance_m + 2. * np.sin(rotation_tolerance_rad / 2.) * np.linalg.norm(
            self.tool_to_wrist_m)
        return bool(np.all(self.clearance_m(poses) < -tolerance - 1e-6))


def possible_endpoint_pairs(poses, pregrasp_offset_m):
    """Filter proven-impossible pairs before spending the candidate budget."""
    from .ik_compat import _wrist_reach
    from .native_ik import POSITION_THRESHOLD_M, ROTATION_THRESHOLD
    from .runtime_assets import URDF

    stamp = URDF.stat()
    reach = _wrist_reach(str(URDF), stamp.st_mtime_ns, stamp.st_size)
    poses = np.asarray(poses, dtype=float)
    pregrasp = poses.copy()
    pregrasp[:, :3, 3] -= pregrasp_offset_m * poses[:, :3, 2]
    tolerance = POSITION_THRESHOLD_M + 2. * ROTATION_THRESHOLD * np.linalg.norm(
        reach.tool_to_wrist_m) + 1e-6
    return (reach.clearance_m(poses) >= -tolerance) & (reach.clearance_m(pregrasp) >= -tolerance)
