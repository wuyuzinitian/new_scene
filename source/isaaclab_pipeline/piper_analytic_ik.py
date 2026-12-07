"""Same Piper IKFast equations, retargeted to the Robotiq GraspGen base frame."""

from __future__ import annotations

import atexit
import builtins
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
from threading import Lock

import numpy as np

from isaaclab_pipeline.piper_asset import (
    PIPER_SOURCE_URDF,
    PIPER_EE_TO_SUCTION_TCP_M,
    PIPER_JOINT_LIMITS,
    PIPER_TABLETOP_MOUNT_HEIGHT_M,
    PIPER_SUCTION_ADAPTER_TILT_RAD,
    PIPER_EE_MOUNT_TRANSLATION_M,
)


_SOURCE_DIR = Path(__file__).resolve().parent / "third_party" / "piper_ikfast"
_SERVER_SOURCE = _SOURCE_DIR / "piper_ikfast_server.cpp"
_SOLVER_SOURCE = _SOURCE_DIR / "piper_ikfast_solver.cpp"
_HEADER_SOURCE = _SOURCE_DIR / "ikfast.h"
_EXACT_SOURCE = Path(__file__).with_name('piper_exact_geometry.py')
_BUILD_KEY = hashlib.sha256(
    b"".join(path.read_bytes() for path in (_SERVER_SOURCE, _SOLVER_SOURCE, _HEADER_SOURCE,
        _EXACT_SOURCE,PIPER_SOURCE_URDF))
).hexdigest()[:16]
_SERVER_EXECUTABLE = (
    Path.home()
    / ".cache"
    / "diffusion_suction"
    / f"piper_ikfast_server_{_BUILD_KEY}"
)
_BUILD_LOCK = Lock()
_SERVER_LOCK = Lock()
_SERVER_PROCESS = None
_SERVER_OWNER_PID = None
_PROTOCOL_MAGIC = 0x50494B31
_PROTOCOL_VERSION = 1
_COMMAND_SHUTDOWN = 0
_COMMAND_FORWARD = 1
_COMMAND_INVERSE_BATCH = 2
_COMMAND_METADATA = 3
JOINT_LIMITS = tuple(PIPER_JOINT_LIMITS.values())
# The source URDF encodes these fixed zero offsets in joint2/joint3's origin.
# IKFast uses an equivalent MDH chain and solves the offset joint variables.
IKFAST_JOINT_OFFSETS = np.asarray(
    [0.0, -3.0058060535897932, -1.7938494, 0.0, 0.0, 0.0],
    dtype=np.float64,
)
# IKFast was generated once for the equivalent chain with a 550 mm fixed
# tabletop transform.  A change in table height is an exact rigid translation,
# so keep the generated closed-form equations and transform poses at the
# wrapper boundary instead of regenerating or numerically approximating IK.
IKFAST_MODEL_MOUNT_HEIGHT_M = 0.550
IKFAST_MODEL_SUCTION_TCP_M = 0.100
IKFAST_RUNTIME_TOOL_OFFSET_M = (
    PIPER_EE_TO_SUCTION_TCP_M - IKFAST_MODEL_SUCTION_TCP_M
)
IKFAST_RUNTIME_Z_OFFSET_M = (
    PIPER_TABLETOP_MOUNT_HEIGHT_M - IKFAST_MODEL_MOUNT_HEIGHT_M
)
from isaaclab_pipeline.grasp_asset import URDF,link_poses
import xml.etree.ElementTree as ET
# The generated solver targets flange*Ry(-pi/2)*Tx(0.1). Undo only that
# fixed tool, then apply the actual new flange->gripper-base transform.
_MODEL_TO_FLANGE_ROTATION = np.asarray([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
_ASSEMBLY_POSES = link_poses(ET.parse(URDF).getroot())
_TABLE_MOUNT=np.eye(4);_TABLE_MOUNT[2,3]=PIPER_TABLETOP_MOUNT_HEIGHT_M
_BASE_DELTA=_ASSEMBLY_POSES['base_link']@np.linalg.inv(_TABLE_MOUNT)
_BASE_ROTATED=not np.allclose(_BASE_DELTA,np.eye(4),atol=1e-14,rtol=0.)
_FLANGE_TO_GRASPGEN = np.linalg.inv(_ASSEMBLY_POSES['link6'])@_ASSEMBLY_POSES['graspgen_base']
_FLANGE_TO_GRASPGEN_ROTATION = _FLANGE_TO_GRASPGEN[:3,:3]
IKFAST_MODEL_TO_RUNTIME_ROTATION = _MODEL_TO_FLANGE_ROTATION@_FLANGE_TO_GRASPGEN_ROTATION
IKFAST_MODEL_TO_RUNTIME_TRANSLATION = (np.asarray([-.1,0.,0.])+
    _MODEL_TO_FLANGE_ROTATION@_FLANGE_TO_GRASPGEN[:3,3])


def quaternion_wxyz_to_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    norm = float(np.linalg.norm([w, x, y, z]))
    if norm <= 1.0e-12:
        raise ValueError("quaternion must be nonzero")
    w, x, y, z = (w / norm, x / norm, y / norm, z / norm)
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _build_server():
    if _SERVER_EXECUTABLE.is_file():
        return
    _SERVER_EXECUTABLE.parent.mkdir(parents=True, exist_ok=True)
    temporary = _SERVER_EXECUTABLE.with_suffix(f".tmp.{os.getpid()}")
    from .piper_exact_geometry import geometry_header
    geometry = temporary.with_suffix('.hpp')
    geometry.write_text(geometry_header(PIPER_SOURCE_URDF,IKFAST_JOINT_OFFSETS,
        IKFAST_MODEL_MOUNT_HEIGHT_M))
    try:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-I/usr/include/eigen3",
                "-include",str(geometry),
                str(_SERVER_SOURCE),
                "-o",
                str(temporary),
            ],
            check=True,
            cwd=_SOURCE_DIR,
        )
        temporary.replace(_SERVER_EXECUTABLE)
    finally:
        temporary.unlink(missing_ok=True)
        geometry.unlink(missing_ok=True)


def _read_exact(stream, size):
    chunks = []
    remaining = int(size)
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Piper IKFast server closed its response pipe")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _start_server_locked():
    global _SERVER_PROCESS, _SERVER_OWNER_PID
    owner_pid = os.getpid()
    if (
        _SERVER_PROCESS is not None
        and _SERVER_OWNER_PID == owner_pid
        and _SERVER_PROCESS.poll() is None
    ):
        return _SERVER_PROCESS
    with _BUILD_LOCK:
        _build_server()
    _SERVER_PROCESS = subprocess.Popen(
        [str(_SERVER_EXECUTABLE)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    _SERVER_OWNER_PID = owner_pid
    return _SERVER_PROCESS


def _stop_server_locked(*, graceful=False):
    global _SERVER_PROCESS, _SERVER_OWNER_PID
    process = _SERVER_PROCESS
    _SERVER_PROCESS = None
    _SERVER_OWNER_PID = None
    if process is None or process.poll() is not None:
        return
    if graceful:
        try:
            process.stdin.write(
                struct.pack(
                    "<IIII",
                    _PROTOCOL_MAGIC,
                    _PROTOCOL_VERSION,
                    _COMMAND_SHUTDOWN,
                    0,
                )
            )
            process.stdin.flush()
            process.wait(timeout=0.2)
            return
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            pass
    process.terminate()
    try:
        process.wait(timeout=0.2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=0.2)


def _server_request(command, count, payload, response_reader):
    header = struct.pack(
        "<IIII", _PROTOCOL_MAGIC, _PROTOCOL_VERSION, int(command), int(count)
    )
    with _SERVER_LOCK:
        last_error = None
        for _ in range(2):
            process = _start_server_locked()
            try:
                process.stdin.write(header)
                process.stdin.write(payload)
                process.stdin.flush()
                response_magic, status = struct.unpack(
                    "<Ii", _read_exact(process.stdout, 8)
                )
                if response_magic != _PROTOCOL_MAGIC:
                    raise RuntimeError("Piper IKFast server returned an invalid response")
                if status != 0:
                    raise RuntimeError(
                        f"Piper IKFast server rejected request with status {status}"
                    )
                return response_reader(process.stdout)
            except (BrokenPipeError, EOFError, OSError) as error:
                last_error = error
                _stop_server_locked()
        raise RuntimeError("Piper IKFast server failed twice") from last_error


def _shutdown_server():
    with _SERVER_LOCK:
        _stop_server_locked(graceful=True)


atexit.register(_shutdown_server)


def forward_suction(joint_positions):
    joints = np.ascontiguousarray(joint_positions, dtype=np.float64)
    if joints.shape != (6,):
        raise ValueError("joint_positions must contain six values")
    payload = (joints + IKFAST_JOINT_OFFSETS).astype("<f8", copy=False).tobytes()

    def read_response(stream):
        return np.frombuffer(_read_exact(stream, 12 * 8), dtype="<f8").copy()

    values = _server_request(_COMMAND_FORWARD, 0, payload, read_response)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = values[:3]
    transform[2, 3] += IKFAST_RUNTIME_Z_OFFSET_M
    transform[:3, :3] = values[3:].reshape(3, 3)
    transform[:3, 3] += transform[:3, :3] @ IKFAST_MODEL_TO_RUNTIME_TRANSLATION
    transform[:3, :3] = transform[:3, :3] @ IKFAST_MODEL_TO_RUNTIME_ROTATION
    return _BASE_DELTA@transform if _BASE_ROTATED else transform


def _nearest_angle_in_limits(value, reference, lower, upper):
    center = int(builtins.round((float(reference) - float(value)) / (2.0 * math.pi)))
    candidates = [float(value) + 2.0 * math.pi * offset for offset in range(center - 2, center + 3)]
    valid = [item for item in candidates if lower - 1.0e-9 <= item <= upper + 1.0e-9]
    if not valid:
        return None
    return min(valid, key=lambda item: abs(item - reference))


def inverse_suction_batch(
    positions,
    quaternions_wxyz,
    reference_joint_positions,
    *,
    maximum_solutions_per_pose=64,
    return_reachability=False,
):
    """Return ranked branches, or only endpoint existence for cheap screening."""
    positions = np.ascontiguousarray(positions, dtype=np.float64)
    quaternions = np.ascontiguousarray(quaternions_wxyz, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    if quaternions.shape != (len(positions), 4):
        raise ValueError("quaternions_wxyz must have shape (N, 4)")
    if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
        raise ValueError("target poses must be finite")
    references = np.asarray(reference_joint_positions, dtype=np.float64)
    if references.shape == (6,):
        references = np.repeat(references[None, :], len(positions), axis=0)
    if references.shape != (len(positions), 6) or not np.isfinite(references).all():
        raise ValueError("reference_joint_positions must have shape (6,) or (N, 6)")
    if len(positions) == 0:
        return []
    # The native protocol accepts at most 4096 poses per request. Preserve
    # every NMS candidate when screening larger scenes without overflowing it.
    if len(positions) > 4096:
        batches = []
        for start in range(0, len(positions), 4096):
            batches.extend(inverse_suction_batch(
                positions[start:start + 4096], quaternions[start:start + 4096],
                references[start:start + 4096],
                maximum_solutions_per_pose=maximum_solutions_per_pose,
                return_reachability=return_reachability,
            ))
        return batches

    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms <= 1.0e-12):
        raise ValueError("quaternion must be nonzero")
    w, x, y, z = (quaternions / norms[:, None]).T
    rotations = np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), axis=1).reshape(-1, 3, 3)
    if _BASE_ROTATED:
        positions=(positions-_BASE_DELTA[:3,3])@_BASE_DELTA[:3,:3]
        rotations=_BASE_DELTA[:3,:3].T@rotations
    model_rotations = rotations @ IKFAST_MODEL_TO_RUNTIME_ROTATION.T
    model_positions = positions - model_rotations @ IKFAST_MODEL_TO_RUNTIME_TRANSLATION
    model_positions[:, 2] -= IKFAST_RUNTIME_Z_OFFSET_M
    poses = np.ascontiguousarray(
        np.concatenate([model_positions, model_rotations.reshape(-1, 9)], axis=1),
        dtype="<f8",
    )
    payload = struct.pack("<I", int(maximum_solutions_per_pose)) + poses.tobytes()

    def read_response(stream):
        response_count = struct.unpack("<I", _read_exact(stream, 4))[0]
        if response_count != len(positions):
            raise RuntimeError("Piper IKFast server returned the wrong batch size")
        result = []
        for _ in range(response_count):
            solution_count = struct.unpack("<I", _read_exact(stream, 4))[0]
            values = np.frombuffer(
                _read_exact(stream, solution_count * 6 * 8), dtype="<f8"
            ).copy()
            result.append(values.reshape(-1, 6))
        return result

    raw_batches = _server_request(
        _COMMAND_INVERSE_BATCH, len(positions), payload, read_response
    )
    if return_reachability:
        counts = np.asarray([len(batch) for batch in raw_batches])
        present = np.zeros(len(positions), dtype=bool)
        if counts.sum():
            owners = np.repeat(np.arange(len(positions)), counts)
            raw = np.concatenate(raw_batches) - IKFAST_JOINT_OFFSETS
            centers = np.rint((references[owners] - raw) / (2 * math.pi))
            angles = raw[:, None, :] + 2 * math.pi * (
                centers[:, None, :] + np.arange(-2, 3)[None, :, None])
            limits = np.asarray(JOINT_LIMITS)
            valid = ((angles >= limits[:, 0] - 1e-9)
                     & (angles <= limits[:, 1] + 1e-9)).any(axis=1).all(axis=1)
            present[owners[valid]] = True
        return present.tolist()
    ranked_batches = []
    for raw_solutions, reference in zip(raw_batches, references):
        candidates = []
        for raw in raw_solutions:
            raw = raw - IKFAST_JOINT_OFFSETS
            adjusted = []
            for index, ((lower, upper), value) in enumerate(zip(JOINT_LIMITS, raw)):
                selected = _nearest_angle_in_limits(
                    value, reference[index], lower, upper
                )
                if selected is None:
                    adjusted = []
                    break
                adjusted.append(selected)
            if not adjusted:
                continue
            values = np.asarray(adjusted, dtype=np.float64)
            if any(np.max(np.abs(values - item)) <= 1.0e-7 for item in candidates):
                continue
            candidates.append(values)

        def ranking_key(values):
            margins = np.asarray(
                [
                    min(values[index] - lower, upper - values[index])
                    for index, (lower, upper) in enumerate(JOINT_LIMITS)
                ],
                dtype=np.float64,
            )
            continuity = float(np.sum(np.square(values - reference)))
            limit_penalty = float(
                np.sum(np.square(np.maximum(0.08 - margins, 0.0)))
            )
            return continuity + 1000.0 * limit_penalty

        candidates.sort(key=ranking_key)
        ranked_batches.append(np.asarray(candidates, dtype=np.float64).reshape(-1, 6))
    return ranked_batches


def inverse_suction(position, quaternion_wxyz, reference_joint_positions):
    return inverse_suction_batch(
        np.asarray(position, dtype=np.float64).reshape(1, 3),
        np.asarray(quaternion_wxyz, dtype=np.float64).reshape(1, 4),
        reference_joint_positions,
    )[0]


def solver_metadata():
    def read_response(stream):
        joint_count, free_joint_count, hash_size = struct.unpack(
            "<III", _read_exact(stream, 12)
        )
        return joint_count, free_joint_count, _read_exact(stream, hash_size).decode(
            "ascii"
        )

    joint_count, free_joint_count, kinematics_hash = _server_request(
        _COMMAND_METADATA, 0, b"", read_response
    )
    if joint_count != 6 or free_joint_count != 0:
        raise RuntimeError("Piper IKFast server metadata does not match the robot")
    return {
        "solver": "piper_ikfast_transform6d",
        "transport": "persistent_process_batched",
        "joint_count": int(joint_count),
        "free_joint_count": int(free_joint_count),
        "kinematics_hash": kinematics_hash,
        "spherical_wrist_approximation_m": 0.0,
        "analytic_seed_wrist_approximation_m": 8.8259e-5,
        "residual_correction": "native_exact_urdf_jacobian_local_polish_after_ikfast_seeds",
        "original_target_verified": True,
        "runtime_tool_frame": "graspgen_base",
        "flange_to_runtime_tool": _FLANGE_TO_GRASPGEN.tolist(),
        "legacy_suction_metadata_is_not_active_tool": True,
        "ikfast_model_mount_height_m": IKFAST_MODEL_MOUNT_HEIGHT_M,
        "runtime_mount_height_m": PIPER_TABLETOP_MOUNT_HEIGHT_M,
        "runtime_mount_translation_m": IKFAST_RUNTIME_Z_OFFSET_M,
        "runtime_fixed_base_delta": _BASE_DELTA.tolist(),
        "ikfast_model_suction_tcp_m": IKFAST_MODEL_SUCTION_TCP_M,
        "runtime_suction_tcp_m": PIPER_EE_TO_SUCTION_TCP_M,
        "runtime_tool_translation_m": IKFAST_RUNTIME_TOOL_OFFSET_M,
        "runtime_adapter_tilt_rad": PIPER_SUCTION_ADAPTER_TILT_RAD,
        "model_to_runtime_tool_rotation": IKFAST_MODEL_TO_RUNTIME_ROTATION.tolist(),
        "model_to_runtime_tool_translation_m": IKFAST_MODEL_TO_RUNTIME_TRANSLATION.tolist(),
    }
