"""Scene 2 suction planner using the Isaac-compatible cuRobo 0.7.8 API."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from contextlib import contextmanager
from enum import Enum
from functools import wraps
import hashlib
import json
import math
import os
import copy
from pathlib import Path
import sys
from threading import RLock

import numpy as np
import yaml

from isaaclab_pipeline.piper_asset import (
    PIPER_EE_TO_SUCTION_TCP_M,
    PIPER_ARM_JOINT_NAMES,
    PIPER_JOINT_LIMITS,
    PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M,
)


REPO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CUROBO_ROOT = Path("/data1/external_repos/curobo_v0.7.8")
DEFAULT_ROBOT_CONFIG = REPO_DIR / "isaaclab_pipeline" / "config" / "piper_grasp.yml"
_PAYLOAD_FIT_RNG_LOCK = RLock()


def clear_inactive_obstacle_names(names,active_count,enabled):
    """Drop stale name aliases without changing native collision flags."""
    flags=np.asarray(enabled)
    if (not 0<=active_count<=len(names) or flags.shape!=(len(names),) or
            np.any(flags[active_count:]) or len(set(names[:active_count]))!=active_count or
            any(name is None for name in names[:active_count])):
        raise ValueError('Unexpected native obstacle-cache identity/activation layout')
    names[active_count:]=[None]*(len(names)-active_count)


def sub_tolerance_start_grazes(start_spheres,names,sizes,poses,enabled,excluded,tolerance_m):
    """Enabled obstacles the start state touches by no more than the escape tolerance.

    The escape validator already accepts such depths on every link, but the
    native line check rejects the start itself, e.g. after an 8 mrad push left
    the elbow 0.2 mm inside the wall plate it was planned 0.6 mm from.
    """
    from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
    grazes={}
    for index,name in enumerate(names):
        # Parcels can be pushed; only fixed fixtures keep a graze geometric.
        if not name or str(name).startswith('parcel_') or name in excluded or not enabled[index]:continue
        depth=float(np.max(obstacle_sphere_penetrations(start_spheres,poses[index],sizes[index]),initial=-np.inf))
        if 0.<depth<=tolerance_m:grazes[name]=index
    return grazes


def separating_grazes(sequence,grazes,sizes,poses,slack_m=2e-5):
    """Start grazes may only shrink along the escape, never deepen."""
    from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
    for name,index in grazes.items():
        depth=np.maximum(obstacle_sphere_penetrations(sequence,poses[index],sizes[index]).max(axis=1),0.)
        frames=np.flatnonzero(depth[1:]>np.minimum.accumulate(depth)[:-1]+slack_m)
        if len(frames):
            return dict(passed=False,reason='start_graze_penetration_increased',obstacle=name,
                frame=int(frames[0])+1,penetration_m=float(depth[frames[0]+1]),start_penetration_m=float(depth[0]))
        # The next motion starts from this endpoint under ordinary checks.
        if depth[-1]>0.:
            return dict(passed=False,reason='start_graze_not_cleared',obstacle=name,
                penetration_m=float(depth[-1]),start_penetration_m=float(depth[0]))
    return dict(sub_tolerance_start_grazes=sorted(grazes))


@contextmanager
def _payload_fit_rng_scope():
    """Trimesh uses global NumPy RNG, shared by both planning instances."""
    import time
    requested = time.perf_counter()
    with _PAYLOAD_FIT_RNG_LOCK:
        acquired = time.perf_counter()
        previous = np.random.get_state()
        np.random.seed(0)
        try:
            yield {'lock_wait_s': acquired-requested}
        finally:
            np.random.set_state(previous)


def _collision_digest(value):
    """Fingerprint structured collision inputs, never mutable solver output buffers."""
    def visit(item):
        if hasattr(item, 'detach') and hasattr(item, 'cpu'):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError('Object arrays cannot bind a collision proof')
            return ['array', item.dtype.str, list(item.shape),
                    hashlib.sha256(np.ascontiguousarray(item).tobytes()).hexdigest()]
        elif isinstance(item, np.generic):
            return visit(item.item())
        elif isinstance(item, Enum):
            return ['enum', f'{type(item).__module__}.{type(item).__qualname__}', visit(item.value)]
        elif item is None or isinstance(item, (str, bool, int, float)):
            return ['scalar', item]
        elif type(item).__module__ == 'torch' and type(item).__name__ in ('device', 'dtype'):
            return ['torch_type', str(item)]
        elif is_dataclass(item):
            return ['dataclass', f'{type(item).__module__}.{type(item).__qualname__}',
                    visit({field.name: getattr(item, field.name) for field in fields(item)})]
        elif isinstance(item, dict):
            return ['dict', [[visit(key), visit(item[key])] for key in
                            sorted(item, key=lambda key: (type(key).__name__, repr(key)))]]
        elif isinstance(item, (tuple, list)):
            return ['sequence', [visit(child) for child in item]]
        else:
            raise TypeError(f'Unsupported collision proof input: {type(item).__name__}')

    # One structured serialization replaces hundreds of scalar JSON calls;
    # tensor contents are still read on every invocation, without memoization.
    return hashlib.sha256(json.dumps(['collision_inputs_v2', visit(value)],
        ensure_ascii=True, separators=(',', ':')).encode('ascii')).hexdigest()


def load_portable_robot_config(path=DEFAULT_ROBOT_CONFIG):
    """Load the Piper config with asset paths rooted at this checkout."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    kinematics = config["robot_cfg"]["kinematics"]
    from .grasp_asset import URDF
    configured=Path(kinematics.get('urdf_path',URDF))
    if 'robot_assets' in configured.parts:
        offset=len(configured.parts)-1-configured.parts[::-1].index('robot_assets')
        configured=REPO_DIR/'robot_assets'/Path(*configured.parts[offset+1:])
    from .grasp_demo_limits import demo_urdf
    configured = demo_urdf(configured)
    if not configured.is_file():
        raise FileNotFoundError('Configured gripper URDF is missing: '+str(configured))
    kinematics["urdf_path"] = str(configured.resolve())
    kinematics["asset_root_path"] = str((REPO_DIR / "robot_assets").resolve())
    spheres=kinematics.get("collision_spheres")
    if isinstance(spheres,str):
        kinematics["collision_spheres"] = str((Path(path).resolve().parent/Path(spheres).name).resolve())
    return config
UR10_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
UR10_JOINT_LIMITS = {
    "shoulder_pan_joint": (-2.0 * math.pi, 2.0 * math.pi),
    "shoulder_lift_joint": (-2.0 * math.pi, 2.0 * math.pi),
    "elbow_joint": (-math.pi, math.pi),
    "wrist_1_joint": (-2.0 * math.pi, 2.0 * math.pi),
    "wrist_2_joint": (-2.0 * math.pi, 2.0 * math.pi),
    "wrist_3_joint": (-2.0 * math.pi, 2.0 * math.pi),
}


def tcp_path_needs_quality_fallback(
    path_length_m,
    chord_length_m,
    *,
    maximum_efficiency=1.5,
    minimum_chord_m=0.05,
    minimum_excess_path_m=0.08,
    maximum_short_chord_path_m=0.25,
):
    """Reject only materially indirect TCP paths, including near-zero chords."""
    path_length_m = float(path_length_m)
    chord_length_m = float(chord_length_m)
    if not math.isfinite(path_length_m) or not math.isfinite(chord_length_m):
        return True
    if path_length_m < 0.0 or chord_length_m < 0.0:
        return True
    if chord_length_m < float(minimum_chord_m):
        return path_length_m > float(maximum_short_chord_path_m)
    efficiency = path_length_m / chord_length_m
    excess_path_m = max(0.0, path_length_m - chord_length_m)
    return bool(
        efficiency > float(maximum_efficiency)
        and excess_path_m > float(minimum_excess_path_m)
    )


def quaternion_slerp_wxyz(start, target, progress):
    """Interpolate unit quaternions along their shortest arc."""
    start = np.asarray(start, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    start /= np.linalg.norm(start)
    target /= np.linalg.norm(target)
    dot = float(np.dot(start, target))
    if dot < 0.0:
        target = -target
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    progress = float(np.clip(progress, 0.0, 1.0))
    if dot > 0.9995:
        result = start + progress * (target - start)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sine = math.sin(angle)
    return (
        math.sin((1.0 - progress) * angle) / sine * start
        + math.sin(progress * angle) / sine * target
    )


def _serialized_motion_gen(method):
    """Protect cuRobo's mutable solver and collision buffers from concurrent use."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if method.__name__ in ('check_execution_curve', '_collision_proof_key'):
            import time
            requested = time.perf_counter()
            with self._motion_gen_lock:
                acquired = time.perf_counter()
                try:
                    return method(self, *args, **kwargs)
                finally:
                    profiles = getattr(self, 'collision_call_profiles', None)
                    if profiles is None:
                        profiles = self.collision_call_profiles = {}
                    profiles[method.__name__] = {
                        'lock_wait_s': acquired-requested,
                        'body_s': time.perf_counter()-acquired}
        with self._motion_gen_lock:
            return method(self, *args, **kwargs)

    return wrapped


def preserve_start_state_collision_checks(motion_gen):
    """Contain cuRobo 0.7.8's diagnostic constraint toggles on every exit."""
    original = motion_gen.check_start_state

    @wraps(original)
    def checked(*args, **kwargs):
        rollout = motion_gen.rollout_fn
        constraints = (
            rollout.primitive_collision_constraint,
            rollout.robot_self_collision_constraint,
        )
        enabled_before = tuple(cost.enabled for cost in constraints)
        try:
            return original(*args, **kwargs)
        finally:
            # The upstream WORLD_COLLISION early return leaves self collision
            # disabled. Cover MotionGen's internal queries as well as ours.
            for cost, enabled in zip(constraints, enabled_before):
                if cost.enabled != enabled:
                    (cost.enable_cost if enabled else cost.disable_cost)()

    motion_gen.check_start_state = checked


def ensure_curobo_path(root=DEFAULT_CUROBO_ROOT):
    root = Path(os.environ.get("CUROBO_ROOT", root)).resolve()
    source = root / "src"
    for candidate in (str(source), str(root)):
        while candidate in sys.path:
            sys.path.remove(candidate)
        sys.path.insert(0, candidate)
    # Warp 1.14 moved the torch bridge to the top-level API, while cuRobo
    # 0.7.8 still addresses it as ``warp.torch``. Isaac Sim ships the legacy
    # alias; provide the same alias in a Kit-free hardware process.
    import warp

    if not hasattr(warp, "torch"):
        import warp._src.torch as warp_torch

        warp.torch = warp_torch

    return root


def nearest_equivalent_angle(value, reference, lower, upper):
    values = [value + 2.0 * math.pi * offset for offset in range(-2, 3)]
    feasible = [candidate for candidate in values if lower <= candidate <= upper]
    if not feasible:
        return float(np.clip(value, lower, upper))
    return float(min(feasible, key=lambda candidate: abs(candidate - reference)))


def continuous_analytic_route(
    solution_sets,
    start_joint_positions,
    joint_names,
    joint_limits,
    *,
    maximum_step_rad=0.40,
):
    """Select one continuous analytic branch through a Cartesian pose batch."""
    start = np.asarray(start_joint_positions, dtype=np.float64)
    if start.shape != (len(joint_names),):
        raise ValueError("start_joint_positions has the wrong shape")
    layers = [(0.0, start, [start])]
    for raw_solutions in solution_sets:
        next_layers = []
        for raw in np.asarray(raw_solutions, dtype=np.float64).reshape(-1, len(joint_names)):
            best = None
            for previous_cost, previous, path in layers:
                candidate = np.asarray(
                    [
                        nearest_equivalent_angle(
                            raw[index], previous[index], *joint_limits[name]
                        )
                        for index, name in enumerate(joint_names)
                    ],
                    dtype=np.float64,
                )
                if any(
                    not (lower - 1.0e-9 <= candidate[index] <= upper + 1.0e-9)
                    for index, name in enumerate(joint_names)
                    for lower, upper in [joint_limits[name]]
                ):
                    continue
                delta = candidate - previous
                if float(np.max(np.abs(delta))) > float(maximum_step_rad):
                    continue
                minimum_margin = min(
                    min(candidate[index] - lower, upper - candidate[index])
                    for index, name in enumerate(joint_names)
                    for lower, upper in [joint_limits[name]]
                )
                cost = (
                    previous_cost
                    + float(np.sum(np.square(delta)))
                    + 10.0 * max(0.0, 0.04 - minimum_margin)
                )
                if best is None or cost < best[0]:
                    best = (cost, candidate, [*path, candidate])
            if best is not None:
                next_layers.append(best)
        if not next_layers:
            return None
        deduplicated = []
        for item in sorted(next_layers, key=lambda value: value[0]):
            if any(
                np.max(np.abs(item[1] - kept[1])) <= 1.0e-7
                for kept in deduplicated
            ):
                continue
            deduplicated.append(item)
        layers = deduplicated
    return np.asarray(min(layers, key=lambda item: item[0])[2], dtype=np.float64)


@dataclass
class PlannedTrajectory:
    success: bool
    status: str
    joint_names: tuple[str, ...]
    positions: np.ndarray | None = None
    velocities: np.ndarray | None = None
    selected_goal: np.ndarray | None = None
    ik_candidates: list[dict] | None = None
    interpolation_dt: float = 0.02
    prepared_approach_timing: dict | None = None
    prepared_transport_timing: dict | None = None
    prepared_dynamics: dict | None = None
    prepared_loaded_route: dict | None = None
    command_start_reference: dict | None = None


class Ur10CuroboPlanner:
    def __init__(
        self,
        robot_config=DEFAULT_ROBOT_CONFIG,
        device="cuda:0",
        position_tolerance=0.005,
        orientation_tolerance=0.05,
        seed=1531,
        warmup=True,
    ):
        ensure_curobo_path()
        from .grasp_native_self_collision import install_self_collision_buffer_guard
        install_self_collision_buffer_guard()
        import torch
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import WorldConfig
        from curobo.types.base import TensorDeviceType
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        self.torch = torch
        self.seed = int(seed)
        self.tensor_args = TensorDeviceType(device=torch.device(device), dtype=torch.float32)
        self.WorldConfig = WorldConfig
        empty_world = WorldConfig(cuboid=[])
        robot_description=load_portable_robot_config(robot_config)
        model_paths=dict(robot_config=str(Path(robot_config).resolve()),
            robot_urdf=robot_description['robot_cfg']['kinematics']['urdf_path'],
            collision_spheres=robot_description['robot_cfg']['kinematics']['collision_spheres'])
        self.model_provenance={}
        for label,value in model_paths.items():
            if isinstance(value,str):
                source=Path(value).resolve()
                self.model_provenance[label]=str(source)
                self.model_provenance[label+'_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
        config = MotionGenConfig.load_from_robot_config(
            robot_description,
            empty_world,
            self.tensor_args,
            position_threshold=position_tolerance,
            rotation_threshold=orientation_tolerance,
            collision_checker_type=CollisionCheckerType.MESH,
            collision_cache={"obb": 64, "mesh": 8},
            use_cuda_graph=False,
            self_collision_check=True,
            store_ik_debug=False,
            store_trajopt_debug=False,
            interpolation_dt=0.02,
            # Upstream grows this buffer if a path needs more samples. Its
            # 5000-step default multiplies memory by every parallel seed.
            interpolation_steps=512,
            ik_seed=self.seed,
            graph_seed=self.seed,
        )
        self.motion_gen = MotionGen(config)
        preserve_start_state_collision_checks(self.motion_gen)
        # MotionGen reuses IK/trajopt gradient buffers and is not thread-safe.
        # Scene 2 overlaps planning with simulation rendering, so every access
        # must be serialized even when it originates from different executor
        # tasks.
        self._motion_gen_lock = RLock()
        self._obstacle_index_tensor_cache = {}
        self.joint_names = tuple(self.motion_gen.kinematics.joint_names)
        if set(self.joint_names) == set(UR10_JOINT_NAMES):
            self.robot_family = "ur10"
            self.joint_limits = UR10_JOINT_LIMITS
            self.elbow_joint_name = "elbow_joint"
        elif set(self.joint_names) == set(PIPER_ARM_JOINT_NAMES):
            self.robot_family = "piper"
            self.joint_limits = PIPER_JOINT_LIMITS
            self.elbow_joint_name = "joint3"
        else:
            raise RuntimeError(f"unexpected cuRobo joints: {self.joint_names}")
        self.world = empty_world
        if warmup:
            self.motion_gen.warmup(enable_graph=False, warmup_js_trajopt=True)

    def joint_state(self, joint_names, positions):
        from curobo.types.state import JointState

        by_name = dict(zip(joint_names, positions))
        ordered = [float(by_name[name]) for name in self.joint_names]
        tensor = self.tensor_args.to_device([ordered])
        return JointState.from_position(tensor, joint_names=list(self.joint_names))

    @_serialized_motion_gen
    def update_world(self, cuboids):
        from curobo.geom.types import Cuboid

        self._collision_cuboids = {box['name']: copy.deepcopy(box) for box in cuboids}
        obstacles = []
        for item in cuboids:
            quaternion = item["quaternion_wxyz"]
            obstacles.append(
                Cuboid(
                    name=str(item["name"]),
                    pose=[
                        *[float(value) for value in item["center"]],
                        *[float(value) for value in quaternion],
                    ],
                    dims=[float(value) for value in item["dimensions"]],
                )
            )
        self.world = self.WorldConfig(cuboid=obstacles)
        if not obstacles:
            self.motion_gen.clear_world_cache()
        self.motion_gen.update_world(self.world)
        checker=self.motion_gen.world_collision
        clear_inactive_obstacle_names(checker._env_obbs_names[0],len(obstacles),
            checker._cube_tensor_list[2][0].detach().cpu().numpy())
        self._obstacle_index_tensor_cache.clear()

    @_serialized_motion_gen
    def reset_seed(self):
        """Restart cuRobo samplers before an independent recovery plan."""
        self.motion_gen.reset_seed()

    @_serialized_motion_gen
    def update_obstacle_poses(self, cuboids):
        """Refresh moving objects without rebuilding names or enable flags."""
        from curobo.types.math import Pose

        for box in cuboids:
            self._collision_cuboids[box['name']] = copy.deepcopy(box)
            self.motion_gen.world_collision.update_obstacle_pose(
                name=box["name"],
                w_obj_pose=Pose.from_list(
                    [*box["center"], *box["quaternion_wxyz"]], self.tensor_args,
                ),
                update_cpu_reference=True,
            )
        if cuboids:
            self.motion_gen.graph_planner.reset_buffer()

    @_serialized_motion_gen
    def enable_obstacle(self, name, enabled=True):
        self.motion_gen.world_collision.enable_obstacle(name, enable=enabled)

    @_serialized_motion_gen
    def set_obstacle_states(self, updates):
        """Apply several collision-enable flags with one tensor update per type."""
        checker = self.motion_gen.world_collision
        normalized = {}
        for name, enabled in updates:
            normalized[str(name)] = bool(enabled)
        if not normalized:
            return 0

        env_idx = 0
        obb_names = (
            checker._env_obbs_names[env_idx]
            if checker._env_obbs_names is not None
            else []
        )
        mesh_names = (
            checker._env_mesh_names[env_idx]
            if getattr(checker, "_env_mesh_names", None) is not None
            else []
        )
        obb_indices = {name: index for index, name in enumerate(obb_names)}
        mesh_indices = {name: index for index, name in enumerate(mesh_names)}
        obb_updates = []
        mesh_updates = []
        fallback_updates = []
        for name, enabled in normalized.items():
            if name in mesh_indices:
                mesh_updates.append((mesh_indices[name], enabled))
            elif name in obb_indices:
                obb_updates.append((obb_indices[name], enabled))
            else:
                fallback_updates.append((name, enabled))

        def write_flags(obstacle_type, flag_tensor, indexed_updates):
            if not indexed_updates:
                return
            raw_indices = tuple(item[0] for item in indexed_updates)
            cache = getattr(self, "_obstacle_index_tensor_cache", None)
            if cache is None:
                cache = {}
                self._obstacle_index_tensor_cache = cache
            cache_key = (
                id(checker),
                obstacle_type,
                env_idx,
                raw_indices,
            )
            indices = cache.get(cache_key)
            if indices is None:
                indices = self.torch.as_tensor(
                    raw_indices,
                    dtype=self.torch.long,
                    device=flag_tensor.device,
                )
                cache[cache_key] = indices
            states = tuple(item[1] for item in indexed_updates)
            if all(state == states[0] for state in states):
                flag_tensor[env_idx, indices] = int(states[0])
                return
            values = self.torch.as_tensor(
                [int(state) for state in states],
                dtype=flag_tensor.dtype,
                device=flag_tensor.device,
            )
            flag_tensor[env_idx, indices] = values

        write_flags("obb", checker._cube_tensor_list[2], obb_updates)
        if mesh_updates:
            write_flags("mesh", checker._mesh_tensor_list[2], mesh_updates)
        for name, enabled in fallback_updates:
            checker.enable_obstacle(name, enable=enabled)
        return len(normalized)

    def _pose(self, position, quaternion_wxyz):
        from curobo.types.math import Pose

        return Pose(
            position=self.tensor_args.to_device([list(position)]),
            quaternion=self.tensor_args.to_device([list(quaternion_wxyz)]),
        )

    @_serialized_motion_gen
    def batch_pose_solutions(
        self,
        joint_names,
        joint_positions,
        target_positions,
        target_quaternions_wxyz,
        return_seeds=4,
    ):
        """Solve several pose IK goals once and retain a continuous solution.

        Every accepted pose still goes through collision-sampled trajectory
        validation, but that validation can reuse the selected endpoint.
        """
        from curobo.types.math import Pose

        positions = np.asarray(target_positions, dtype=np.float64)
        quaternions = np.asarray(target_quaternions_wxyz, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"target_positions must be (N, 3), got {positions.shape}")
        if quaternions.shape != (len(positions), 4):
            raise ValueError(
                "target_quaternions_wxyz must match target_positions, "
                f"got {quaternions.shape}"
            )
        if not len(positions):
            return []
        start = self.joint_state(joint_names, joint_positions)
        retract = start.position.repeat(len(positions), 1)
        seeds = retract.unsqueeze(1)
        result = self.motion_gen.ik_solver.solve_batch(
            Pose(
                position=self.tensor_args.to_device(positions),
                quaternion=self.tensor_args.to_device(quaternions),
            ),
            retract_config=retract,
            seed_config=seeds,
            return_seeds=int(return_seeds),
        )
        success = np.asarray(result.success.detach().cpu().numpy())
        solutions = np.asarray(result.solution.detach().cpu().numpy())
        if success.ndim == 1:
            success = (
                success[None, :]
                if len(positions) == 1
                else success[:, None]
            )
        if solutions.ndim == 2:
            solutions = (
                solutions[None, :, :]
                if len(positions) == 1
                else solutions[:, None, :]
            )
        reference = start.position[0].detach().cpu().numpy().astype(np.float64)
        records = []
        for pose_index in range(len(positions)):
            feasible = np.flatnonzero(success[pose_index])
            candidates = []
            for seed_index in feasible:
                values = solutions[pose_index, seed_index].astype(np.float64)
                adjusted = np.asarray(
                    [
                        nearest_equivalent_angle(
                            values[index],
                            reference[index],
                            *self.joint_limits[name],
                        )
                        for index, name in enumerate(self.joint_names)
                    ]
                )
                margin = min(
                    min(adjusted[index] - lower, upper - adjusted[index])
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                )
                candidates.append(
                    (
                        float(np.sum(np.square(adjusted - reference))),
                        -float(margin),
                        adjusted,
                    )
                )
            if not candidates:
                records.append(
                    {
                        "success": False,
                        "joint_positions": None,
                        "joint_candidates": [],
                        "solution_count": 0,
                    }
                )
                continue
            continuity_cost, negative_margin, selected = min(
                candidates, key=lambda item: (item[0], item[1])
            )
            records.append(
                {
                    "success": True,
                    "joint_positions": selected.tolist(),
                    "joint_candidates": [
                        item[2].tolist()
                        for item in sorted(candidates, key=lambda item: item[:2])
                    ],
                    "solution_count": len(candidates),
                    "continuity_cost": continuity_cost,
                    "minimum_joint_limit_margin_rad": -negative_margin,
                }
            )
        return records

    def nearest_cached_joint_candidate(
        self,
        joint_names,
        joint_positions,
        candidates,
    ):
        """Select a cached IK branch nearest to the measured joint state."""
        reference_by_name = dict(zip(joint_names, joint_positions))
        reference = np.asarray(
            [reference_by_name[name] for name in self.joint_names],
            dtype=np.float64,
        )
        ranked = []
        for candidate in candidates:
            if len(candidate) != len(self.joint_names):
                continue
            adjusted = np.asarray(
                [
                    nearest_equivalent_angle(
                        candidate[index],
                        reference[index],
                        *self.joint_limits[name],
                    )
                    for index, name in enumerate(self.joint_names)
                ],
                dtype=np.float64,
            )
            margin = min(
                min(adjusted[index] - lower, upper - adjusted[index])
                for index, name in enumerate(self.joint_names)
                for lower, upper in [self.joint_limits[name]]
            )
            ranked.append(
                (
                    float(np.sum(np.square(adjusted - reference))),
                    -float(margin),
                    adjusted,
                )
            )
        if not ranked:
            return None
        selected = min(ranked, key=lambda item: item[:2])[2]
        selected_by_name = dict(zip(self.joint_names, selected))
        return [float(selected_by_name[name]) for name in joint_names]

    def batch_pose_reachability(
        self,
        joint_names,
        joint_positions,
        target_positions,
        target_quaternions_wxyz,
    ):
        """Compatibility wrapper returning only batch IK reachability."""
        return [
            bool(record["success"])
            for record in self.batch_pose_solutions(
                joint_names,
                joint_positions,
                target_positions,
                target_quaternions_wxyz,
            )
        ]

    @_serialized_motion_gen
    def batch_continuous_goal_pairs(
        self,
        joint_names,
        joint_positions,
        target_positions,
        target_quaternions_wxyz,
        continuation_positions,
        continuation_quaternions_wxyz,
        return_seeds=16,
    ):
        """Solve axial-roll pregrasp/contact pairs in two GPU batches."""
        from curobo.types.math import Pose

        targets = np.asarray(target_positions, dtype=np.float64)
        target_quaternions = np.asarray(
            target_quaternions_wxyz, dtype=np.float64
        )
        continuations = np.asarray(continuation_positions, dtype=np.float64)
        continuation_quaternions = np.asarray(
            continuation_quaternions_wxyz, dtype=np.float64
        )
        pose_count = len(targets)
        if targets.shape != (pose_count, 3) or continuations.shape != (
            pose_count,
            3,
        ):
            raise ValueError("target and continuation positions must be (N, 3)")
        if target_quaternions.shape != (
            pose_count,
            4,
        ) or continuation_quaternions.shape != (pose_count, 4):
            raise ValueError("target and continuation quaternions must be (N, 4)")
        if pose_count == 0:
            return []

        start = self.joint_state(joint_names, joint_positions)
        retract = start.position.repeat(pose_count, 1)
        seeds = retract.unsqueeze(1)

        def solve_batch(positions, quaternions):
            result = self.motion_gen.ik_solver.solve_batch(
                Pose(
                    position=self.tensor_args.to_device(positions),
                    quaternion=self.tensor_args.to_device(quaternions),
                ),
                retract_config=retract,
                seed_config=seeds,
                return_seeds=int(return_seeds),
            )
            success = np.asarray(result.success.detach().cpu().numpy())
            solutions = np.asarray(result.solution.detach().cpu().numpy())
            if success.ndim == 1:
                success = (
                    success[None, :]
                    if pose_count == 1
                    else success[:, None]
                )
            if solutions.ndim == 2:
                solutions = (
                    solutions[None, :, :]
                    if pose_count == 1
                    else solutions[:, None, :]
                )
            return success, solutions

        target_success, target_solutions = solve_batch(targets, target_quaternions)
        continuation_success, continuation_solutions = solve_batch(
            continuations, continuation_quaternions
        )
        reference = start.position[0].detach().cpu().numpy().astype(np.float64)
        elbow_index = self.joint_names.index(self.elbow_joint_name)
        records = []
        for pose_index in range(pose_count):
            target_indices = np.flatnonzero(target_success[pose_index])
            continuation_indices = np.flatnonzero(
                continuation_success[pose_index]
            )
            paired = []
            for target_index in target_indices:
                target_values = target_solutions[
                    pose_index, target_index
                ].astype(np.float64)
                adjusted_target = np.asarray(
                    [
                        nearest_equivalent_angle(
                            target_values[index],
                            reference[index],
                            *self.joint_limits[name],
                        )
                        for index, name in enumerate(self.joint_names)
                    ]
                )
                continuation_candidates = []
                for continuation_index in continuation_indices:
                    continuation_values = continuation_solutions[
                        pose_index, continuation_index
                    ].astype(np.float64)
                    adjusted_continuation = np.asarray(
                        [
                            nearest_equivalent_angle(
                                continuation_values[index],
                                adjusted_target[index],
                                *self.joint_limits[name],
                            )
                            for index, name in enumerate(self.joint_names)
                        ]
                    )
                    continuation_candidates.append(
                        (
                            float(
                                np.sum(
                                    np.square(
                                        adjusted_continuation - adjusted_target
                                    )
                                )
                            ),
                            adjusted_continuation,
                        )
                    )
                if not continuation_candidates:
                    continue
                continuation_cost, adjusted_continuation = min(
                    continuation_candidates, key=lambda item: item[0]
                )
                continuity_cost = float(
                    np.sum(np.square(adjusted_target - reference))
                )
                minimum_margin = min(
                    min(adjusted_target[index] - lower, upper - adjusted_target[index])
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                )
                limit_penalty = max(0.0, 0.08 - minimum_margin) * 1000.0
                score = continuity_cost + 2.0 * continuation_cost + limit_penalty
                paired.append(
                    (
                        score,
                        {
                            "success": True,
                            "joint_positions": adjusted_target.tolist(),
                            "contact_joint_positions": adjusted_continuation.tolist(),
                            "solution_count": int(len(target_indices)),
                            "continuation_solution_count": int(
                                len(continuation_indices)
                            ),
                            "continuity_cost": continuity_cost,
                            "continuation_cost": continuation_cost,
                            "minimum_joint_limit_margin_rad": float(minimum_margin),
                            "limit_penalty": float(limit_penalty),
                            "elbow_abs_rad": float(abs(adjusted_target[elbow_index])),
                            "ik_score": float(score),
                        },
                    )
                )
            if paired:
                ordered_pairs = [
                    record for _, record in sorted(paired, key=lambda item: item[0])
                ]
                selected = dict(ordered_pairs[0])
                selected["pair_candidates"] = ordered_pairs
                records.append(selected)
            else:
                records.append(
                    {
                        "success": False,
                        "joint_positions": None,
                        "contact_joint_positions": None,
                        "solution_count": int(len(target_indices)),
                        "continuation_solution_count": int(
                            len(continuation_indices)
                        ),
                        "continuity_cost": float("inf"),
                        "continuation_cost": float("inf"),
                        "minimum_joint_limit_margin_rad": float("-inf"),
                        "limit_penalty": float("inf"),
                        "elbow_abs_rad": None,
                        "ik_score": float("inf"),
                    }
                )
        return records

    @_serialized_motion_gen
    def analytic_batch_continuous_goal_pairs(
        self,
        joint_names,
        joint_positions,
        target_positions,
        target_quaternions_wxyz,
        continuation_positions,
        continuation_quaternions_wxyz,
        fallback_to_numerical=True,
    ):
        """Solve pose pairs analytically, then batch-check endpoint collisions."""
        if self.robot_family not in {"ur10", "piper"}:
            return self.batch_continuous_goal_pairs(
                joint_names,
                joint_positions,
                target_positions,
                target_quaternions_wxyz,
                continuation_positions,
                continuation_quaternions_wxyz,
            )
        targets = np.asarray(target_positions, dtype=np.float64)
        target_quaternions = np.asarray(target_quaternions_wxyz, dtype=np.float64)
        continuations = np.asarray(continuation_positions, dtype=np.float64)
        continuation_quaternions = np.asarray(
            continuation_quaternions_wxyz, dtype=np.float64
        )
        pose_count = len(targets)
        if targets.shape != (pose_count, 3) or continuations.shape != (pose_count, 3):
            raise ValueError("target and continuation positions must be (N, 3)")
        if target_quaternions.shape != (pose_count, 4) or continuation_quaternions.shape != (pose_count, 4):
            raise ValueError("target and continuation quaternions must be (N, 4)")
        if pose_count == 0:
            return []

        start = self.joint_state(joint_names, joint_positions)
        reference = start.position[0].detach().cpu().numpy().astype(np.float64)
        elbow_index = self.joint_names.index(self.elbow_joint_name)

        def adjusted_solutions(raw, local_reference):
            adjusted = []
            for values in raw:
                candidate = np.asarray(
                    [
                        nearest_equivalent_angle(
                            values[index],
                            local_reference[index],
                            *self.joint_limits[name],
                        )
                        for index, name in enumerate(self.joint_names)
                    ],
                    dtype=np.float64,
                )
                if all(
                    lower - 1.0e-9 <= candidate[index] <= upper + 1.0e-9
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                ):
                    adjusted.append(candidate)
            return adjusted

        if self.robot_family == "piper":
            from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch

            all_raw_sets = inverse_suction_batch(
                np.concatenate([targets, continuations], axis=0),
                np.concatenate(
                    [target_quaternions, continuation_quaternions], axis=0
                ),
                reference,
            )
            target_raw_sets = all_raw_sets[:pose_count]
            continuation_raw_sets = all_raw_sets[pose_count:]
            solver_name = "piper_ikfast"
        else:
            from isaaclab_pipeline.ur10_analytic_ik import inverse_suction

            target_raw_sets = [
                inverse_suction(
                    position,
                    quaternion,
                    q6_des=float(reference[-1]),
                )
                for position, quaternion in zip(targets, target_quaternions)
            ]
            continuation_raw_sets = [
                inverse_suction(
                    position,
                    quaternion,
                    q6_des=float(reference[-1]),
                )
                for position, quaternion in zip(
                    continuations, continuation_quaternions
                )
            ]
            solver_name = "ur10_closed_form"
        target_sets = [
            adjusted_solutions(raw, reference) for raw in target_raw_sets
        ]
        continuation_sets = [
            adjusted_solutions(raw, reference) for raw in continuation_raw_sets
        ]

        flat_states = []
        state_locations = []
        for kind, solution_sets in (
            ("target", target_sets),
            ("continuation", continuation_sets),
        ):
            for pose_index, solutions in enumerate(solution_sets):
                for solution_index, solution in enumerate(solutions):
                    state_locations.append((kind, pose_index, solution_index))
                    flat_states.append(solution)
        feasible_locations = set()
        if flat_states:
            validity = self.check_states(self.joint_names, flat_states)
            feasible_locations = {
                location
                for location, valid in zip(state_locations, validity)
                if valid
            }

        records = []
        failed_indices = []
        for pose_index, (target_set, continuation_set) in enumerate(
            zip(target_sets, continuation_sets)
        ):
            valid_targets = [
                item
                for index, item in enumerate(target_set)
                if ("target", pose_index, index) in feasible_locations
            ]
            valid_continuations = [
                item
                for index, item in enumerate(continuation_set)
                if ("continuation", pose_index, index) in feasible_locations
            ]
            paired = []
            for target_values in valid_targets:
                continuation_candidates = []
                for values in valid_continuations:
                    adjusted = np.asarray(
                        [
                            nearest_equivalent_angle(
                                values[index],
                                target_values[index],
                                *self.joint_limits[name],
                            )
                            for index, name in enumerate(self.joint_names)
                        ]
                    )
                    continuation_candidates.append(
                        (
                            float(np.sum(np.square(adjusted - target_values))),
                            adjusted,
                        )
                    )
                if not continuation_candidates:
                    continue
                continuation_cost, continuation_values = min(
                    continuation_candidates, key=lambda item: item[0]
                )
                continuity_cost = float(
                    np.sum(np.square(target_values - reference))
                )
                minimum_margin = min(
                    min(target_values[index] - lower, upper - target_values[index])
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                )
                limit_penalty = max(0.0, 0.08 - minimum_margin) * 1000.0
                score = continuity_cost + 2.0 * continuation_cost + limit_penalty
                paired.append(
                    (
                        score,
                        {
                            "success": True,
                            "joint_positions": target_values.tolist(),
                            "contact_joint_positions": continuation_values.tolist(),
                            "solution_count": len(valid_targets),
                            "continuation_solution_count": len(valid_continuations),
                            "analytic_solution_count": len(target_set),
                            "analytic_continuation_solution_count": len(continuation_set),
                            "continuity_cost": continuity_cost,
                            "continuation_cost": continuation_cost,
                            "minimum_joint_limit_margin_rad": float(minimum_margin),
                            "limit_penalty": float(limit_penalty),
                            "elbow_abs_rad": float(abs(target_values[elbow_index])),
                            "ik_score": float(score),
                            "ik_solver": solver_name,
                            "numeric_fallback": False,
                        },
                    )
                )
            if paired:
                acceleration = getattr(self, 'motion_reference_acceleration_limits', None)
                speed = getattr(self, 'motion_reference_speed_limits', None)
                if self.robot_family == 'piper' and acceleration is not None and speed is not None:
                    from isaaclab_pipeline.motion_profiles import joint_travel_time_hint
                    for _, record in paired:
                        estimate = (
                            joint_travel_time_hint(reference, record['joint_positions'], speed, acceleration)
                            + joint_travel_time_hint(record['joint_positions'], record['contact_joint_positions'],
                                                     speed, acceleration)
                        )
                        record['estimated_approach_time_s'] = estimate
                        record['execution_time_score'] = estimate + record['limit_penalty']
                ordered_pairs = [
                    record for _, record in sorted(paired, key=lambda item: (
                        item[1].get('execution_time_score', item[0]), item[0]))
                ]
                selected = dict(ordered_pairs[0])
                selected["pair_candidates"] = ordered_pairs
                records.append(selected)
            else:
                failed_indices.append(pose_index)
                records.append(
                    {
                        "success": False,
                        "joint_positions": None,
                        "contact_joint_positions": None,
                        "solution_count": len(valid_targets),
                        "continuation_solution_count": len(valid_continuations),
                        "analytic_solution_count": len(target_set),
                        "analytic_continuation_solution_count": len(continuation_set),
                        "continuity_cost": float("inf"),
                        "continuation_cost": float("inf"),
                        "minimum_joint_limit_margin_rad": float("-inf"),
                        "limit_penalty": float("inf"),
                        "elbow_abs_rad": None,
                        "ik_score": float("inf"),
                        "ik_solver": solver_name,
                        "numeric_fallback": False,
                        "pair_candidates": [],
                    }
                )

        # UR10 v4 retains its established bounded fallback. Piper analytic mode
        # must not silently become a numerical solve when a pose is outside
        # its workspace; the Scene 2 layout is corrected instead.
        if fallback_to_numerical and self.robot_family == "ur10" and failed_indices:
            fallback_records = self.batch_continuous_goal_pairs(
                joint_names,
                joint_positions,
                targets[failed_indices],
                target_quaternions[failed_indices],
                continuations[failed_indices],
                continuation_quaternions[failed_indices],
            )
            for pose_index, fallback_record in zip(
                failed_indices, fallback_records
            ):
                if fallback_record.get("success"):
                    fallback_record = dict(fallback_record)
                    fallback_record["ik_solver"] = "curobo_numeric_fallback"
                    fallback_record["numeric_fallback"] = True
                    records[pose_index] = fallback_record
        return records

    @_serialized_motion_gen
    def plan_joint_goal_candidates_interpolated(
        self,
        joint_names,
        joint_positions,
        goal_candidates,
        minimum_duration_s=1.0,
        maximum_joint_speed_rad_s=1.5,
        interpolation_dt=0.02,
        collision_sample_count=24,
    ):
        """Select a collision-free direct path across analytic IK branches.

        ``goal_candidates`` must already be ranked by the analytic solver. All
        direct paths are collision checked in one cuRobo rollout, preserving the
        first valid branch without invoking numerical IK or trajopt.
        """
        start = self.joint_state(joint_names, joint_positions)
        start_values = start.position[0].detach().cpu().numpy().astype(np.float64)
        candidate_paths = []
        sampled_positions = []
        sampled_owners = []
        for candidate_index, raw_goal in enumerate(goal_candidates):
            goal_by_name = dict(zip(joint_names, raw_goal))
            goal_values = np.asarray(
                [
                    nearest_equivalent_angle(
                        float(goal_by_name[name]),
                        float(start_values[index]),
                        *self.joint_limits[name],
                    )
                    for index, name in enumerate(self.joint_names)
                ],
                dtype=np.float64,
            )
            if any(
                not (lower - 1.0e-9 <= goal_values[index] <= upper + 1.0e-9)
                for index, name in enumerate(self.joint_names)
                for lower, upper in [self.joint_limits[name]]
            ):
                continue
            delta = goal_values - start_values
            duration = max(
                float(minimum_duration_s),
                1.875
                * float(np.max(np.abs(delta)))
                / float(maximum_joint_speed_rad_s),
            )
            sample_count = max(
                2, int(math.ceil(duration / float(interpolation_dt))) + 1
            )
            progress = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
            phase = progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)
            phase_velocity = (
                30.0 * progress**2
                - 60.0 * progress**3
                + 30.0 * progress**4
            ) / duration
            positions = start_values[None] + phase[:, None] * delta[None]
            velocities = phase_velocity[:, None] * delta[None]
            check_indices = np.unique(
                np.linspace(
                    0,
                    sample_count - 1,
                    min(sample_count, int(collision_sample_count)),
                    dtype=int,
                )
            )
            sampled_positions.extend(positions[check_indices])
            sampled_owners.extend([candidate_index] * len(check_indices))
            candidate_paths.append(
                (candidate_index, goal_values, positions, velocities)
            )

        if not candidate_paths:
            return PlannedTrajectory(
                False,
                "ANALYTIC_INTERPOLATED_NO_GOAL_CANDIDATES",
                self.joint_names,
                ik_candidates=[],
            )
        valid_samples = self.check_states(
            self.joint_names, np.asarray(sampled_positions, dtype=np.float64)
        )
        invalid_owners = {
            owner
            for owner, valid in zip(sampled_owners, valid_samples)
            if not valid
        }
        released_name = getattr(self, "release_departure_obstacle", None)
        if released_name is not None:
            pending = [(owner, positions) for owner, _, positions, _ in candidate_paths
                       if owner in invalid_owners]
            reports = self.check_release_departures(
                self.joint_names, [positions for _, positions in pending], released_name)
            for (owner, _), report in zip(pending, reports):
                if report['passed']:
                    invalid_owners.remove(owner)
        diagnostics = [
            {
                "candidate_index": int(candidate_index),
                "collision_free": bool(candidate_index not in invalid_owners),
            }
            for candidate_index, _, _, _ in candidate_paths
        ]
        for candidate_index, goal_values, positions, velocities in candidate_paths:
            if candidate_index in invalid_owners:
                continue
            return PlannedTrajectory(
                True,
                "ANALYTIC_BRANCH_INTERPOLATED_COLLISION_FREE",
                self.joint_names,
                positions=positions,
                velocities=velocities,
                selected_goal=goal_values,
                ik_candidates=[
                    *diagnostics,
                    {"selected_candidate_index": int(candidate_index)},
                ],
                interpolation_dt=float(interpolation_dt),
            )
        if released_name is not None:
            for _, goal_values, _, _ in candidate_paths[:4]:
                departure = self._blended_release_departure(
                    self.joint_names, start_values, goal_values, released_name,
                    maximum_joint_speed_rad_s, interpolation_dt)
                if departure is not None:
                    return departure
        return PlannedTrajectory(
            False,
            "ANALYTIC_INTERPOLATED_ALL_BRANCHES_COLLIDE",
            self.joint_names,
            ik_candidates=diagnostics,
        )

    @_serialized_motion_gen
    def plan_release_departure_to_goal(self, names, start, goal, obstacle, speed, dt,
                                      collision_positions=None):
        """Repair only a departure curve, retaining the already selected IK endpoint."""
        start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
        limits = np.asarray([self.joint_limits[name] for name in names])
        if (start.shape != goal.shape or start.shape != (len(names),)
                or not np.isfinite(start).all() or not np.isfinite(goal).all()
                or not np.isfinite(speed) or speed <= 0. or not np.isfinite(dt) or dt <= 0.
                or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1])
                or obstacle is None):
            return PlannedTrajectory(False, 'INVALID_RELEASE_REPAIR_INPUT', tuple(names))
        result = (self._blended_release_departure(names, start, goal, obstacle, speed, dt)
                  if collision_positions is None else self._blended_release_departure(
                      names, start, goal, obstacle, speed, dt, collision_positions=collision_positions))
        if result is None:
            return PlannedTrajectory(False, 'NO_CHECKED_RELEASE_REPAIR', tuple(names))
        return result

    def _blended_release_departure(self, names, start, goal, obstacle, speed, dt,
                                  collision_positions=None):
        """One continuous checked curve, with an initially separating tangent."""
        position, quaternion = self.tcp_pose(names, start)
        destination, _ = self.tcp_pose(names, goal)
        direction = np.asarray(destination) - position
        direction[2] = 0.
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        inward = -np.asarray(position, dtype=float).copy()
        inward[2] = 0.
        inward /= max(float(np.linalg.norm(inward)), 1e-8)
        # Preserve the ordinary separating path first. At the reach boundary,
        # its upward IK can be impossible although the next grasp is reachable.
        # A bounded inward tangent is another continuous curve, not a stop or
        # collision exemption; all robot links still obey monotonic contact exit.
        for phase, tangent, heights in (
                ('toward_goal', direction, (.02, .04, .06, .08, .10)),
                ('inward_reach_fallback', inward, (0., .005, .01, .015, .02))):
            curves = []
            for height, degree in [(h, 3) for h in heights] + [(h, 5) for h in heights]:
                via = np.asarray(position) + tangent * .025 + [0., 0., height]
                candidates = self.analytic_goal_candidates(names, start, via, quaternion)
                for record in candidates[:2]:
                    control = np.asarray(start) + 3. * (np.asarray(record["joint_positions"]) - start)
                    limits = np.asarray([self.joint_limits[name] for name in names])
                    if np.any(control < limits[:, 0]) or np.any(control > limits[:, 1]):
                        continue
                    second_control = 2. * control - start
                    if degree == 5 and (np.any(second_control < limits[:, 0])
                                        or np.any(second_control > limits[:, 1])):
                        continue
                    duration = max(.1, 1.875 * float(np.max(np.abs(goal - start))) / speed)
                    count = max(64, int(math.ceil(duration / dt)) + 1)
                    u = np.linspace(0., 1., count)[:, None]
                    if degree == 3:
                        rows = (1-u)**3 * start + 3*(1-u)**2*u*control + (3*(1-u)*u*u + u**3)*goal
                    else:
                        rows = ((1-u)**5 * start + 5*(1-u)**4*u*control
                                + 10*(1-u)**3*u*u*second_control
                                + (10*(1-u)**2*u**3 + 5*(1-u)*u**4 + u**5)*goal)
                    curves.append((height, degree, rows))
            reports = self.check_release_departures(
                names, [collision_positions(rows) if collision_positions is not None else rows
                        for _, _, rows in curves], obstacle, first_valid_only=True)
            for (height, degree, rows), report in zip(curves, reports):
                if hasattr(self, "release_departure_reports"):
                    self.release_departure_reports.append({
                        "height_m": height, "degree": degree, "tangent_phase": phase, **report})
                if report['passed']:
                    return PlannedTrajectory(True, "CHECKED_CONTINUOUS_RELEASE_DEPARTURE", names,
                        positions=rows, velocities=np.gradient(rows, dt, axis=0),
                        selected_goal=goal, interpolation_dt=dt)
            if phase == 'toward_goal' and getattr(self, 'robot_family', None) == 'piper':
                gradient = self._gradient_release_departure(
                    names, start, goal, obstacle, dt, collision_positions)
                if gradient is not None:
                    return gradient
        return None

    @_serialized_motion_gen
    def _gradient_release_departure(self, names, start, goal, obstacle, dt, collision_positions=None):
        """Propose an initially separating curve without changing the selected grasp."""
        from curobo.types.state import JointState
        from isaaclab_pipeline.release_tangents import fixed_face_gradients, gradient_departure_candidates
        if getattr(self, '_attached_payload_box', None) is not None:
            return None
        checker = self.motion_gen.world_collision
        if obstacle not in checker._env_obbs_names[0]:
            return None
        index = checker._env_obbs_names[0].index(obstacle)
        dimensions, inverse = [t[0,index].detach().cpu().numpy().copy()
                               for t in checker._cube_tensor_list[:2]]
        epsilon = 1.e-4
        queries = np.vstack([start, start+np.eye(len(start))*epsilon,
                             start-np.eye(len(start))*epsilon])
        order = [names.index(name) for name in self.joint_names]
        state = JointState.from_position(self.tensor_args.to_device(
            np.ascontiguousarray(queries[:,order])).contiguous(), joint_names=list(self.joint_names))
        samples = self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
        links = self.motion_gen.kinematics.kinematics_config.link_sphere_idx_map.detach().cpu().numpy()
        # Perturbation rows, unlike FK columns, already follow caller joint order.
        gradients = fixed_face_gradients(samples, links, inverse, dimensions, epsilon)
        limits = np.asarray([self.joint_limits[name] for name in names])
        candidates = gradient_departure_candidates(start, goal, limits, gradients)
        if not candidates:
            return None
        reports = self.check_release_departures(names,
            [collision_positions(c['positions']) if collision_positions is not None else c['positions']
             for c in candidates], obstacle, first_valid_only=True)
        for candidate, report in zip(candidates,reports):
            if hasattr(self, 'release_departure_reports'):
                self.release_departure_reports.append({
                    'tangent_phase': 'fixed_face_gradient', 'degree': candidate['degree'],
                    'weight': candidate['weight'], 'separation': candidate['separation'], **report})
            if report['passed']:
                rows = candidate['positions']
                return PlannedTrajectory(True, 'CHECKED_GRADIENT_RELEASE_DEPARTURE', names,
                    positions=rows, velocities=np.gradient(rows,dt,axis=0), selected_goal=goal,
                    interpolation_dt=dt)
        return None

    @_serialized_motion_gen
    def checked_complete_approach(self, approach, contact, released_name, contact_obstacles,
                                  interpolation, measured_start=None, speed=5.):
        """Validate/repair the executed approach fit without changing its grasp."""
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples

        names = approach.joint_names
        if (not approach.success or not contact.success or approach.positions is None
                or contact.positions is None or tuple(names) != tuple(contact.joint_names)):
            return None, {'passed': False, 'reason': 'incompatible_approach_contact'}
        tail = np.asarray(contact.positions)[1:]
        def samples(rows, include_measured=True):
            values = source_cubic_collision_samples(np.vstack([rows, tail]), interpolation=interpolation)
            if measured_start is not None and include_measured:
                start = np.asarray(measured_start)
                values = np.vstack([start, .5*(start+values[0]), values])
            return values
        checker = self.motion_gen.world_collision
        flags = checker._cube_tensor_list[2][0].detach().cpu().numpy()
        previous = [(name, bool(flags[i])) for i, name in enumerate(checker._env_obbs_names[0])
                    if name in contact_obstacles]
        old_release = getattr(self, 'release_departure_obstacle', None)
        self.set_obstacle_states([(name, False) for name, _ in previous])
        self.release_departure_obstacle = released_name
        try:
            # The actual lead-in and nominal execution must pass separately:
            # a deeper measured start cannot enlarge the nominal contact allowance.
            original = self.check_execution_curve(names, samples(approach.positions, False), contact_obstacles)
            report = {'passed': bool(original['passed']), 'original_curve': original,
                      'interpolation': interpolation, 'complete_contact_tail_checked': True,
                      'repair_attempted': False}
            if original['passed'] and measured_start is not None:
                # A strict nominal native proof plus a strict three-row prefix
                # proof covers their union under this method's held world lock.
                # Contact-separation proofs are not interchangeable this way.
                prefix_clear = False
                if original.get('other_obstacles_and_self_checked') is True:
                    start = np.asarray(measured_start)
                    first = np.asarray(approach.positions[0])
                    prefix_clear = bool(all(self.check_states(
                        names, np.vstack([start, .5*(start+first), first]))))
                lead = ({'passed': True, 'nominal_native_proof_reused': True,
                         'lead_sample_count': 3, 'other_obstacles_and_self_checked': True}
                        if prefix_clear else self.check_execution_curve(
                            names, samples(approach.positions), contact_obstacles))
                report.update(passed=bool(lead['passed']), measured_lead_check=lead)
            if report['passed']:
                return approach, report
            if released_name is None:
                return None, report
            report['repair_attempted'] = True
            start = approach.positions[0] if measured_start is None else measured_start
            repaired = self.plan_release_departure_to_goal(
                names, start, approach.positions[-1], released_name, speed,
                approach.interpolation_dt, collision_positions=lambda q: samples(q, False))
            report['repair_status'] = repaired.status
            if not repaired.success:
                return None, report
            proof = self.check_execution_curve(names, samples(repaired.positions, False), contact_obstacles)
            report.update(passed=bool(proof['passed']), repaired_curve=proof,
                          preserves_selected_grasp_and_contact=True)
            return (repaired if proof['passed'] else None), report
        finally:
            self.release_departure_obstacle = old_release
            self.set_obstacle_states(previous)

    @_serialized_motion_gen
    def solve_continuous_goal(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
        continuation_position=None,
        continuation_quaternion_wxyz=None,
        return_seeds=24,
        elbow_singularity_weight=0.0,
    ):
        if self.robot_family == "piper":
            start = self.joint_state(joint_names, joint_positions)
            if (
                continuation_position is not None
                and continuation_quaternion_wxyz is not None
            ):
                pair = self.analytic_batch_continuous_goal_pairs(
                    joint_names,
                    joint_positions,
                    [target_position],
                    [target_quaternion_wxyz],
                    [continuation_position],
                    [continuation_quaternion_wxyz],
                    fallback_to_numerical=False,
                )[0]
                if not pair["success"]:
                    return start, None, [pair]
                record = {
                    **pair,
                    "continuation_joint_positions": pair[
                        "contact_joint_positions"
                    ],
                    "score": pair["ik_score"],
                }
                selected = self.tensor_args.to_device(
                    [record["joint_positions"]]
                )
                return start, selected, [record]

            records = self.analytic_goal_candidates(
                joint_names,
                joint_positions,
                target_position,
                target_quaternion_wxyz,
            )
            if elbow_singularity_weight:
                for record in records:
                    penalty = float(elbow_singularity_weight) * max(
                        0.0, 0.35 - float(record["elbow_abs_rad"])
                    ) ** 2
                    record["elbow_singularity_penalty"] = penalty
                    record["score"] += penalty
                records.sort(key=lambda item: item["score"])
            if not records:
                return start, None, []
            selected = self.tensor_args.to_device(
                [records[0]["joint_positions"]]
            )
            return start, selected, records

        start = self.joint_state(joint_names, joint_positions)
        reference = start.position[0]
        seed = start.position.unsqueeze(1)
        result = self.motion_gen.ik_solver.solve_single(
            self._pose(target_position, target_quaternion_wxyz),
            retract_config=start.position,
            seed_config=seed,
            return_seeds=return_seeds,
        )
        solutions = result.solution[0][result.success[0]]
        if len(solutions) == 0:
            return start, None, []

        continuation = None
        if continuation_position is not None and continuation_quaternion_wxyz is not None:
            continuation_result = self.motion_gen.ik_solver.solve_single(
                self._pose(continuation_position, continuation_quaternion_wxyz),
                retract_config=start.position,
                seed_config=seed,
                return_seeds=return_seeds,
            )
            continuation = continuation_result.solution[0][continuation_result.success[0]]

        records = []
        for source_index, solution in enumerate(solutions):
            values = solution.detach().cpu().numpy().astype(np.float64)
            reference_values = reference.detach().cpu().numpy().astype(np.float64)
            adjusted = np.asarray(
                [
                    nearest_equivalent_angle(
                        values[index],
                        reference_values[index],
                        *self.joint_limits[name],
                    )
                    for index, name in enumerate(self.joint_names)
                ]
            )
            continuity_cost = float(np.sum(np.square(adjusted - reference_values)))
            margins = [
                min(adjusted[index] - lower, upper - adjusted[index])
                for index, name in enumerate(self.joint_names)
                for lower, upper in [self.joint_limits[name]]
            ]
            continuation_cost = 0.0
            continuation_joint_positions = None
            if continuation is not None and len(continuation):
                continuation_values = continuation.detach().cpu().numpy().astype(np.float64)
                local_costs = []
                for row in continuation_values:
                    row_adjusted = np.asarray(
                        [
                            nearest_equivalent_angle(
                                row[index], adjusted[index], *self.joint_limits[name]
                            )
                            for index, name in enumerate(self.joint_names)
                        ]
                    )
                    local_costs.append(
                        (
                            float(np.sum(np.square(row_adjusted - adjusted))),
                            row_adjusted,
                        )
                    )
                continuation_cost, continuation_selected = min(
                    local_costs, key=lambda item: item[0]
                )
                continuation_joint_positions = continuation_selected.tolist()
            minimum_margin = float(min(margins))
            limit_penalty = max(0.0, 0.08 - minimum_margin) * 1000.0
            elbow_index = self.joint_names.index(self.elbow_joint_name)
            elbow_abs_rad = float(abs(adjusted[elbow_index]))
            elbow_singularity_penalty = float(elbow_singularity_weight) * max(
                0.0, 0.35 - elbow_abs_rad
            ) ** 2
            score = (
                continuity_cost
                + 2.0 * continuation_cost
                + limit_penalty
                + elbow_singularity_penalty
            )
            records.append(
                {
                    "source_index": source_index,
                    "joint_positions": adjusted.tolist(),
                    "continuity_cost": continuity_cost,
                    "continuation_cost": continuation_cost,
                    "continuation_joint_positions": continuation_joint_positions,
                    "minimum_joint_limit_margin_rad": minimum_margin,
                    "limit_penalty": limit_penalty,
                    "elbow_abs_rad": elbow_abs_rad,
                    "elbow_singularity_penalty": elbow_singularity_penalty,
                    "score": score,
                }
            )
        records.sort(key=lambda item: item["score"])
        selected = self.tensor_args.to_device([records[0]["joint_positions"]])
        return start, selected, records

    @_serialized_motion_gen
    def analytic_goal_candidates(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
    ):
        """Return continuity-ranked analytic goals without a second rollout.

        The caller must collision-check the complete path before execution. This
        method deliberately avoids endpoint rollout because the interpolated
        planner includes both endpoints in its batched path validation.
        """
        if self.robot_family not in {"ur10", "piper"}:
            return []

        start = self.joint_state(joint_names, joint_positions)
        reference = start.position[0].detach().cpu().numpy().astype(np.float64)
        if self.robot_family == "piper":
            from isaaclab_pipeline.piper_analytic_ik import inverse_suction

            raw_solutions = inverse_suction(
                target_position, target_quaternion_wxyz, reference
            )
            solver_name = "piper_ikfast"
        else:
            from isaaclab_pipeline.ur10_analytic_ik import inverse_suction

            raw_solutions = inverse_suction(
                target_position,
                target_quaternion_wxyz,
                q6_des=float(reference[-1]),
            )
            solver_name = "ur10_closed_form"
        records = []
        elbow_index = self.joint_names.index(self.elbow_joint_name)
        for values in raw_solutions:
            adjusted = np.asarray(
                [
                    nearest_equivalent_angle(
                        values[index],
                        reference[index],
                        *self.joint_limits[name],
                    )
                    for index, name in enumerate(self.joint_names)
                ],
                dtype=np.float64,
            )
            if not all(
                lower - 1.0e-9 <= adjusted[index] <= upper + 1.0e-9
                for index, name in enumerate(self.joint_names)
                for lower, upper in [self.joint_limits[name]]
            ):
                continue
            continuity_cost = float(np.sum(np.square(adjusted - reference)))
            minimum_margin = float(
                min(
                    min(adjusted[index] - lower, upper - adjusted[index])
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                )
            )
            limit_penalty = max(0.0, 0.08 - minimum_margin) * 1000.0
            records.append(
                {
                    "success": True,
                    "joint_positions": adjusted.tolist(),
                    "continuity_cost": continuity_cost,
                    "minimum_joint_limit_margin_rad": minimum_margin,
                    "limit_penalty": float(limit_penalty),
                    "elbow_abs_rad": float(abs(adjusted[elbow_index])),
                    "score": continuity_cost + limit_penalty,
                    "ik_solver": solver_name,
                    "numeric_fallback": False,
                }
            )
        records.sort(key=lambda item: item["score"])
        return records

    @_serialized_motion_gen
    def analytic_batch_goal_candidates(
        self,
        joint_names,
        joint_positions,
        target_positions,
        target_quaternions_wxyz,
    ):
        """Return collision-valid analytic branches for each target pose."""
        if self.robot_family != "piper":
            return [
                self.analytic_goal_candidates(
                    joint_names,
                    joint_positions,
                    position,
                    quaternion,
                )
                for position, quaternion in zip(
                    target_positions, target_quaternions_wxyz
                )
            ]

        from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch

        positions = np.asarray(target_positions, dtype=np.float64)
        quaternions = np.asarray(target_quaternions_wxyz, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError("target_positions must have shape (N, 3)")
        if quaternions.shape != (len(positions), 4):
            raise ValueError("target_quaternions_wxyz must have shape (N, 4)")
        start = self.joint_state(joint_names, joint_positions)
        reference = start.position[0].detach().cpu().numpy().astype(np.float64)
        raw_sets = inverse_suction_batch(positions, quaternions, reference)
        candidates_by_pose = []
        flat_candidates = []
        flat_locations = []
        for pose_index, raw_solutions in enumerate(raw_sets):
            records = []
            for values in raw_solutions:
                adjusted = np.asarray(
                    [
                        nearest_equivalent_angle(
                            values[index],
                            reference[index],
                            *self.joint_limits[name],
                        )
                        for index, name in enumerate(self.joint_names)
                    ],
                    dtype=np.float64,
                )
                if not all(
                    lower - 1.0e-9 <= adjusted[index] <= upper + 1.0e-9
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                ):
                    continue
                margins = [
                    min(adjusted[index] - lower, upper - adjusted[index])
                    for index, name in enumerate(self.joint_names)
                    for lower, upper in [self.joint_limits[name]]
                ]
                continuity_cost = float(np.sum(np.square(adjusted - reference)))
                minimum_margin = float(min(margins))
                limit_penalty = max(0.0, 0.08 - minimum_margin) * 1000.0
                record = {
                    "success": True,
                    "joint_positions": adjusted.tolist(),
                    "continuity_cost": continuity_cost,
                    "minimum_joint_limit_margin_rad": minimum_margin,
                    "limit_penalty": float(limit_penalty),
                    "score": continuity_cost + limit_penalty,
                    "ik_solver": "piper_ikfast",
                }
                flat_locations.append((pose_index, len(records)))
                flat_candidates.append(adjusted)
                records.append(record)
            candidates_by_pose.append(records)

        valid_locations = set()
        if flat_candidates:
            valid_locations = {
                location
                for location, valid in zip(
                    flat_locations,
                    self.check_states(self.joint_names, flat_candidates),
                )
                if valid
            }
        result = []
        for pose_index, records in enumerate(candidates_by_pose):
            valid = [
                record
                for candidate_index, record in enumerate(records)
                if (pose_index, candidate_index) in valid_locations
            ]
            valid.sort(key=lambda item: item["score"])
            result.append(valid)
        return result

    @_serialized_motion_gen
    def plan_pose_continuous(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
        continuation_position=None,
        continuation_quaternion_wxyz=None,
        max_attempts=5,
        timeout=10.0,
    ):
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        start, selected, records = self.solve_continuous_goal(
            joint_names,
            joint_positions,
            target_position,
            target_quaternion_wxyz,
            continuation_position,
            continuation_quaternion_wxyz,
        )
        if selected is None:
            return PlannedTrajectory(False, "IK_FAIL", self.joint_names, ik_candidates=records)
        goal = JointState.from_position(selected, joint_names=list(self.joint_names))
        result = self.motion_gen.plan_single_js(
            start,
            goal,
            MotionGenPlanConfig(
                enable_graph=False,
                enable_graph_attempt=None,
                enable_opt=True,
                max_attempts=max_attempts,
                timeout=timeout,
                use_start_state_as_retract=True,
                enable_finetune_trajopt=True,
            ),
        )
        success = bool(result.success.item())
        if not success:
            return PlannedTrajectory(
                False,
                str(result.status),
                self.joint_names,
                selected_goal=selected[0].detach().cpu().numpy(),
                ik_candidates=records,
            )
        trajectory = result.get_interpolated_plan().get_ordered_joint_state(list(self.joint_names))
        positions = trajectory.position.detach().cpu().numpy()
        velocities = (
            trajectory.velocity.detach().cpu().numpy()
            if trajectory.velocity is not None
            else np.zeros_like(positions)
        )
        positions = np.squeeze(positions)
        velocities = np.squeeze(velocities)
        return PlannedTrajectory(
            True,
            str(result.status),
            self.joint_names,
            positions=positions,
            velocities=velocities,
            selected_goal=selected[0].detach().cpu().numpy(),
            ik_candidates=records,
            interpolation_dt=float(result.interpolation_dt),
        )

    @_serialized_motion_gen
    def plan_joint_positions(
        self,
        joint_names,
        joint_positions,
        goal_positions,
        max_attempts=5,
        timeout=10.0,
        enable_graph=False,
    ):
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        start = self.joint_state(joint_names, joint_positions)
        goal_by_name = dict(zip(joint_names, goal_positions))
        ordered_goal = [float(goal_by_name[name]) for name in self.joint_names]
        goal = JointState.from_position(
            self.tensor_args.to_device([ordered_goal]), joint_names=list(self.joint_names)
        )
        result = self.motion_gen.plan_single_js(
            start,
            goal,
            MotionGenPlanConfig(
                enable_graph=bool(enable_graph),
                enable_graph_attempt=None,
                enable_opt=True,
                max_attempts=max_attempts,
                timeout=timeout,
                use_start_state_as_retract=True,
                enable_finetune_trajopt=True,
            ),
        )
        if not bool(result.success.item()):
            return PlannedTrajectory(False, str(result.status), self.joint_names)
        trajectory = result.get_interpolated_plan().get_ordered_joint_state(list(self.joint_names))
        positions = np.squeeze(trajectory.position.detach().cpu().numpy())
        velocities = (
            np.squeeze(trajectory.velocity.detach().cpu().numpy())
            if trajectory.velocity is not None
            else np.zeros_like(positions)
        )
        return PlannedTrajectory(
            True,
            str(result.status),
            self.joint_names,
            positions=positions,
            velocities=velocities,
            selected_goal=np.asarray(ordered_goal),
            interpolation_dt=float(result.interpolation_dt),
        )

    @_serialized_motion_gen
    def plan_pose_interpolated(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
        continuation_position=None,
        continuation_quaternion_wxyz=None,
        minimum_duration_s=1.0,
        maximum_joint_speed_rad_s=1.5,
        interpolation_dt=0.02,
        collision_sample_count=24,
        allow_start_state_collision=False,
        allow_start_world_collision_escape=False,
        elbow_singularity_weight=0.0,
        selected_goal_positions=None,
        startup_phase_blend=0.0,
    ):
        """Build a smooth joint path to a continuous collision-free IK goal.

        ``startup_phase_blend`` mixes the default quintic phase with a cubic
        smoothstep phase. Both retain zero endpoint velocity, while the cubic
        component makes short escape motions visibly start sooner without
        raising the conservative duration or changing the geometric path.
        """
        if selected_goal_positions is None:
            start, selected, records = self.solve_continuous_goal(
                joint_names,
                joint_positions,
                target_position,
                target_quaternion_wxyz,
                continuation_position,
                continuation_quaternion_wxyz,
                elbow_singularity_weight=elbow_singularity_weight,
            )
        else:
            start = self.joint_state(joint_names, joint_positions)
            selected_by_name = dict(zip(joint_names, selected_goal_positions))
            reference_values = (
                start.position[0].detach().cpu().numpy().astype(np.float64)
            )
            selected_values = [
                nearest_equivalent_angle(
                    float(selected_by_name[name]),
                    float(reference_values[index]),
                    *self.joint_limits[name],
                )
                for index, name in enumerate(self.joint_names)
            ]
            selected = self.tensor_args.to_device([selected_values])
            records = [
                {
                    "source": "reused_batch_ik_solution",
                    "joint_positions": selected_values,
                }
            ]
        if selected is None:
            return PlannedTrajectory(
                False, "INTERPOLATED_IK_FAIL", self.joint_names, ik_candidates=records
            )
        start_values = start.position[0].detach().cpu().numpy().astype(np.float64)
        goal_values = selected[0].detach().cpu().numpy().astype(np.float64)
        delta = goal_values - start_values
        maximum_delta = float(np.max(np.abs(delta)))
        duration = max(
            float(minimum_duration_s),
            1.875 * maximum_delta / float(maximum_joint_speed_rad_s),
        )
        sample_count = max(2, int(math.ceil(duration / interpolation_dt)) + 1)
        progress = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
        quintic_phase = progress**3 * (
            10.0 - 15.0 * progress + 6.0 * progress**2
        )
        quintic_velocity = (
            30.0 * progress**2
            - 60.0 * progress**3
            + 30.0 * progress**4
        ) / duration
        blend = float(np.clip(startup_phase_blend, 0.0, 1.0))
        cubic_phase = progress**2 * (3.0 - 2.0 * progress)
        cubic_velocity = (6.0 * progress - 6.0 * progress**2) / duration
        phase = (1.0 - blend) * quintic_phase + blend * cubic_phase
        phase_velocity = (
            (1.0 - blend) * quintic_velocity + blend * cubic_velocity
        )
        positions = start_values[None] + phase[:, None] * delta[None]
        velocities = phase_velocity[:, None] * delta[None]

        check_indices = np.unique(
            np.linspace(
                0,
                sample_count - 1,
                min(sample_count, int(collision_sample_count)),
                dtype=int,
            )
        )
        check_positions = positions[check_indices]
        valid_samples = self.check_states(self.joint_names, check_positions)
        start_self_collision_exemptions = 0
        start_world_collision_exemptions = 0
        valid_after_start_collision = False
        for check_order, (index, valid) in enumerate(
            zip(check_indices, valid_samples)
        ):
            # A held package can make cuRobo's conservative attached-object
            # spheres overlap a robot link immediately after the measured
            # start pose, even after PhysX has verified the completed lift.
            # Callers may exempt only the initial self-collision samples;
            # every environment collision and every later sample remains
            # collision checked before any motion is executed.
            if valid:
                if start_self_collision_exemptions or start_world_collision_exemptions:
                    valid_after_start_collision = True
                continue
            _, status = self.check_state(self.joint_names, positions[index])
            if (
                not valid
                and allow_start_state_collision
                and check_order < 4
                and "INVALID_START_STATE_SELF_COLLISION" in str(status)
            ):
                start_self_collision_exemptions += 1
                continue
            if (
                allow_start_world_collision_escape
                and check_order < 4
                and "INVALID_START_STATE_WORLD_COLLISION" in str(status)
            ):
                start_world_collision_exemptions += 1
                continue
            if not valid:
                return PlannedTrajectory(
                    False,
                    f"INTERPOLATED_COLLISION:{status}",
                    self.joint_names,
                    selected_goal=goal_values,
                    ik_candidates=records,
                )
        if (
            (start_self_collision_exemptions or start_world_collision_exemptions)
            and not valid_after_start_collision
        ):
            return PlannedTrajectory(
                False,
                "INTERPOLATED_START_COLLISION_DID_NOT_CLEAR",
                self.joint_names,
                selected_goal=goal_values,
                ik_candidates=records,
            )
        return PlannedTrajectory(
            True,
            (
                "INTERPOLATED_COLLISION_FREE_WITH_START_WORLD_COLLISION_ESCAPE"
                if start_world_collision_exemptions
                else "INTERPOLATED_COLLISION_FREE_WITH_START_SELF_COLLISION_EXEMPTION"
                if start_self_collision_exemptions
                else "INTERPOLATED_COLLISION_FREE"
            ),
            self.joint_names,
            positions=positions,
            velocities=velocities,
            selected_goal=goal_values,
            ik_candidates=records,
            interpolation_dt=float(interpolation_dt),
        )

    @_serialized_motion_gen
    def plan_fixed_goal_options_interpolated(
        self, joint_names, joint_positions, goals, maximum_joint_speed_rad_s,
        interpolation_dt=.02, collision_sample_count=64,
    ):
        """Batch strict alternatives to one start, retaining scalar pose-path math."""
        if not goals:
            return []
        start = self.joint_state(joint_names, joint_positions)
        start_values = start.position[0].detach().cpu().numpy().astype(np.float64)
        selected_values = []
        for goal in goals:
            by_name = dict(zip(joint_names, goal))
            selected_values.append([nearest_equivalent_angle(
                float(by_name[name]), float(start_values[i]), *self.joint_limits[name])
                for i, name in enumerate(self.joint_names)])
        # Scalar plan_pose_interpolated rounds each selected goal through the
        # planner tensor dtype before constructing its float64 source curve.
        rounded = self.tensor_args.to_device(selected_values).detach().cpu().numpy().astype(np.float64)
        paths, checks = [], []
        for goal in rounded:
            delta = goal-start_values
            duration = max(0., 1.875*float(np.max(np.abs(delta)))/float(maximum_joint_speed_rad_s))
            count = max(2, int(math.ceil(duration/interpolation_dt))+1)
            progress = np.linspace(0., 1., count, dtype=np.float64)
            quintic = progress**3*(10.-15.*progress+6.*progress**2)
            derivative = (30.*progress**2-60.*progress**3+30.*progress**4)/duration
            # Match the scalar zero startup-blend expression, including its
            # multiplication/addition order rather than simplifying it.
            cubic = progress**2*(3.-2.*progress)
            cubic_derivative = (6.*progress-6.*progress**2)/duration
            phase = (1.-0.)*quintic+0.*cubic
            velocity = (1.-0.)*derivative+0.*cubic_derivative
            positions = start_values[None]+phase[:, None]*delta[None]
            velocities = velocity[:, None]*delta[None]
            indices = np.unique(np.linspace(0, count-1,
                min(count, int(collision_sample_count)), dtype=int))
            checks.append(positions[indices])
            paths.append((positions, velocities, indices))
        validity = np.asarray(self.check_states(self.joint_names, np.concatenate(checks)), dtype=bool)
        if validity.shape != (sum(len(samples) for samples in checks),):
            raise RuntimeError('Incomplete fixed-goal collision batch result')
        results, offset = [], 0
        for raw, goal, (positions, velocities, indices), samples in zip(
                selected_values, rounded, paths, checks):
            valid = validity[offset:offset+len(samples)]
            offset += len(samples)
            records = [{'source': 'reused_batch_ik_solution', 'joint_positions': raw}]
            failed = np.flatnonzero(~valid)
            if len(failed):
                results.append(PlannedTrajectory(False, 'INTERPOLATED_COLLISION:BATCH_STATE_REJECTED',
                    self.joint_names, selected_goal=goal, ik_candidates=records))
            else:
                results.append(PlannedTrajectory(True, 'INTERPOLATED_COLLISION_FREE', self.joint_names,
                    positions=positions, velocities=velocities, selected_goal=goal,
                    ik_candidates=records, interpolation_dt=float(interpolation_dt)))
        return results

    @_serialized_motion_gen
    def plan_joint_goal_segments_interpolated(
        self,
        joint_names,
        joint_positions,
        goal_joint_positions,
        minimum_durations_s,
        maximum_joint_speeds_rad_s,
        interpolation_dt=0.02,
        collision_sample_counts=None,
    ):
        """Build several joint legs and collision-check them in one GPU rollout."""
        goals = [np.asarray(goal, dtype=np.float64) for goal in goal_joint_positions]
        if not goals:
            return []
        if not (
            len(goals)
            == len(minimum_durations_s)
            == len(maximum_joint_speeds_rad_s)
        ):
            raise ValueError("joint segment configuration lengths do not match")
        collision_sample_counts = collision_sample_counts or [24] * len(goals)
        if len(collision_sample_counts) != len(goals):
            raise ValueError("collision sample count length does not match goals")

        start_by_name = dict(zip(joint_names, joint_positions))
        current = np.asarray(
            [start_by_name[name] for name in self.joint_names], dtype=np.float64
        )
        legs = []
        sampled_positions = []
        sampled_owners = []
        for leg_index, (goal, minimum_duration, maximum_speed, sample_limit) in enumerate(
            zip(
                goals,
                minimum_durations_s,
                maximum_joint_speeds_rad_s,
                collision_sample_counts,
            )
        ):
            goal_by_name = dict(zip(joint_names, goal))
            ordered_goal = np.asarray(
                [
                    nearest_equivalent_angle(
                        float(goal_by_name[name]),
                        float(current[index]),
                        *self.joint_limits[name],
                    )
                    for index, name in enumerate(self.joint_names)
                ],
                dtype=np.float64,
            )
            delta = ordered_goal - current
            duration = max(
                float(minimum_duration),
                1.875 * float(np.max(np.abs(delta))) / float(maximum_speed),
            )
            sample_count = max(2, int(math.ceil(duration / interpolation_dt)) + 1)
            progress = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
            phase = progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)
            phase_velocity = (
                30.0 * progress**2
                - 60.0 * progress**3
                + 30.0 * progress**4
            ) / duration
            positions = current[None] + phase[:, None] * delta[None]
            velocities = phase_velocity[:, None] * delta[None]
            indices = np.unique(
                np.linspace(
                    0,
                    sample_count - 1,
                    min(sample_count, int(sample_limit)),
                    dtype=int,
                )
            )
            sampled_positions.extend(positions[indices])
            sampled_owners.extend([leg_index] * len(indices))
            legs.append(
                PlannedTrajectory(
                    True,
                    "BATCH_INTERPOLATED_PENDING",
                    self.joint_names,
                    positions=positions,
                    velocities=velocities,
                    selected_goal=ordered_goal,
                    interpolation_dt=float(interpolation_dt),
                )
            )
            current = ordered_goal

        valid = self.check_states(self.joint_names, np.asarray(sampled_positions))
        invalid_legs = {
            owner for owner, sample_valid in zip(sampled_owners, valid) if not sample_valid
        }
        return [
            PlannedTrajectory(
                leg_index not in invalid_legs,
                (
                    "BATCH_INTERPOLATED_COLLISION_FREE"
                    if leg_index not in invalid_legs
                    else "BATCH_INTERPOLATED_COLLISION"
                ),
                leg.joint_names,
                positions=leg.positions if leg_index not in invalid_legs else None,
                velocities=leg.velocities if leg_index not in invalid_legs else None,
                selected_goal=leg.selected_goal,
                interpolation_dt=leg.interpolation_dt,
            )
            for leg_index, leg in enumerate(legs)
        ]

    @_serialized_motion_gen
    def analytic_constant_attitude_lines(self, names, joints, targets, quaternion, sample_spacing_m=.005):
        """Batch-screen complete fixed-attitude IK lines, not just their endpoints."""
        import time
        from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch
        started = time.perf_counter()
        if self.robot_family != 'piper' or not np.isfinite(sample_spacing_m) or sample_spacing_m <= 0.:
            raise ValueError('Constant-attitude batch requires Piper and positive sample spacing')
        state = self.joint_state(names, joints)
        current = state.position[0].detach().cpu().numpy().astype(float)
        origin, actual = self.tcp_pose(names, joints)
        quaternion = np.asarray(quaternion, dtype=float)
        if abs(float(np.dot(actual, quaternion))) < math.cos(.5*.06):
            raise ValueError('Constant-attitude screen cannot silently perform orientation recovery')
        points, spans = [], []
        for target in targets:
            target = np.asarray(target, dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError('Lift targets must be finite 3D positions')
            count = max(1, int(math.ceil(np.linalg.norm(target-origin)/sample_spacing_m)))
            first = len(points)
            points.extend(origin+(target-origin)*a for a in np.linspace(0.,1.,count+1)[1:])
            spans.append((first, len(points)))
        raw = inverse_suction_batch(points, [quaternion]*len(points), current) if points else []
        mask = [continuous_analytic_route(raw[a:b], current, self.joint_names, self.joint_limits)
                is not None for a, b in spans]
        return mask, {'input_count': len(targets), 'continuous_ik_count': sum(mask),
            'sample_pose_count': len(points), 'wall_s': time.perf_counter()-started,
            'path_and_payload_checks_still_required': True}

    @_serialized_motion_gen
    def cartesian_line_endpoint_mask(self, joint_names, joint_positions,
                                    target_positions, target_quaternion_wxyz):
        """Reject only missing terminal IK; no endpoint can authorize a path."""
        from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch

        if self.robot_family != 'piper':
            raise ValueError('Cartesian terminal IK screening is Piper-only')
        if len(target_positions) == 0:
            return []
        current = self.joint_state(joint_names, joint_positions).position[0].detach().cpu().numpy().astype(np.float64)
        origin, attitude = self.tcp_pose(joint_names, joint_positions)
        target_quaternion = np.asarray(target_quaternion_wxyz, dtype=np.float64)
        recovery = abs(float(np.dot(attitude, target_quaternion))) < math.cos(.5*.06)
        positions, quaternions = [], []
        for target in target_positions:
            # Match the terminal sample of plan_cartesian_line_interpolated,
            # including its short-distance orientation recovery interpolation.
            position = 0. * np.asarray(origin, dtype=np.float64) + np.asarray(target, dtype=np.float64)
            quaternion = (quaternion_slerp_wxyz(attitude, target_quaternion,
                min(1., float(np.linalg.norm(position-origin))/.04))
                if recovery else target_quaternion)
            positions.append(position)
            quaternions.append(quaternion)
        return inverse_suction_batch(positions, quaternions, current, return_reachability=True)

    @_serialized_motion_gen
    def plan_cartesian_line_interpolated(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
        minimum_duration_s=1.0,
        maximum_joint_speed_rad_s=1.5,
        interpolation_dt=0.02,
        sample_spacing_m=0.01,
        startup_phase_blend=0.0,
    ):
        """Build a smooth joint trajectory along a collision-checked TCP line."""
        if not 0.0 <= startup_phase_blend <= 1.0:
            raise ValueError("startup_phase_blend must be in [0, 1]")
        analytic_inverse = None
        if self.robot_family == "ur10":
            from isaaclab_pipeline.ur10_analytic_ik import inverse_suction

            analytic_inverse = lambda position, quaternion, reference: inverse_suction(
                position, quaternion, q6_des=float(reference[-1])
            )
        elif self.robot_family == "piper":
            from isaaclab_pipeline.piper_analytic_ik import inverse_suction

            analytic_inverse = inverse_suction

        start = self.joint_state(joint_names, joint_positions)
        current = start.position[0].detach().cpu().numpy().astype(np.float64)
        start_position, start_quaternion = self.tcp_pose(joint_names, joint_positions)
        target_position = np.asarray(target_position, dtype=np.float64)
        target_quaternion = np.asarray(target_quaternion_wxyz, dtype=np.float64)
        analytic_status = "ANALYTIC_NOT_ATTEMPTED"
        from isaaclab_pipeline.cartesian_batch import cartesian_pose_samples
        cartesian_positions,cartesian_quaternions,orientation_recovery=cartesian_pose_samples(
            start_position,start_quaternion,target_position,target_quaternion,sample_spacing_m,
            blend_orientation=self.robot_family=='piper')
        if analytic_inverse is not None and (
            not orientation_recovery or self.robot_family == "piper"
        ):
            analytic_status = "ANALYTIC_CARTESIAN_IK_FAIL"
            if self.robot_family == "piper":
                from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch

                route = continuous_analytic_route(
                    inverse_suction_batch(
                        cartesian_positions, cartesian_quaternions, current
                    ),
                    current,
                    self.joint_names,
                    self.joint_limits,
                )
            else:
                route = [current.copy()]
                for position, solve_quaternion in zip(
                    cartesian_positions, cartesian_quaternions
                ):
                    candidates = []
                    for values in analytic_inverse(
                        position, solve_quaternion, current
                    ):
                        adjusted = np.asarray(
                            [
                                nearest_equivalent_angle(
                                    values[joint_index],
                                    current[joint_index],
                                    *self.joint_limits[name],
                                )
                                for joint_index, name in enumerate(self.joint_names)
                            ],
                            dtype=np.float64,
                        )
                        maximum_step = float(np.max(np.abs(adjusted - current)))
                        if maximum_step > 0.12:
                            continue
                        candidates.append(
                            (float(np.sum(np.square(adjusted - current))), adjusted)
                        )
                    if not candidates:
                        route = None
                        break
                    _, current = min(candidates, key=lambda item: item[0])
                    route.append(current.copy())
                if route is not None:
                    route = np.asarray(route, dtype=np.float64)
            if route is not None:
                route = np.asarray(route, dtype=np.float64)
                joint_path = float(
                    np.max(np.sum(np.abs(np.diff(route, axis=0)), axis=0))
                )
                duration = max(
                    float(minimum_duration_s),
                    1.875 * joint_path / float(maximum_joint_speed_rad_s),
                )
                sample_count = max(
                    2, int(math.ceil(duration / interpolation_dt)) + 1
                )
                route_progress = np.linspace(
                    0.0, 1.0, len(route), dtype=np.float64
                )
                progress = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
                phase = progress**3 * (
                    10.0 - 15.0 * progress + 6.0 * progress**2
                )
                phase = ((1.0 - startup_phase_blend) * phase
                         + startup_phase_blend * progress**2 * (3.0 - 2.0 * progress))
                positions = np.column_stack(
                    [
                        np.interp(phase, route_progress, route[:, joint_index])
                        for joint_index in range(route.shape[1])
                    ]
                )
                valid = self.check_states(self.joint_names, positions)
                if all(valid):
                    velocities = np.gradient(
                        positions, float(interpolation_dt), axis=0
                    )
                    return PlannedTrajectory(
                        True,
                        (
                            "ANALYTIC_CARTESIAN_LINE_COLLISION_FREE_"
                            "ORIENTATION_RECOVERY"
                            if orientation_recovery
                            else "ANALYTIC_CARTESIAN_LINE_COLLISION_FREE"
                        ),
                        self.joint_names,
                        positions=positions,
                        velocities=velocities,
                        selected_goal=positions[-1],
                        ik_candidates=[],
                        interpolation_dt=float(interpolation_dt),
                    )
                analytic_status = "ANALYTIC_CARTESIAN_STATE_COLLISION"
        else:
            analytic_status = "ANALYTIC_START_ORIENTATION_MISMATCH"

        if self.robot_family == "piper":
            return PlannedTrajectory(
                False,
                f"CARTESIAN_LINE:{analytic_status}",
                self.joint_names,
            )

        # Keep the established UR10 v4 numerical path as a bounded robustness
        # fallback for singular or branch-discontinuous analytic samples.
        validation = self.validate_cartesian_segment(
            joint_names,
            joint_positions,
            target_position,
            target_quaternion_wxyz,
            sample_spacing_m=sample_spacing_m,
            max_joint_step_rad=0.12,
        )
        if not validation["success"]:
            return PlannedTrajectory(
                False,
                (
                    f"CARTESIAN_LINE:{analytic_status}:"
                    f"{validation['status']}"
                ),
                self.joint_names,
            )
        route = np.asarray(validation["joint_positions"], dtype=np.float64)
        joint_path = float(np.max(np.sum(np.abs(np.diff(route, axis=0)), axis=0)))
        duration = max(
            float(minimum_duration_s),
            1.875 * joint_path / float(maximum_joint_speed_rad_s),
        )
        sample_count = max(2, int(math.ceil(duration / interpolation_dt)) + 1)
        route_progress = np.linspace(0.0, 1.0, len(route), dtype=np.float64)
        progress = np.linspace(0.0, 1.0, sample_count, dtype=np.float64)
        phase = progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)
        positions = np.column_stack(
            [np.interp(phase, route_progress, route[:, index]) for index in range(route.shape[1])]
        )
        velocities = np.gradient(positions, float(interpolation_dt), axis=0)
        return PlannedTrajectory(
            True,
            f"NUMERIC_CARTESIAN_LINE_COLLISION_FREE:{analytic_status}",
            self.joint_names,
            positions=positions,
            velocities=velocities,
            selected_goal=positions[-1],
            ik_candidates=[],
            interpolation_dt=float(interpolation_dt),
        )

    def _attach_cached_cuboid(self, state, object_name):
        """Reuse object-frame sphere fitting, never a cached attachment pose."""
        import time
        import torch
        from curobo.geom.types import Cuboid
        from curobo.geom.sphere_fit import SphereFitType, fit_spheres_to_mesh
        from curobo.types.math import Pose

        started = time.perf_counter()
        obstacle = self.motion_gen.world_model.get_obstacle(object_name)
        if not isinstance(obstacle, Cuboid):
            return None
        config = self.motion_gen.robot_cfg.kinematics.kinematics_config
        count = config.get_number_of_spheres('graspgen_base')
        if count <= 0:
            return None
        ee_pose = self.motion_gen.compute_kinematics(state).ee_pose
        offset = Pose.from_list([0., 0., 0., 1., 0., 0., 0.], self.tensor_args)
        ee_inverse = offset.inverse().multiply(ee_pose).inverse()
        relative = ee_inverse.multiply(Pose.from_list(obstacle.pose, self.tensor_args))
        shape = obstacle
        axial_travel = 0.
        if getattr(self, 'robot_family', None) == 'piper':
            from isaaclab_pipeline.geometry import axial_payload_envelope, matrix_to_quat_wxyz
            axial_travel = 0.  # Rigid parallel-jaw hand has no vacuum bellows travel.
            envelope = axial_payload_envelope({
                'local_pose': relative.get_matrix().squeeze(0).detach().cpu().numpy(),
                'dimensions': obstacle.dims}, axial_travel)
            shape = copy.copy(obstacle)
            shape.dims = envelope['dimensions'].tolist()
            local = envelope['local_pose']
            relative = Pose.from_list(
                [*local[:3, 3], *matrix_to_quat_wxyz(local[:3, :3])], self.tensor_args)
        cache = getattr(self, '_payload_shape_cache', None)
        if cache is None:
            cache = self._payload_shape_cache = {}
        key = (int(count), tuple(float(value) for value in shape.dims))
        hit = key in cache
        fit_started = time.perf_counter()
        rng_profile = None
        if not hit:
            # Only mesh sampling consumes global RNG; GPU FK/transforms and
            # cache hits must not hold the cross-planner sampling lock.
            with _payload_fit_rng_scope() as rng_profile:
                if type(shape) is Cuboid:
                    from isaaclab_pipeline.cuboid_sphere_fit import fit_cuboid_spheres
                    points, radii = fit_cuboid_spheres(shape.get_trimesh_mesh(), shape.dims, count, .004)
                else:
                    points, radii = fit_spheres_to_mesh(
                        shape.get_trimesh_mesh(), count, .004,
                        SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE, voxelize_method='ray')
            if points is None or len(points) == 0 or len(points) > count:
                return None
            if len(cache) >= 32:
                del cache[next(iter(cache))]
            cache[key] = (self.tensor_args.to_device(points).clone(),
                          self.tensor_args.to_device(np.asarray(radii)).clone())
        fit_wall = time.perf_counter() - fit_started
        points, radii = cache[key]
        centers = relative.transform_points(points).view(-1, 3)
        spheres = torch.zeros((count, 4), device=centers.device, dtype=centers.dtype)
        spheres[:, 3] = -10.
        spheres[:len(points), :3] = centers
        spheres[:len(points), 3] = radii
        self.motion_gen.attach_spheres_to_robot(sphere_tensor=spheres, link_name='graspgen_base')
        self.motion_gen.world_coll_checker.enable_obstacle(enable=False, name=object_name)
        profile = {'object': object_name, 'shape_cache_hit': hit,
                   'axial_envelope_travel_m': axial_travel,
                   'fitted_dimensions_m': list(shape.dims),
                   'sphere_count': len(points), 'reserved_spheres': int(count),
                   'rng_lock_wait_s': (rng_profile or {}).get('lock_wait_s', 0.),
                   'fit_wall_s': fit_wall, 'wall_s': time.perf_counter() - started}
        self.last_payload_fit_profile = profile
        if hasattr(self, 'payload_fit_profiles'):
            self.payload_fit_profiles.append(profile)
        return True

    @_serialized_motion_gen
    def attach_object(self, joint_names, joint_positions, object_name):
        import time
        from curobo.geom.types import SphereFitType
        from curobo.types.math import Pose

        started = time.perf_counter()
        self.last_payload_fit_profile = None
        state = self.joint_state(joint_names, joint_positions)
        # Trimesh surface sampling consumes NumPy's global RNG. Preflight and
        # post-contact fitting must not get different proxies just from call order.
        shape_started = time.perf_counter()
        attached = (self._attach_cached_cuboid(state, object_name)
                    if getattr(self, 'robot_family', None) == 'piper' else None)
        if attached is None:
            with _payload_fit_rng_scope():
                attached = bool(self.motion_gen.attach_objects_to_robot(
                    state,
                    [object_name],
                    surface_sphere_radius=0.004,
                    link_name="graspgen_base",
                    sphere_fit_type=SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE,
                    # Keep the measured payload transform. Piper's compact wrist
                    # cannot use UR10 v4's +10 mm world-Z proxy shift without
                    # moving tall cartons toward the cup collision geometry.
                    world_objects_pose_offset=Pose.from_list(
                        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], self.tensor_args
                    ),
                ))
        shape_wall = time.perf_counter()-shape_started
        box_started = time.perf_counter()
        self._attached_payload_box = None
        box = getattr(self, '_collision_cuboids', {}).get(object_name)
        if attached and box is not None:
            from isaaclab_pipeline.geometry import pose_matrix
            position, quaternion = self.tcp_pose(joint_names, joint_positions)
            local = np.linalg.inv(pose_matrix(position, quaternion)) @ pose_matrix(
                box['center'], box['quaternion_wxyz'])
            self._attached_payload_box = {'name': object_name, 'local_pose': local,
                                           'dimensions': np.asarray(box['dimensions']).copy()}
            if self.robot_family == 'piper':
                from isaaclab_pipeline.geometry import axial_payload_envelope
                self._attached_payload_box = axial_payload_envelope(
                    self._attached_payload_box, 0.)
        self.last_payload_attach_profile = {
            'object': object_name, 'shape_attach_s': shape_wall,
            'payload_box_s': time.perf_counter()-box_started,
            'shape_fit': copy.deepcopy(self.last_payload_fit_profile),
            'wall_s': time.perf_counter()-started}
        return attached

    @_serialized_motion_gen
    def detach_object(self):
        self._attached_payload_box = None
        self.motion_gen.detach_object_from_robot(link_name="graspgen_base")

    @_serialized_motion_gen
    def validate_attached_box_escape(self, joint_names, positions):
        """Check the rigid payload corners as well as fitted collision spheres."""
        payload = getattr(self, '_attached_payload_box', None)
        if payload is None:
            return {'passed': True, 'payload_attached': False}
        from curobo.types.robot import JointState
        from scipy.spatial.transform import Rotation
        from isaaclab_pipeline.contact_escape import validate_box_escape

        order = [joint_names.index(name) for name in self.joint_names]
        values = np.atleast_2d(positions)[:, order]
        state = JointState.from_position(
            self.tensor_args.to_device(np.ascontiguousarray(values)).contiguous(),
            joint_names=list(self.joint_names))
        poses = self.motion_gen.compute_kinematics(state).ee_pose
        rotations = Rotation.from_quat(
            poses.quaternion.detach().cpu().numpy()[:, [1, 2, 3, 0]]).as_matrix()
        centers = (poses.position.detach().cpu().numpy()
                   + np.einsum('nij,j->ni', rotations, payload['local_pose'][:3, 3]))
        return validate_box_escape(
            centers, rotations @ payload['local_pose'][:3, :3], payload['dimensions'],
            [box for name, box in self._collision_cuboids.items() if name != payload['name']])

    @_serialized_motion_gen
    def tcp_pose(self, joint_names, joint_positions):
        state = self.joint_state(joint_names, joint_positions)
        kinematics = self.motion_gen.compute_kinematics(state)
        return (
            kinematics.ee_pose.position[0].detach().cpu().numpy(),
            kinematics.ee_pose.quaternion[0].detach().cpu().numpy(),
        )

    @_serialized_motion_gen
    def trajectory_tcp_path_geometry(self, trajectory):
        """Return task-space path length, endpoint chord, and their ratio."""
        if trajectory.positions is None:
            return {
                "path_length_m": float("inf"),
                "chord_length_m": float("inf"),
                "excess_path_m": float("inf"),
                "efficiency": float("inf"),
            }
        from curobo.types.state import JointState

        positions = np.atleast_2d(trajectory.positions)
        state = JointState.from_position(
            self.tensor_args.to_device(positions),
            joint_names=list(trajectory.joint_names),
        )
        points = (
            self.motion_gen.compute_kinematics(state)
            .ee_pose.position.detach()
            .cpu()
            .numpy()
        )
        path_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        chord_length = float(np.linalg.norm(points[-1] - points[0]))
        return {
            "path_length_m": path_length,
            "chord_length_m": chord_length,
            "excess_path_m": max(0.0, path_length - chord_length),
            "efficiency": path_length / max(chord_length, 1e-9),
        }

    def trajectory_tcp_path_efficiency(self, trajectory):
        """Return task-space path length divided by endpoint chord length."""
        return float(self.trajectory_tcp_path_geometry(trajectory)["efficiency"])

    @_serialized_motion_gen
    def joint_path_tcp_metrics(
        self,
        joint_names,
        positions,
        interpolation_dt,
        tcp_offset_m=None,
    ):
        """Return task-space path metrics for a planned joint trajectory."""
        from curobo.types.state import JointState

        positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        if not len(positions):
            raise ValueError("joint trajectory must contain at least one position")
        interpolation_dt = float(interpolation_dt)
        if interpolation_dt <= 0.0:
            raise ValueError("trajectory interpolation interval must be positive")
        state = JointState.from_position(
            self.tensor_args.to_device(positions), joint_names=list(joint_names)
        )
        kinematics = self.motion_gen.compute_kinematics(state)
        positions_ee = kinematics.ee_pose.position.detach().cpu().numpy()
        quaternions = kinematics.ee_pose.quaternion.detach().cpu().numpy()
        # The planner link origin is behind the physical suction contact TCP.
        # Measure the same point the Isaac execution trace records.
        _, x, y, z = np.moveaxis(quaternions, -1, 0)
        tcp_axis = np.column_stack(
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + quaternions[:, 0] * z),
                2.0 * (x * z - quaternions[:, 0] * y),
            ]
        )
        if tcp_offset_m is None:
            tcp_offset_m = (
                PIPER_EE_TO_SUCTION_TCP_M
                if self.robot_family == "piper"
                else 0.161709
            )
        points = positions_ee + float(tcp_offset_m) * tcp_axis
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        speeds = steps / interpolation_dt if len(steps) else np.zeros(1)
        cumulative_path_m = np.concatenate(
            [np.zeros(1, dtype=np.float64), np.cumsum(steps, dtype=np.float64)]
        )
        return {
            "path_length_m": float(np.sum(steps)),
            "peak_speed_m_s": float(np.max(speeds)),
            "p95_speed_m_s": float(np.percentile(speeds, 95)),
            "cumulative_path_m": cumulative_path_m,
        }

    @_serialized_motion_gen
    def check_states(self, joint_names, joint_positions):
        """Check a batch of joint states in one collision rollout."""
        from curobo.types.state import JointState

        positions = np.atleast_2d(np.asarray(joint_positions, dtype=np.float64))
        by_name = {name: index for index, name in enumerate(joint_names)}
        ordered = np.ascontiguousarray(positions[:, [by_name[name] for name in self.joint_names]])
        state = JointState.from_position(
            self.tensor_args.to_device(ordered), joint_names=list(self.joint_names)
        )
        metrics = self.motion_gen.rollout_fn.rollout_constraint(
            state.position.unsqueeze(1),
            use_batch_env=False,
        )
        valid=metrics.feasible.squeeze(1).detach().cpu().numpy().astype(bool)
        refiner=getattr(self,'grasp_pad_refiner',None)
        invalid=np.flatnonzero(~valid)
        if refiner is not None and len(invalid):
            refined=np.asarray(refiner(joint_names,positions[invalid]))
            if refined.shape!=(len(invalid),) or refined.dtype!=np.dtype(bool):
                raise ValueError('Invalid grasp narrow-phase result')
            valid[invalid]=refined
        return valid.tolist()

    def _native_constraint_state(self, joint_names, joint_positions):
        """Borrow one FK result only inside the caller's held planner lock."""
        if (not getattr(self, 'share_native_kinematics', False)
                or getattr(self, 'robot_family', None) != 'piper'
                or getattr(self, '_attached_payload_box', None) is not None):
            return None
        rollout = getattr(self.motion_gen, 'rollout_fn', None)
        model = getattr(rollout, 'dynamics_model', None)
        if (getattr(rollout, 'cuda_graph_instance', True)
                or not getattr(model, 'teleport_mode', False)
                or getattr(model, 'horizon', None) != 1
                or not callable(getattr(rollout, 'constraint_fn', None))):
            return None
        try:
            from curobo.rollout.dynamics_model.tensor_step import TensorStepPositionTeleport
        except ImportError:
            return None
        if not isinstance(getattr(model, '_rollout_step_fn', None), TensorStepPositionTeleport):
            return None
        from curobo.types.state import JointState
        positions = np.atleast_2d(np.asarray(joint_positions, dtype=np.float64))
        order = [joint_names.index(name) for name in self.joint_names]
        joint_state = JointState.from_position(self.tensor_args.to_device(
            np.ascontiguousarray(positions[:, order])), joint_names=list(self.joint_names))
        state = model.forward(rollout.start_state, joint_state.position.unsqueeze(1))
        if (state.robot_spheres.ndim != 4 or state.robot_spheres.shape[:2] != (len(positions), 1)
                or state.robot_spheres.shape[-1] != 4
                or state.state_seq.position.shape != (len(positions), 1, len(self.joint_names))):
            raise RuntimeError('Unexpected native position-teleport state layout')
        return state

    def _native_state_feasibility(self, state):
        # Re-run ALL bounds/self/current-world constraints; only FK is shared.
        metrics = self.motion_gen.rollout_fn.constraint_fn(state, use_batch_env=False)
        return metrics.feasible.squeeze(1).detach().cpu().numpy().astype(bool).tolist()

    @_serialized_motion_gen
    def plan_contact_escape_interpolated(self, joint_names, joint_positions,
                                         target_position, target_quaternion,
                                         target_name, contact_link_names=("graspgen_base",), **kwargs):
        """Plan extraction with monotonically separating initial payload contacts."""
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import validate_contact_escape

        checker = self.motion_gen.world_collision
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        contact_link = ({int(config.link_name_to_idx_map[name]) for name in contact_link_names}
                        if contact_link_names is not None else {int(value) for value in links})
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy()
                                 for t in checker._cube_tensor_list]
        obstacles = [{"name": name, "dimensions": sizes[i], "inverse_pose": poses[i]}
                     for i, name in enumerate(checker._env_obbs_names[0])
                     if name and name != target_name]

        def spheres_for(values):
            rows = np.atleast_2d(values)
            order = [joint_names.index(name) for name in self.joint_names]
            state = JointState.from_position(self.tensor_args.to_device(np.ascontiguousarray(rows[:, order])).contiguous(),
                                            joint_names=list(self.joint_names))
            return self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()

        start_spheres = spheres_for(joint_positions)
        initial = validate_contact_escape(start_spheres, links, obstacles, contact_link)
        refiner=getattr(self,'grasp_pad_refiner',None)
        if not initial['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
            from .grasp_loaded_hull import contact_escape as hull_contact_escape
            initial=hull_contact_escape(refiner,joint_names,np.atleast_2d(joint_positions),
                start_spheres,links,obstacles,contact_link,minimum_exit_clearance_m=0.)
        self.last_contact_escape_report = initial
        if not initial["passed"]:
            return PlannedTrajectory(False, "CONTACT_ESCAPE_INVALID_START", tuple(joint_names))
        contacts = initial["initial_contacts"]
        grazes = sub_tolerance_start_grazes(start_spheres, checker._env_obbs_names[0], sizes, poses,
            enabled, set(contacts) | {target_name}, initial.get("tolerance_m", .0005))
        if grazes:
            self.last_contact_escape_report = dict(initial, sub_tolerance_start_grazes=sorted(grazes))
        previous = {name: bool(enabled[i]) for i, name in enumerate(checker._env_obbs_names[0])
                    if name in contacts or name in grazes}
        self.set_obstacle_states([(name, False) for name in previous])
        try:
            trajectory = self.plan_cartesian_line_interpolated(
                joint_names, joint_positions, target_position, target_quaternion, **kwargs)
            if not trajectory.success:
                return trajectory
            sequence = np.concatenate([start_spheres, spheres_for(trajectory.positions)], axis=0)
            report = validate_contact_escape(
                sequence, links, obstacles, contact_link,
                minimum_exit_clearance_m=0.005 if target_name is not None else 0.0,
            )
            if not report['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
                from .grasp_loaded_hull import contact_escape as hull_contact_escape
                report=hull_contact_escape(refiner,joint_names,np.vstack([joint_positions,trajectory.positions]),
                    sequence,links,obstacles,contact_link,
                    minimum_exit_clearance_m=.005 if target_name is not None else 0.)
            if report["passed"] and grazes:
                report = dict(report, **separating_grazes(sequence, grazes, sizes, poses))
            self.last_contact_escape_report = report
            if not report["passed"]:
                return PlannedTrajectory(False, "CONTACT_ESCAPE_PENETRATION_INCREASED", tuple(joint_names))
            payload = getattr(self, '_attached_payload_box', None)
            if payload is not None:
                obb_report = self.validate_attached_box_escape(joint_names, trajectory.positions)
                if not obb_report['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
                    from .grasp_loaded_hull import attached_box_escape
                    obb_report=attached_box_escape(refiner,joint_names,trajectory.positions)
                self.last_contact_escape_report['payload_obb'] = obb_report
                if not obb_report['passed']:
                    return PlannedTrajectory(False, 'PAYLOAD_OBB_ESCAPE_COLLISION', tuple(joint_names))
            return trajectory
        finally:
            self.set_obstacle_states(list(previous.items()))

    @_serialized_motion_gen
    def plan_contact_escape_batch(self, joint_names, joint_positions, target_positions,
                                  target_quaternion, target_name=None,
                                  minimum_duration_s=1., maximum_joint_speed_rad_s=1.5,
                                  interpolation_dt=.02, sample_spacing_m=.005):
        """Check ordered Piper lift proposals in one native collision batch."""
        from curobo.types.state import JointState
        from isaaclab_pipeline.cartesian_batch import piper_line_proposals
        from isaaclab_pipeline.contact_escape import validate_contact_escape

        if self.robot_family != 'piper':
            raise ValueError('Contact escape batch is Piper-only')
        if not target_positions:
            return []
        current = self.joint_state(joint_names, joint_positions).position[0].detach().cpu().numpy().astype(np.float64)
        origin, attitude = self.tcp_pose(joint_names, joint_positions)
        proposals = piper_line_proposals(current, origin, attitude, target_positions,
            target_quaternion, self.joint_names, self.joint_limits, minimum_duration_s,
            maximum_joint_speed_rad_s, interpolation_dt, sample_spacing_m)
        checker = self.motion_gen.world_collision
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        allowed = {int(value) for value in links}
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy() for t in checker._cube_tensor_list]
        def spheres_for(values):
            state = JointState.from_position(self.tensor_args.to_device(
                np.ascontiguousarray(values)).contiguous(), joint_names=list(self.joint_names))
            return self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
        start_spheres = spheres_for(current[None])
        # Every link may separate here, so a sub-tolerance arm graze on a
        # static fixture would otherwise inherit the payload's 5 mm exit rule.
        grazes = sub_tolerance_start_grazes(start_spheres, checker._env_obbs_names[0],
            sizes, poses, enabled, {target_name}, .0005)
        obstacles = [dict(name=name, dimensions=sizes[i], inverse_pose=poses[i])
                     for i, name in enumerate(checker._env_obbs_names[0])
                     if name and name != target_name and name not in grazes]
        initial = validate_contact_escape(start_spheres, links, obstacles, allowed)
        if grazes and initial['passed']:
            initial = dict(initial, sub_tolerance_start_grazes=sorted(grazes))
        refiner=getattr(self,'grasp_pad_refiner',None)
        if not initial['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
            from .grasp_loaded_hull import contact_escape as hull_contact_escape
            initial=hull_contact_escape(refiner,self.joint_names,current[None],
                start_spheres,links,obstacles,allowed,minimum_exit_clearance_m=0.)
        def rejected(status):
            return PlannedTrajectory(False, status, self.joint_names)
        if not initial['passed']:
            return [(rejected('CONTACT_ESCAPE_INVALID_START'), copy.deepcopy(initial)) for _ in proposals]
        contacts = initial['initial_contacts']
        previous = [(name, bool(enabled[i])) for i, name in enumerate(checker._env_obbs_names[0])
                    if name in contacts or name in grazes]
        offsets = np.r_[0, np.cumsum([len(p['positions']) if p is not None else 0 for p in proposals])]
        self.set_obstacle_states([(name, False) for name, _ in previous])
        try:
            values = [p['positions'] for p in proposals if p is not None]
            if values:
                validity = np.asarray(self.check_states(self.joint_names, np.vstack(values)), dtype=bool)
            else:
                validity = np.empty(0, dtype=bool)
            passing = [i for i, p in enumerate(proposals) if p is not None
                       and validity[offsets[i]:offsets[i+1]].all()]
            sphere_paths = {}
            if passing:
                combined = spheres_for(np.vstack([proposals[i]['positions'] for i in passing]))
                offset = 0
                for i in passing:
                    count = len(proposals[i]['positions'])
                    sphere_paths[i] = combined[offset:offset+count]
                    offset += count
            results = []
            for i, proposal in enumerate(proposals):
                if proposal is None:
                    results.append((rejected('CARTESIAN_LINE:ANALYTIC_CARTESIAN_IK_FAIL'), copy.deepcopy(initial)))
                    continue
                if i not in sphere_paths:
                    results.append((rejected('CARTESIAN_LINE:ANALYTIC_CARTESIAN_STATE_COLLISION'), copy.deepcopy(initial)))
                    continue
                positions = proposal['positions']
                report = validate_contact_escape(np.concatenate([start_spheres, sphere_paths[i]]),
                    links, obstacles, allowed, minimum_exit_clearance_m=.005 if target_name is not None else 0.)
                if not report['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
                    from .grasp_loaded_hull import contact_escape as hull_contact_escape
                    report=hull_contact_escape(refiner,self.joint_names,np.vstack([current,positions]),
                        np.concatenate([start_spheres,sphere_paths[i]]),links,obstacles,allowed,
                        minimum_exit_clearance_m=.005 if target_name is not None else 0.)
                if report['passed'] and grazes:
                    report = dict(report, **separating_grazes(
                        np.concatenate([start_spheres, sphere_paths[i]]), grazes, sizes, poses))
                status = 'CONTACT_ESCAPE_PENETRATION_INCREASED'
                if report['passed'] and getattr(self, '_attached_payload_box', None) is not None:
                    report['payload_obb'] = self.validate_attached_box_escape(self.joint_names, positions)
                    if not report['payload_obb']['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
                        from .grasp_loaded_hull import attached_box_escape
                        report['payload_obb']=attached_box_escape(refiner,self.joint_names,positions)
                    status = 'PAYLOAD_OBB_ESCAPE_COLLISION'
                    accepted = report['payload_obb']['passed']
                else:
                    accepted = report['passed']
                trajectory = (PlannedTrajectory(True,
                    'ANALYTIC_CARTESIAN_LINE_COLLISION_FREE' + ('_ORIENTATION_RECOVERY' if proposal['orientation_recovery'] else ''),
                    self.joint_names, positions=positions,
                    velocities=np.gradient(positions, interpolation_dt, axis=0),
                    selected_goal=positions[-1], ik_candidates=[], interpolation_dt=float(interpolation_dt))
                    if accepted else rejected(status))
                results.append((trajectory, report))
            return results
        finally:
            self.set_obstacle_states(previous)

    @_serialized_motion_gen
    def _collision_proof_key(self, joint_names, positions, policy):
        try:
            q = np.ascontiguousarray(positions, dtype=np.float64)
            if q.ndim != 2 or not np.isfinite(q).all():
                return None
            checker = self.motion_gen.world_collision
            # This proof covers the cuboid world used by Scene 2. Mesh worlds
            # retain native checking rather than trusting an opaque mesh handle.
            mesh_names = getattr(checker, '_env_mesh_names', None)
            if mesh_names and any(name for group in mesh_names for name in group):
                return None
            rollout = self.motion_gen.rollout_fn
            constraints = {}
            for name in ('bound_constraint', 'primitive_collision_constraint',
                         'robot_self_collision_constraint'):
                cost = getattr(rollout, name)
                constraints[name] = {
                    'enabled': cost.enabled,
                    'dt': getattr(cost, '_dt', None),
                    'config': {field.name: getattr(cost, field.name) for field in fields(cost)
                               if field.name != 'world_coll_checker'},
                }
            return _collision_digest({
                'policy': policy,
                'joint_names': list(joint_names), 'positions': q,
                'kinematics': self.motion_gen.kinematics.kinematics_config,
                'constraints': constraints,
                'native_cube_names': checker._env_obbs_names,
                'native_cube_inputs': checker._cube_tensor_list,
                'cpu_cuboids': {name: {key: box[key] for key in
                    ('center', 'dimensions', 'quaternion_wxyz')}
                    for name, box in self._collision_cuboids.items()},
                'payload': self._attached_payload_box,
            })
        except (AttributeError, TypeError, ValueError):
            # Unknown upstream layouts are a cache miss, never an exemption.
            return None

    def _loaded_collision_key(self, joint_names, positions):
        if not getattr(self, 'reuse_loaded_collision_proofs', False):
            return None
        return self._collision_proof_key(joint_names, positions, 'attached_transfer_contact_escape_obb_v1')

    def _unloaded_collision_key(self, joint_names, positions, contact_obstacles):
        if not getattr(self, 'reuse_unloaded_collision_proofs', False):
            return None
        return self._collision_proof_key(joint_names, positions, {
            'type': 'unloaded_contact_then_release_departure_v1',
            'contact_obstacles': sorted(set(contact_obstacles)),
            'released_obstacle': getattr(self, 'release_departure_obstacle', None)})

    def _remember_loaded_collision_proof(self, joint_names, positions, report):
        if report.get('passed') is not True:
            return
        key = self._loaded_collision_key(joint_names, positions)
        if key is not None:
            self._loaded_collision_proof = (key, copy.deepcopy(report))

    @_serialized_motion_gen
    def check_recovery_curve(self, joint_names, positions, contact_link_names):
        """Recheck an unloaded recovery under its original monotonic exit rule."""
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import validate_contact_escape

        if getattr(self, '_attached_payload_box', None) is not None:
            return {'passed': False, 'reason': 'unloaded_recovery_has_attached_payload'}
        checker = self.motion_gen.world_collision
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        allowed = ({int(config.link_name_to_idx_map[name]) for name in contact_link_names}
                   if contact_link_names is not None else {int(value) for value in links})
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy()
                                for t in checker._cube_tensor_list]
        obstacles = [{'name': name, 'dimensions': sizes[i], 'inverse_pose': poses[i]}
                     for i, name in enumerate(checker._env_obbs_names[0]) if name]
        q = np.ascontiguousarray(positions, dtype=np.float64)
        order = [joint_names.index(name) for name in self.joint_names]
        state = JointState.from_position(self.tensor_args.to_device(
            np.ascontiguousarray(q[:, order])).contiguous(), joint_names=list(self.joint_names))
        spheres = self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
        report = validate_contact_escape(spheres, links, obstacles, allowed)
        refiner=getattr(self,'grasp_pad_refiner',None)
        if not report['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
            from .grasp_loaded_hull import contact_escape as hull_contact_escape
            report=hull_contact_escape(refiner,joint_names,q,spheres,links,obstacles,allowed,
                minimum_exit_clearance_m=0.)
        if not report['passed']:
            return report
        previous = [(name, bool(enabled[i])) for i, name in enumerate(checker._env_obbs_names[0])
                    if name in report['initial_contacts']]
        self.set_obstacle_states([(name, False) for name, _ in previous])
        try:
            clear = bool(all(self.check_states(joint_names, positions)))
        finally:
            self.set_obstacle_states(previous)
        return {**report, 'passed': clear, 'other_obstacles_and_self_checked': True,
                'contact_link_names': contact_link_names,
                **({} if clear else {'reason': 'other_obstacle_or_self_collision'})}

    def check_source_joint_limits(self, joint_names, positions, interpolation='natural'):
        from isaaclab_pipeline.dynamics_client import source_cubic_joint_limit_check
        return source_cubic_joint_limit_check(positions, joint_names, self.joint_limits, interpolation)

    @_serialized_motion_gen
    def check_execution_curve(self, joint_names, positions, contact_obstacles=()):
        """Check the actual retimed geometry with the original contact scope."""
        import time
        phase_started = time.perf_counter()
        phases = self.execution_curve_phase_profile = {'started_monotonic_s': phase_started}
        payload = getattr(self, '_attached_payload_box', None)
        if payload is not None:
            key = self._loaded_collision_key(joint_names, positions)
            proof = getattr(self, '_loaded_collision_proof', None)
            if key is not None and proof is not None and proof[0] == key:
                return {**copy.deepcopy(proof[1]), 'loaded_curve_proof_reused': True,
                        'proof_signature': key}
            return self.check_attached_transfer(joint_names, positions, payload['name'])
        checker = self.motion_gen.world_collision
        flags = checker._cube_tensor_list[2][0].detach().cpu().numpy()
        previous = [(name, bool(flags[i]))
                    for i, name in enumerate(checker._env_obbs_names[0])
                    if name in contact_obstacles]
        phases['flags_snapshot_s'] = time.perf_counter()-phase_started
        disable_started = time.perf_counter()
        self.set_obstacle_states([(name, False) for name, _ in previous])
        phases['disable_contacts_s'] = time.perf_counter()-disable_started
        try:
            key_started = time.perf_counter()
            key = self._unloaded_collision_key(joint_names, positions, contact_obstacles)
            phases['key_s'] = time.perf_counter()-key_started
            cache = getattr(self, '_unloaded_collision_proofs', {})
            if key is not None and key in cache:
                return {**copy.deepcopy(cache[key]), 'unloaded_curve_proof_reused': True,
                        'proof_signature': key}
            native_state = self._native_constraint_state(joint_names, positions)
            valid = bool(all(self._native_state_feasibility(native_state)
                if native_state is not None else self.check_states(joint_names, positions)))
            phases['native_fk_shared'] = native_state is not None
            report = {'passed': valid, 'sample_count': len(positions),
                      'other_obstacles_and_self_checked': True}
            released = getattr(self, 'release_departure_obstacle', None)
            if not valid and released is not None:
                report = (self._release_departure_from_state(joint_names, positions, released, native_state)
                    if native_state is not None else self.check_release_departure(joint_names, positions, released))
            if key is not None and report.get('passed') is True:
                cache.pop(key, None)
                cache[key] = copy.deepcopy(report)
                # Retain the nominal curve plus its measured lead-in proof.
                while len(cache) > 2:
                    cache.pop(next(iter(cache)))
                self._unloaded_collision_proofs = cache
            return report
        finally:
            restore_started = time.perf_counter()
            self.set_obstacle_states(previous)
            phases['restore_contacts_s'] = time.perf_counter()-restore_started
            phases['wall_s'] = time.perf_counter()-phase_started

    @_serialized_motion_gen
    def check_attached_transfer(self, joint_names, positions, target_name,
                                contact_link_names=None):
        """Revalidate an existing loaded path without solving IK again."""
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import validate_contact_escape

        payload = getattr(self, '_attached_payload_box', None)
        if payload is None or payload['name'] != target_name:
            return {'passed': False, 'reason': 'missing_actual_attached_payload'}
        checker = self.motion_gen.world_collision
        config = self.motion_gen.kinematics.kinematics_config
        from .grasp_collision_proofs import default_contact_links as tool_contact_links
        default_contact_links=tool_contact_links(config)
        if contact_link_names is None:
            contact_link_names=default_contact_links
        from .grasp_collision_proofs import loaded_contact_key,read_loaded_contact_proof,remember_loaded_contact_proof
        jaw_key=(loaded_contact_key(self,joint_names,positions,target_name,contact_link_names)
            if tuple(contact_link_names)!=default_contact_links else None)
        cached=read_loaded_contact_proof(self,jaw_key)
        if cached is not None:return cached
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        payload_link = {int(config.link_name_to_idx_map[name]) for name in contact_link_names}
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy()
                                 for t in checker._cube_tensor_list]
        obstacles = [{'name': name, 'dimensions': sizes[i], 'inverse_pose': poses[i]}
                     for i, name in enumerate(checker._env_obbs_names[0])
                     if name and name != target_name]
        order = [joint_names.index(name) for name in self.joint_names]
        values = np.atleast_2d(np.asarray(positions, dtype=np.float64))
        state = JointState.from_position(self.tensor_args.to_device(
            np.ascontiguousarray(values[:, order])).contiguous(), joint_names=list(self.joint_names))
        kinematics = self.motion_gen.compute_kinematics(state)
        spheres = kinematics.robot_spheres.detach().cpu().numpy()
        report = validate_contact_escape(spheres, links, obstacles, payload_link,
                                          minimum_exit_clearance_m=.005)
        refiner=getattr(self,'grasp_pad_refiner',None)
        if not report['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
            from .grasp_loaded_hull import contact_escape as hull_contact_escape
            report=hull_contact_escape(refiner,joint_names,values,spheres,links,obstacles,payload_link)
        if not report['passed']:
            return report
        contacts = report['initial_contacts']
        previous = [(name, bool(enabled[i])) for i, name in enumerate(checker._env_obbs_names[0])
                    if name in contacts or name == target_name]
        self.set_obstacle_states([(name, False) for name, _ in previous])
        try:
            valid = np.asarray(self.check_states(joint_names, values), dtype=bool)
            report['other_obstacles_and_self_clear'] = bool(valid.all())
            if not valid.all():
                report['invalid_sample_indices'] = np.flatnonzero(~valid).tolist()
        finally:
            self.set_obstacle_states(previous)
        if not report['other_obstacles_and_self_clear']:
            return {**report, 'passed': False, 'reason': 'other_obstacle_or_self_collision'}
        box_check = self.validate_attached_box_escape(joint_names, values)
        if not box_check['passed'] and getattr(refiner,'loaded_payload_refinement_policy',None):
            from scipy.spatial.transform import Rotation
            from .grasp_loaded_hull import box_escape as hull_box_escape
            rotations=Rotation.from_quat(kinematics.ee_pose.quaternion.detach().cpu().numpy()[:,[1,2,3,0]]).as_matrix()
            centers=kinematics.ee_pose.position.detach().cpu().numpy()+np.einsum(
                'nij,j->ni',rotations,payload['local_pose'][:3,3])
            box_check=hull_box_escape(refiner,joint_names,values,centers,
                rotations@payload['local_pose'][:3,:3],payload['dimensions'],
                [box for name,box in self._collision_cuboids.items() if name!=payload['name']])
        report['payload_obb'] = box_check
        if not box_check['passed']:
            return {**report, 'passed': False, 'reason': 'payload_obb_transfer_collision'}
        if tuple(contact_link_names)==default_contact_links:
            self._remember_loaded_collision_proof(joint_names, positions, report)
        else:remember_loaded_contact_proof(self,jaw_key,report)
        return report

    @_serialized_motion_gen
    def check_attached_transfer_batch(self, joint_names, paths, target_name, first_valid_only=False):
        """Evaluate independent complete curves against one held actual payload/world."""
        from concurrent.futures import ThreadPoolExecutor
        from curobo.types.state import JointState
        from scipy.spatial.transform import Rotation
        from isaaclab_pipeline.contact_escape import validate_contact_escape, validate_box_escape

        if not paths:
            return []
        payload = copy.deepcopy(getattr(self, '_attached_payload_box', None))
        if payload is None or payload['name'] != target_name:
            return [{'passed': False, 'reason': 'missing_actual_attached_payload'} for _ in paths]
        values = [np.atleast_2d(np.asarray(path, dtype=np.float64)) for path in paths]
        if any(path.ndim != 2 or not len(path) or path.shape[1] != len(joint_names)
               or not np.isfinite(path).all() for path in values):
            raise ValueError('Complete loaded paths must be finite nonempty joint arrays')
        checker = self.motion_gen.world_collision
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy().copy()
        from .grasp_collision_proofs import default_contact_links
        payload_link = {int(config.link_name_to_idx_map[name]) for name in default_contact_links(config)}
        sizes, poses, enabled = [tensor[0].detach().cpu().numpy().copy() for tensor in checker._cube_tensor_list]
        obstacle_names = list(checker._env_obbs_names[0])
        obstacles = [dict(name=name, dimensions=sizes[i], inverse_pose=poses[i])
                     for i,name in enumerate(obstacle_names) if name and name != target_name]
        boxes = copy.deepcopy([box for name,box in self._collision_cuboids.items() if name != payload['name']])
        offsets = np.r_[0, np.cumsum([len(path) for path in values])]
        order = [joint_names.index(name) for name in self.joint_names]
        joint_state = JointState.from_position(self.tensor_args.to_device(
            np.ascontiguousarray(np.concatenate(values)[:,order])).contiguous(), joint_names=list(self.joint_names))
        kinematics = self.motion_gen.compute_kinematics(joint_state)
        spheres = kinematics.robot_spheres.detach().cpu().numpy().copy()
        ee_positions = kinematics.ee_pose.position.detach().cpu().numpy().copy()
        ee_quaternions = kinematics.ee_pose.quaternion.detach().cpu().numpy().copy()
        def cpu_check(index):
            lo,hi = offsets[index:index+2]
            sphere = validate_contact_escape(spheres[lo:hi], links, obstacles, payload_link,
                                              minimum_exit_clearance_m=.005)
            if not sphere['passed']:
                return sphere, None
            rotations = Rotation.from_quat(ee_quaternions[lo:hi][:,[1,2,3,0]]).as_matrix()
            centers = ee_positions[lo:hi]+np.einsum('nij,j->ni', rotations, payload['local_pose'][:3,3])
            box = validate_box_escape(centers, rotations@payload['local_pose'][:3,:3],
                                      payload['dimensions'], boxes)
            return sphere, box
        if len(values) == 1:
            cpu_reports = [cpu_check(0)]
        else:
            # Workers consume copied, read-only FK/world data only. Native
            # constraints and proof publication stay on this locked thread.
            with ThreadPoolExecutor(max_workers=min(4,len(values))) as executor:
                cpu_reports = list(executor.map(cpu_check, range(len(values))))
        refiner=getattr(self,'grasp_pad_refiner',None)
        if getattr(refiner,'loaded_payload_refinement_policy',None):
            from .grasp_loaded_hull import contact_escape as hull_contact_escape,box_escape as hull_box_escape
            for i,(sphere,box) in enumerate(cpu_reports):
                lo,hi=offsets[i:i+2]
                if not sphere['passed']:
                    sphere=hull_contact_escape(refiner,joint_names,values[i],spheres[lo:hi],
                        links,obstacles,payload_link)
                if sphere['passed']:
                    rotations=Rotation.from_quat(ee_quaternions[lo:hi][:,[1,2,3,0]]).as_matrix()
                    centers=ee_positions[lo:hi]+np.einsum('nij,j->ni',rotations,payload['local_pose'][:3,3])
                    if box is None:box=validate_box_escape(centers,rotations@payload['local_pose'][:3,:3],
                        payload['dimensions'],boxes)
                    if not box['passed']:
                        box=hull_box_escape(refiner,joint_names,values[i],centers,
                            rotations@payload['local_pose'][:3,:3],payload['dimensions'],boxes)
                cpu_reports[i]=(sphere,box)
        groups = {}
        for i,(report,_) in enumerate(cpu_reports):
            if report['passed']:
                disabled = tuple(name for name in obstacle_names if name and (
                    name in report['initial_contacts'] or name == target_name))
                groups.setdefault(disabled, []).append(i)
        native = {}
        for disabled, indices in groups.items():
            previous = [(name,bool(enabled[obstacle_names.index(name)])) for name in disabled]
            self.set_obstacle_states([(name,False) for name in disabled])
            try:
                valid = np.asarray(self.check_states(joint_names,
                    np.concatenate([values[i] for i in indices])), dtype=bool)
            finally:
                self.set_obstacle_states(previous)
            if valid.shape != (sum(len(values[i]) for i in indices),):
                raise RuntimeError('Incomplete loaded constraint batch result')
            offset = 0
            for i in indices:
                native[i] = valid[offset:offset+len(values[i])]
                offset += len(values[i])
        results = []
        for i,(sphere,box) in enumerate(cpu_reports):
            report = copy.deepcopy(sphere)
            if report['passed']:
                report['other_obstacles_and_self_clear'] = bool(native[i].all())
                if not native[i].all():
                    report.update(passed=False, reason='other_obstacle_or_self_collision',
                                  invalid_sample_indices=np.flatnonzero(~native[i]).tolist())
                else:
                    report['payload_obb'] = box
                    if not box['passed']:
                        report.update(passed=False, reason='payload_obb_transfer_collision')
            results.append(report)
            if first_valid_only and report['passed']:
                self._remember_loaded_collision_proof(joint_names, paths[i], report)
                break
        if not first_valid_only:
            passed = [i for i,report in enumerate(results) if report['passed']]
            if passed:
                i = passed[-1]
                self._remember_loaded_collision_proof(joint_names, paths[i], results[i])
        return results

    @_serialized_motion_gen
    def check_release_departures(self, joint_names, paths, released_name, first_valid_only=False):
        """Batch the same departure checks; keep path order and contact rules.

        With first_valid_only, return reports through the first passing path;
        later paths need no CPU contact-separation analysis.
        """
        import hashlib
        import time
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import validate_contact_escape

        if not paths:
            return []
        started = time.perf_counter()
        values = [np.ascontiguousarray(path, dtype=np.float64) for path in paths]
        if any(path.ndim != 2 or path.shape[1] != len(joint_names) or not len(path)
               for path in values):
            raise ValueError('Departure paths must be nonempty (N, joint_count) arrays')
        checker = self.motion_gen.world_collision
        names = checker._env_obbs_names[0]
        if released_name not in names:
            return [{'passed': False, 'reason': 'missing_released_obstacle'} for _ in values]
        index = names.index(released_name)
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy() for t in checker._cube_tensor_list]
        profile = {'path_count': len(values), 'sample_count': sum(map(len, values)),
                   'released_obstacle': released_name,
                   'path_sha256s': [hashlib.sha256(path.tobytes()).hexdigest() for path in values],
                   'world_sha256': hashlib.sha256(repr(names).encode() + sizes.tobytes()
                       + poses.tobytes() + enabled.tobytes()).hexdigest(),
                   'snapshot_s': time.perf_counter() - started}
        offsets = np.r_[0, np.cumsum([len(path) for path in values])]
        check_started = time.perf_counter()
        self.set_obstacle_states([(released_name, False)])
        try:
            path_checker=getattr(self,'release_path_feasibility_checker',None)
            if path_checker is None:
                validity=np.asarray(self.check_states(joint_names,np.concatenate(values)),dtype=bool)
                other_clear=[bool(validity[a:b].all()) for a,b in zip(offsets[:-1],offsets[1:])]
            else:
                clear=np.asarray(path_checker(self,joint_names,values),dtype=bool)
                if clear.shape!=(len(values),):raise RuntimeError('Incomplete release path feasibility result')
                other_clear=clear.tolist()
        finally:
            self.set_obstacle_states([(released_name, bool(enabled[index]))])
        profile['other_collision_s'] = time.perf_counter() - check_started
        clear_indices = [i for i, clear in enumerate(other_clear) if clear]
        sphere_paths = {}
        fk_started = time.perf_counter()
        if clear_indices:
            order = [joint_names.index(name) for name in self.joint_names]
            clear_values = np.ascontiguousarray(np.concatenate([values[i] for i in clear_indices])[:, order])
            state = JointState.from_position(self.tensor_args.to_device(clear_values).contiguous(),
                                            joint_names=list(self.joint_names))
            spheres = self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
            offset = 0
            for i in clear_indices:
                sphere_paths[i] = spheres[offset:offset + len(values[i])]
                offset += len(values[i])
            config = self.motion_gen.kinematics.kinematics_config
            links = config.link_sphere_idx_map.detach().cpu().numpy()
        profile['sphere_fk_copy_s'] = time.perf_counter() - fk_started
        reports = []
        separation_started = time.perf_counter()
        for i in range(len(values)):
            if not other_clear[i]:
                report = {'passed': False, 'reason': 'other_obstacle_or_self_collision'}
            else:
                report = validate_contact_escape(sphere_paths[i], links,
                    [{'name': released_name, 'dimensions': sizes[index], 'inverse_pose': poses[index]}],
                    {int(value) for value in np.unique(links)})
            reports.append(report)
            if first_valid_only and report['passed']:
                break
        profile.update(separation_s=time.perf_counter() - separation_started,
                       reported_paths=len(reports), wall_s=time.perf_counter() - started)
        if hasattr(self, 'release_batch_profiles'):
            self.release_batch_profiles.append(profile)
        return reports

    @_serialized_motion_gen
    def check_release_departure_start(self, joint_names, joint_positions, released_name):
        """Diagnose a release-only invalid start; never certify executable motion."""
        checker=self.motion_gen.world_collision
        names=checker._env_obbs_names[0]
        if released_name not in names:
            return dict(search_allowed=False,reason='missing_released_obstacle')
        index=names.index(released_name)
        enabled=bool(checker._cube_tensor_list[2][0,index].item())
        if not enabled:
            return dict(search_allowed=False,reason='released_obstacle_already_disabled')
        self.set_obstacle_states([(released_name,False)])
        try:
            clear,status=self.check_state(joint_names,joint_positions)
        finally:
            self.set_obstacle_states([(released_name,enabled)])
        return dict(search_allowed=bool(clear),released_obstacle=released_name,
            reason='release_only_start_contact' if clear else 'other_obstacle_self_or_joint_limit',
            status_without_released_obstacle=status,execution_certified=False,
            full_curve_contact_exit_proof_required=True)

    @_serialized_motion_gen
    def check_release_departure(self, joint_names, positions, released_name):
        """Validate a next-pick path that separates from the just-opened cup."""
        return self._release_departure_from_state(joint_names, positions, released_name, None)

    def _release_departure_from_state(self, joint_names, positions, released_name, native_state):
        """Called under check_execution_curve/check_release_departure's lock."""
        import hashlib
        import time
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import validate_contact_escape
        started = time.perf_counter()
        values = np.ascontiguousarray(positions, dtype=np.float64)
        profile = {'path_sha256': hashlib.sha256(values.tobytes()).hexdigest(),
                   'sample_count': len(values), 'released_obstacle': released_name,
                   'joint_names': list(joint_names),
                   'start_rad': values[0].tolist(), 'goal_rad': values[-1].tolist()}

        def finish(report):
            profile.update(wall_s=time.perf_counter() - started, passed=report['passed'],
                           reason=report.get('reason'))
            if hasattr(self, 'release_query_profiles'):
                self.release_query_profiles.append(profile)
            return report

        checker = self.motion_gen.world_collision
        names = checker._env_obbs_names[0]
        if released_name not in names:
            return finish({"passed": False, "reason": "missing_released_obstacle"})
        index = names.index(released_name)
        sizes, poses, enabled = [t[0].detach().cpu().numpy().copy() for t in checker._cube_tensor_list]
        profile['world_sha256'] = hashlib.sha256(
            repr(names).encode() + sizes.tobytes() + poses.tobytes() + enabled.tobytes()).hexdigest()
        profile['snapshot_s'] = time.perf_counter() - started
        check_started = time.perf_counter()
        if native_state is None:
            native_state = self._native_constraint_state(joint_names, positions)
        profile['shared_native_state'] = native_state is not None
        self.set_obstacle_states([(released_name, False)])
        try:
            other_clear = bool(all(self._native_state_feasibility(native_state)
                if native_state is not None else self.check_states(joint_names, positions)))
        finally:
            self.set_obstacle_states([(released_name, bool(enabled[index]))])
        profile['other_collision_s'] = time.perf_counter() - check_started
        if not other_clear:
            return finish({"passed": False, "reason": "other_obstacle_or_self_collision"})
        fk_started = time.perf_counter()
        if native_state is not None:
            spheres = native_state.robot_spheres[:, 0].detach().cpu().numpy()
        else:
            order = [joint_names.index(name) for name in self.joint_names]
            state = JointState.from_position(self.tensor_args.to_device(
                np.ascontiguousarray(np.asarray(positions)[:, order])).contiguous(),
                joint_names=list(self.joint_names))
            spheres = self.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        profile['sphere_fk_copy_s'] = time.perf_counter() - fk_started
        separation_started = time.perf_counter()
        report = validate_contact_escape(spheres, links,
            [{"name": released_name, "dimensions": sizes[index], "inverse_pose": poses[index]}],
            {int(value) for value in np.unique(links)})
        profile['separation_s'] = time.perf_counter() - separation_started
        return finish(report)

    @_serialized_motion_gen
    def check_state(self, joint_names, joint_positions):
        state = self.joint_state(joint_names, joint_positions)
        valid, status = self.motion_gen.check_start_state(state)
        if (not valid and str(status).endswith('INVALID_START_STATE_WORLD_COLLISION')
                and getattr(self,'grasp_pad_refiner',None) is not None):
            valid=all(self.check_states(joint_names,[joint_positions]))
            if valid:status=None
        if not valid:
            self.last_invalid_state = {
                "joint_names": list(joint_names),
                "joint_positions": np.asarray(joint_positions).tolist(),
                "status": str(status),
            }
        return bool(valid), None if status is None else str(status)

    @_serialized_motion_gen
    def collision_diagnostic_snapshot(self):
        """Capture the actual planner state only when a task safely stops."""
        checker = self.motion_gen.world_collision
        rollout = self.motion_gen.rollout_fn
        config = self.motion_gen.kinematics.kinematics_config
        return {
            "last_invalid_state": getattr(self, "last_invalid_state", None),
            "joint_limits": self.motion_gen.kinematics.get_joint_limits().position.detach().cpu().numpy(),
            "world_check_enabled": rollout.primitive_collision_constraint.enabled,
            "self_check_enabled": rollout.robot_self_collision_constraint.enabled,
            "obb_names": checker._env_obbs_names[0],
            "obb_dimensions": checker._cube_tensor_list[0][0].detach().cpu().numpy(),
            "obb_inverse_poses": checker._cube_tensor_list[1][0].detach().cpu().numpy(),
            "obb_enabled": checker._cube_tensor_list[2][0].detach().cpu().numpy(),
            "attached_link_spheres": config.get_link_spheres("graspgen_base").detach().cpu().numpy(),
        }

    @_serialized_motion_gen
    def validate_cartesian_segment(
        self,
        joint_names,
        joint_positions,
        target_position,
        target_quaternion_wxyz,
        sample_spacing_m=0.005,
        max_joint_step_rad=0.12,
    ):
        """Validate a fixed-orientation line through continuous collision-free IK."""
        start_position, start_quaternion = self.tcp_pose(joint_names, joint_positions)
        target_position = np.asarray(target_position, dtype=np.float64)
        target_quaternion = np.asarray(target_quaternion_wxyz, dtype=np.float64)
        orientation_dot = float(abs(np.dot(start_quaternion, target_quaternion)))
        if orientation_dot < math.cos(0.5 * 0.06):
            return {
                "success": False,
                "status": "START_ORIENTATION_MISMATCH",
                "start_quaternion_wxyz": start_quaternion.tolist(),
                "target_quaternion_wxyz": target_quaternion.tolist(),
            }
        distance = float(np.linalg.norm(target_position - start_position))
        segment_count = max(1, int(math.ceil(distance / float(sample_spacing_m))))
        current = np.asarray(joint_positions, dtype=np.float64)
        samples = [current.copy()]
        positions = [np.asarray(start_position, dtype=np.float64)]
        diagnostics = []
        for index in range(1, segment_count + 1):
            alpha = index / float(segment_count)
            position = (1.0 - alpha) * start_position + alpha * target_position
            _, selected, records = self.solve_continuous_goal(
                joint_names,
                current,
                position,
                target_quaternion,
                return_seeds=24,
            )
            if selected is None:
                return {
                    "success": False,
                    "status": "CARTESIAN_IK_FAIL",
                    "failed_sample": index,
                    "sample_count": segment_count,
                    "distance_m": distance,
                    "diagnostics": diagnostics,
                }
            next_joints = selected[0].detach().cpu().numpy().astype(np.float64)
            max_step = float(np.max(np.abs(next_joints - current)))
            valid, status = self.check_state(joint_names, next_joints)
            diagnostics.append(
                {
                    "sample": index,
                    "alpha": alpha,
                    "position": position.tolist(),
                    "max_joint_step_rad": max_step,
                    "state_valid": valid,
                    "state_status": status,
                    "ik_candidate_count": len(records),
                }
            )
            if max_step > float(max_joint_step_rad):
                return {
                    "success": False,
                    "status": "IK_BRANCH_DISCONTINUITY",
                    "failed_sample": index,
                    "sample_count": segment_count,
                    "distance_m": distance,
                    "diagnostics": diagnostics,
                }
            if not valid:
                return {
                    "success": False,
                    "status": "CARTESIAN_STATE_COLLISION",
                    "failed_sample": index,
                    "sample_count": segment_count,
                    "distance_m": distance,
                    "diagnostics": diagnostics,
                }
            current = next_joints
            samples.append(current.copy())
            positions.append(position.copy())
        return {
            "success": True,
            "status": "SUCCESS",
            "distance_m": distance,
            "sample_spacing_m": float(sample_spacing_m),
            "sample_count": segment_count,
            "joint_positions": np.asarray(samples),
            "tcp_positions": np.asarray(positions),
            "final_joint_positions": current,
            "diagnostics": diagnostics,
        }

    @_serialized_motion_gen
    def self_collision_overlaps(self, joint_names, joint_positions):
        state = self.joint_state(joint_names, joint_positions)
        spheres = (
            self.motion_gen.compute_kinematics(state)
            .robot_spheres[0]
            .detach()
            .cpu()
            .numpy()
        )
        config = self.motion_gen.kinematics.kinematics_config
        sphere_links = config.link_sphere_idx_map.detach().cpu().numpy()
        index_to_name = {
            int(index): name for name, index in config.link_name_to_idx_map.items()
        }
        overlaps = []
        for first in range(len(spheres)):
            if spheres[first, 3] <= 0.0:
                continue
            first_name = index_to_name[int(sphere_links[first])]
            for second in range(first + 1, len(spheres)):
                if spheres[second, 3] <= 0.0:
                    continue
                second_name = index_to_name[int(sphere_links[second])]
                if first_name == second_name:
                    continue
                penetration = float(
                    spheres[first, 3]
                    + spheres[second, 3]
                    - np.linalg.norm(spheres[first, :3] - spheres[second, :3])
                )
                if penetration > 0.0:
                    overlaps.append(
                        {
                            "links": [first_name, second_name],
                            "penetration_m": penetration,
                        }
                    )
        overlaps.sort(key=lambda item: item["penetration_m"], reverse=True)
        return overlaps
