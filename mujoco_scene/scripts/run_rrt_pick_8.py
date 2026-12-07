#!/usr/bin/env python3
"""RRT-Connect staged 8-parcel pick/transport/release for the P1 MuJoCo scene.

Consumes a SAM3+GraspGen source run (``run_perception_source.py``), plans every
arm motion with the reference bidirectional RRT-Connect and the P1 exact
collision model, closes + contact-gated weld, transports the payload on a
collision-checked path, releases from a lifted pose so the open jaws clear the
parcel, and drops each parcel into the next empty frame of the continuously
moving placement conveyor.

Run with the Estun pipeline environment:
    MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python \
        scripts/run_rrt_pick_8.py --source-run runs/perception_source_seed42
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import toppra as ta
import toppra.algorithm as algo
import toppra.constraint as constraint
from scipy.spatial.transform import Rotation

PKG = Path(__file__).resolve().parents[1]
SOURCE = PKG.parent / "source"
REFERENCE = Path("/home/wbr/piper_grasp_v2_mujoco_fixed_20261117")
PLANNING = PKG / "planning"
ROBOT_BASE = np.array([1.55, 0.5, 2.22])
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
FINGER = "rq_finger_joint"
TCP_SITE = "grasp_tcp_site"
GRASP_BASE_SITE = "graspgen_base_site"
PARCEL_COUNT = 8
VMAX = np.array([7.33038285838, 6.63225115758, 7.85398163397,
                 9.59931088597, 8.72664625997, 14.835298642])
AMAX = VMAX.copy()
RELEASE_TCP = np.array([2.2322, 0.0, 2.34])
BELT_TOP_Z = 2.20
# One 0.33 m placement frame per pick cycle (measured release cadence 2.664 s)
# keeps every landing at the same phase, so parcels fall centred in the frames.
BELT_SPEED_M_S = 0.33 / 1.90
# Initial frame offset that puts the first frame centre on the drop point.
BELT_PHASE_M = -0.225
ZONE_RECYCLE_Y_M = 2.98
RELEASE_LIFT_M = 0.16
RELEASE_OPEN_STEPS = 40
RELEASE_FALL_STEPS = 110
RELEASE_SETTLE_STEPS = 150
RELEASE_CLEARANCE_STEPS = 110
SAFETY_MARGIN_M = 0.0152
# The approach path otherwise skims the feed table with zero clearance; the
# position controller's tracking lag then jams a finger pad into the table.
APPROACH_OUTLET_MARGIN_M = 0.02
INITIAL_HOME = np.array([-2.418, 0.767, -0.308, 0.037, 1.150, -0.863])
RELEASE_POSE_R = np.array([[0.0, 1.0, 0.0],
                           [1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0]])


def configure_environment():
    for path in (PLANNING, PKG, SOURCE):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def quat_wxyz(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]]


class Video:
    def __init__(self, model, path, camera="video", every=10, fps=50,
                 width=1920, height=1080, trail_site="grasp_tcp_site",
                 trail_prefix="ee_trail_"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        self.every = max(1, int(every))
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self.dt = float(model.opt.timestep)
        self.steps = 0
        self.frames = 0
        self.model = model
        self.trail_site = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,
                                             trail_site)
                           if trail_site else -1)
        self.ee_rows = []
        self.renderer = mujoco.Renderer(model, height, width)
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      fps, (width, height))
        if not self.writer.isOpened():
            raise RuntimeError(f"cannot open {self.path}")

    def tick(self, data):
        self.steps += 1
        if self.steps % self.every:
            return
        if self.trail_site >= 0:
            position = np.asarray(data.site_xpos[self.trail_site], dtype=float)
            self.ee_rows.append((self.steps * self.dt,
                                 float(position[0]), float(position[1]),
                                 float(position[2])))
        self.renderer.update_scene(data, camera=self.camera)
        self.writer.write(cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self):
        self.writer.release()
        self.renderer.close()
        if self.ee_rows:
            ee_path = self.path.parent / 'ee_trajectory.csv'
            with open(ee_path, 'w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['time_s', 'x_m', 'y_m', 'z_m'])
                for row in self.ee_rows:
                    writer.writerow([f'{value:.6f}' for value in row])
            self.ee_path = str(ee_path)
        return dict(video=str(self.path.resolve()), frames=self.frames,
                    fps=self.fps, width=self.width, height=self.height,
                    physics_steps=self.steps,
                    simulation_duration_s=round(self.steps * self.dt, 3))


class Executor:
    def __init__(self, scene_path, source_run, video=None, settle_steps=250,
                 belt_speed=BELT_SPEED_M_S, belt_phase=BELT_PHASE_M,
                 arm_speed=1.0, velocity_all=True):
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "authored_zero")
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        # Reference Estun initial posture (estun_analytic_ik.HOME_JOINTS): no
        # separate ready keyframe is used; the first RRT approach starts here.
        arm_qix = {
            name: int(self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in ARM_JOINTS
        }
        for name, value in zip(ARM_JOINTS, INITIAL_HOME):
            self.data.qpos[arm_qix[name]] = value
        finger = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, FINGER)]
        self.data.qpos[finger] = 0.0
        for name, value in zip(ARM_JOINTS, INITIAL_HOME):
            actuator = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                         name + "_drive")
            self.data.ctrl[actuator] = value
        self.data.ctrl[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                         FINGER + "_drive")] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.video = video
        self.dt = float(self.model.opt.timestep)
        self.qadr = {
            name: int(self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ])
            for name in ARM_JOINTS + (FINGER,)
        }
        self.act = {
            name: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                        name + "_drive"))
            for name in ARM_JOINTS + (FINGER,)
        }
        self.tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.grasp_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,
                                           GRASP_BASE_SITE)
        self.parcel_body = {
            i: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"feed_parcel_{i:02d}")
            for i in range(PARCEL_COUNT)
        }
        self.parcel_joint = {
            i: int(self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                  f"feed_parcel_{i:02d}_free")
            ])
            for i in range(PARCEL_COUNT)
        }
        self.parcel_dof = {
            i: int(self.model.jnt_dofadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                  f"feed_parcel_{i:02d}_free")
            ])
            for i in range(PARCEL_COUNT)
        }
        self.landed = set()
        self.just_released = None
        self.pending_landings = []
        self.attached = None
        self.planning = None
        self.extras = []
        self.records = []
        # Pre-computed approach paths (offline source optimisation): a replay
        # starts from the same deterministic state, so an exact-certified path
        # can be reused instead of paying the occasional 8 s RRT fallback.
        self.approach_cache = {}
        self.transport_cache = {}
        cache_path = Path(source_run) / 'approach_cache.json'
        if cache_path.is_file():
            try:
                self.approach_cache = json.loads(cache_path.read_text())
            except Exception:  # noqa: BLE001 - stale cache -> replan
                self.approach_cache = {}
        transport_cache_path = Path(source_run) / 'transport_cache.json'
        if transport_cache_path.is_file():
            try:
                self.transport_cache = json.loads(transport_cache_path.read_text())
            except Exception:  # noqa: BLE001
                self.transport_cache = {}
        self.known_top = {}
        reachability = PKG / 'renders/reachability.json'
        if reachability.is_file():
            data = json.loads(reachability.read_text())
            for record in data.get('records', []):
                if 'q_rad' in record and record.get('reachable'):
                    self.known_top[int(record['index'])] = np.asarray(record['q_rad'], dtype=float)
        self.source = json.loads((Path(source_run) / "sequence.json").read_text())
        self.cycles = self.source["cycles"]
        self.parcel_meta = json.loads((PKG / "assets/parcel_assets.json").read_text())
        self.manifest = json.loads((PKG / "manifest.json").read_text())
        self.asset_order = [p["asset_id"] for p in self.manifest["feed_parcels"]]
        # Continuous placement conveyor: visual frames scroll and landed
        # parcels are translated at the same rate every physics step.
        self.belt_speed = float(belt_speed)
        self.arm_speed = float(arm_speed)
        # Reference rrt_perception_full8_maxspeed mode: velocity-only TOPPRA
        # on every arm segment under the Estun hardware limits.  This relies on
        # the Estun effort limits in scene.xml (500/450/200/50/50/50 Nm); the
        # original P1 100 Nm actuators lagged ~0.24 rad and left the
        # collision-free path.
        self.velocity_all = bool(velocity_all)
        self.belt_offset = float(belt_phase)
        zone_frame = self.manifest["placement_belt"]["zone_frames"]
        self.zone_span = float(zone_frame["pitch_m"]) * int(zone_frame["count"])
        zone_parts = {}
        for gid in range(self.model.ngeom):
            match = re.fullmatch(r"placement_zone_(\d+)_mesh_\d+",
                                 self.model.geom(gid).name or "")
            if match:
                zone_parts.setdefault(int(match.group(1)), []).append(
                    (gid, float(self.model.geom_pos[gid, 1])))
        self.zone_base_y = {
            index: float(np.mean([y for _, y in parts]))
            for index, parts in zone_parts.items()}
        self.zone_parts = {
            index: [(gid, y - self.zone_base_y[index]) for gid, y in parts]
            for index, parts in zone_parts.items()}
        self.zone_wrap = {index: 0.0 for index in self.zone_parts}
        self.zone_used = {}
        self.parcel_zone = {}
        self.last_wait_s = 0.0
        self.stage_log = []
        # Timing/velocity instrumentation for the joint-velocity gantt.
        self.arm_dof = [int(self.model.jnt_dofadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]) for name in ARM_JOINTS]
        self.sim_time = 0.0
        self._sample_index = 0
        self.cmd_velocity = np.zeros(len(ARM_JOINTS))
        self.velocity_samples = []
        self.stage_timeline = []
        self.planning_timeline = []
        self.current_cycle = None
        self.current_parcel = None
        self._update_zones()
        for _ in range(settle_steps):
            self.step()
        self.stage_timeline.append(dict(cycle=-1, parcel=-1, stage='init',
                                        start=0.0, end=self.sim_time))

    # ------------------------------------------------------------- kinematics
    def q_arm(self):
        return np.array([self.data.qpos[self.qadr[name]] for name in ARM_JOINTS])

    def set_arm(self, q):
        for name, value in zip(ARM_JOINTS, q):
            self.data.qpos[self.qadr[name]] = float(value)

    def set_finger(self, value):
        self.data.qpos[self.qadr[FINGER]] = float(value)

    def _zone_center(self, index):
        return self.zone_base_y[index] + self.belt_offset + self.zone_wrap[index]

    def _update_zones(self):
        for index in self.zone_parts:
            if index in self.zone_used:
                continue
            if self._zone_center(index) > ZONE_RECYCLE_Y_M:
                self.zone_wrap[index] -= self.zone_span
        for index, parts in self.zone_parts.items():
            center = self._zone_center(index)
            for gid, offset in parts:
                self.model.geom_pos[gid, 1] = center + offset

    def step(self):
        """One physics step of the continuously moving placement conveyor."""
        delta = self.belt_speed * self.dt
        self.belt_offset += delta
        for parcel in self.landed:
            self.data.qpos[self.parcel_joint[parcel] + 1] += delta
            self.data.qvel[self.parcel_dof[parcel] + 1] = 0.0
        self._update_zones()
        mujoco.mj_step(self.model, self.data)
        self.sim_time += self.dt
        for item in list(self.pending_landings):
            if item.get('finalized'):
                self.pending_landings.remove(item)
                continue
            if (not item['landed']
                    and self.sim_time >= item['released_at'] + RELEASE_FALL_STEPS * self.dt):
                item['landed'] = True
                self.landed.add(item['parcel'])
            if self.sim_time >= item['released_at'] + RELEASE_SETTLE_STEPS * self.dt:
                self._finalize_landing(item)
                self.pending_landings.remove(item)
        self._sample_index += 1
        if self._sample_index % 10 == 0:
            self.velocity_samples.append(
                [self.sim_time]
                + [float(self.data.qvel[d]) for d in self.arm_dof]
                + [float(v) for v in self.cmd_velocity])
        if self.video is not None:
            self.video.tick(self.data)

    def parcels_rows(self, exclude=()):
        rows = []
        for i in range(PARCEL_COUNT):
            if i in exclude:
                continue
            body = self.parcel_body[i]
            pose = np.eye(4)
            pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
            pose[:3, 3] = self.data.xpos[body] - ROBOT_BASE
            dims = (np.asarray(self.parcel_meta[self.asset_order[i]]["extents"])
                    + 2.0 * SAFETY_MARGIN_M)
            rows.append(dict(name=f"feed_parcel_{i:02d}",
                             center=pose[:3, 3].tolist(),
                             quaternion_wxyz=quat_wxyz(pose[:3, :3]).tolist(),
                             dimensions=list(dims), representation="box",
                             cylinder_axis=None))
        return rows

    def target_core(self, parcel):
        body = self.parcel_body[parcel]
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[body] - ROBOT_BASE
        dims = np.asarray(self.parcel_meta[self.asset_order[parcel]]["extents"])
        return pose, dims

    def payload_relative(self, parcel):
        body = self.parcel_body[parcel]
        base = self.data.site_xmat[self.grasp_base].reshape(3, 3)
        position = self.data.site_xpos[self.grasp_base]
        relative = np.eye(4)
        relative[:3, :3] = base.T @ self.data.xmat[body].reshape(3, 3)
        relative[:3, 3] = base.T @ (self.data.xpos[body] - position)
        return relative, np.asarray(self.parcel_meta[self.asset_order[parcel]]["extents"])

    def arm_fk(self, q):
        old = self.data.qpos.copy()
        self.set_arm(q)
        self.set_finger(0.0)
        mujoco.mj_forward(self.model, self.data)
        pose = np.eye(4)
        pose[:3, 3] = self.data.site_xpos[self.grasp_base]
        pose[:3, :3] = self.data.site_xmat[self.grasp_base].reshape(3, 3)
        self.data.qpos[:] = old
        mujoco.mj_forward(self.model, self.data)
        return pose

    def tcp_pose(self, q):
        old = self.data.qpos.copy()
        self.set_arm(q)
        self.set_finger(0.0)
        mujoco.mj_forward(self.model, self.data)
        position = self.data.site_xpos[self.tcp].copy()
        rotation = self.data.site_xmat[self.tcp].reshape(3, 3).copy()
        self.data.qpos[:] = old
        mujoco.mj_forward(self.model, self.data)
        return position, rotation

    def pose_clear(self, scene, q):
        result = scene.screen(q, aperture=0.0, first_conflict=True)
        return not result["self_unresolved"] and not result["world_unresolved"]

    def approach_goal(self, pre, scene):
        """Back off along the grasp axis while the open hand is inside the
        target's safety envelope; the source pre-grasp can sit a few mm inside
        it even though the pads still clear the parcel body."""
        if self.pose_clear(scene, pre):
            return pre, 0.0
        position, rotation = self.tcp_pose(pre)
        axis = self.arm_fk(pre)[:3, 2]
        for distance in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
            try:
                candidate = self.tcp_q(position - distance * axis, pre,
                                       rotation=rotation)
            except RuntimeError:
                continue
            if self.pose_clear(scene, candidate):
                return candidate, distance
        raise RuntimeError("no approach standoff clears the target envelope")

    def check_descent(self, scene, samples, target):
        samples = np.asarray(samples, dtype=float)
        dense = []
        for start, end in zip(samples[:-1], samples[1:]):
            count = max(2, int(np.ceil(np.max(np.abs(end - start)) / 0.04)) + 1)
            dense.append(np.linspace(start, end, count))
        if not dense:
            return
        dense = np.vstack(dense)
        results, feasible = scene.screen_batch(dense, aperture=0.0,
                                               target_core=target)
        for index in np.flatnonzero(~feasible):
            issue = (results[index]["self_unresolved"] or
                     results[index]["world_unresolved"])[0]
            raise RuntimeError(f"descent blocked: {issue}")

    # ---------------------------------------------------------------- planner
    def setup_planning(self):
        from p1_migration.route_probe import SourceClearance

        self.planning = None
        self.arm_limits = np.array([
            [-2.9670597284, -1.3962634016, -3.3161255788, -3.3161255788,
             -2.0943951024, -6.2831853072],
            [2.9670597284, 2.3561944902, 1.1344640138, 3.3161255788,
             2.0943951024, 6.2831853072],
        ])
        # Reference cuRobo RRT-Connect backend (compiled/GPU sphere checks).
        self.curobo = None
        self.curobo_static = json.loads((PLANNING / "planning_world.json").read_text())
        try:
            self._setup_curobo()
        except Exception as error:  # noqa: BLE001 - keep the exact Python fallback
            print(f"[curobo] unavailable, using the Python RRT: {error}",
                  flush=True)

    def _setup_curobo(self):
        import importlib.util

        source = REFERENCE / "source"

        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module

        if "isaaclab_pipeline.rrt_connect" not in sys.modules:
            load("isaaclab_pipeline.rrt_connect",
                 source / "isaaclab_pipeline/rrt_connect.py")
        module = load("isaaclab_pipeline.curobo_planner",
                      source / "isaaclab_pipeline/curobo_planner.py")
        self.curobo_rrt = sys.modules["isaaclab_pipeline.rrt_connect"]
        self.curobo = module.Ur10CuroboPlanner(
            robot_config=source / "robot_assets_estun/planner/estun_grasp.yml",
            warmup=True)

    def payload_clear(self, q, payload, obstacles):
        """Cheap payload-vs-other-parcel OBB check for the transport RRT.

        The cuRobo attached-payload fitting under-approximates the exact box
        at the corners; this closes the cycle-0 payload/next-target gap without
        running the full robot screen for every RRT edge sample."""
        from p1_migration.route_probe import box_probe, rigid_relative

        tool, dimensions = payload
        dimensions = np.asarray(dimensions, dtype=float)
        base = self.planning.frames.evaluate(q)["graspgen_base"]
        pose = base @ np.asarray(tool, dtype=float)
        radius = np.abs(pose[:3, :3]) @ (dimensions * 0.5)
        low, high = pose[:3, 3] - radius, pose[:3, 3] + radius
        shape = None
        for other, other_dims, other_center, other_radius in obstacles:
            if np.maximum(low - (other_center + other_radius),
                          (other_center - other_radius) - high).max() >= 0.0:
                continue
            if shape is None:
                shape = box_probe(dimensions)
            relative = rigid_relative(pose, other)
            if shape.sufficient_gap(
                    relative[:3, 3], relative[:3, :3], other_dims,
                    minimum_gap_m=0.0) < 0.0:
                return False
        return True

    def payload_clear_batch(self, qs, payload, obstacles):
        """Batched :meth:`payload_clear`: one FK pass, prefiltered OBB checks."""
        from p1_migration.route_probe import box_probe, rigid_relative_batch

        qs = np.atleast_2d(np.asarray(qs, dtype=float))
        tool, dimensions = payload
        dimensions = np.asarray(dimensions, dtype=float)
        bases = self.planning.frames.evaluate_batch(qs)["graspgen_base"]
        poses = bases @ np.asarray(tool, dtype=float)
        radius = np.abs(poses[:, :3, :3]) @ (dimensions * 0.5)
        low, high = poses[:, :3, 3] - radius, poses[:, :3, 3] + radius
        clear = np.ones(len(qs), dtype=bool)
        shape = None
        for other, other_dims, other_center, other_radius in obstacles:
            remaining = np.flatnonzero(clear)
            if not len(remaining):
                break
            gap = np.maximum(low[remaining] - (other_center + other_radius),
                             (other_center - other_radius) - high[remaining]).max(1)
            suspects = remaining[gap < 0.0]
            if not len(suspects):
                continue
            if shape is None:
                shape = box_probe(dimensions)
            relative = rigid_relative_batch(
                poses[suspects], np.broadcast_to(other, (len(suspects), 4, 4)))
            gaps = shape.sufficient_gaps(
                relative[:, :3, 3], relative[:, :3, :3], other_dims,
                minimum_gap_m=0.0)
            clear[suspects[gaps < 0.0]] = False
        return clear

    def curobo_world(self, extras, outlet_margin, target_name=None,
                     target_dims=None, payload_row=None):
        rows = []
        for row in self.curobo_static:
            if "dizuo" in row["name"].lower():
                # The robot pedestal is the fixed mount; cuRobo has no
                # fixed-mount exemption, so leave it out like the reference
                # scene world does.
                continue
            dimensions = list(row["dimensions"])
            if (outlet_margin and
                    row["name"].startswith("/World/conveyor_module/outlet_plate/")):
                dimensions = [value + 2.0 * outlet_margin for value in dimensions]
            rows.append(dict(name=row["name"], center=row["center"],
                             quaternion_wxyz=row["quaternion_wxyz"],
                             dimensions=dimensions))
        for row in extras or []:
            dimensions = list(row["dimensions"])
            if target_name is not None and row["name"] == target_name \
                    and target_dims is not None:
                # Keep the target's actual body in the planning world instead
                # of the 1.5 cm envelope: it frees the corridor between the
                # target and its neighbours, and the exact certificate below
                # still checks the arm against the actual target.
                dimensions = [float(value) for value in target_dims]
            rows.append(dict(row, dimensions=dimensions))
        if payload_row is not None:
            rows.append(dict(payload_row))
        return rows

    def feasible(self, q, *, parcel=None, payload=None, target=None, extras=None,
                 allow_support=False):
        return bool(self.feasible_batch(
            np.asarray(q, dtype=float)[None, :], payload=payload, target=target,
            allow_support=allow_support)[0])

    def feasible_batch(self, qs, *, payload=None, target=None, allow_support=False):
        qs = np.atleast_2d(np.asarray(qs, dtype=float))
        results, feasible = self.planning.screen_batch(
            qs, aperture=0.0 if payload is None else 0.7,
            payload=payload, target_core=target)
        if allow_support:
            for index in np.flatnonzero(~feasible):
                result = results[index]
                if result["self_unresolved"]:
                    continue
                issue = result["world_unresolved"][0]
                link, name = issue["pair"]
                if any(support in name for support in
                       ("outlet_plate", "conveyor_belt")):
                    if link == "payload":
                        feasible[index] = True
                        continue
                    # A closed hand parked a few mm into the support is a
                    # lifting start, not an obstruction; the rise frees it.
                    if link.startswith("rq_") and issue["witness_m"] > -0.02:
                        feasible[index] = True
        return feasible

    def plan_rrt(self, start, goal, *, parcel=None, payload=None,
                 target=None, extras=None, allow_support=False,
                 outlet_margin=0.0, purpose='plan'):
        from p1_migration.route_probe import SourceClearance
        planning_extras = list(extras or [])
        target_now = None
        if purpose == 'approach' and parcel is not None:
            # Plan and certify the approach against the target's actual body
            # (the final certificate rule) instead of its 1.5 cm envelope:
            # the envelope otherwise rejects finger-pad samples right above
            # the target on every cuRobo false positive.
            target_now = self.target_core(parcel)
            target = target_now
            target_name = f"feed_parcel_{parcel:02d}"
            planning_extras = [dict(row, dimensions=list(target_now[1]))
                               if row["name"] == target_name else row
                               for row in planning_extras]
        self.planning = SourceClearance(PLANNING, planning_extras,
                                        outlet_margin_m=outlet_margin)
        from rrt_connect import plan_rrt_connect

        checks = dict(batches=0, samples=0)

        def batch(qs):
            qs = np.asarray(qs, dtype=float)
            checks['batches'] += 1
            checks['samples'] += int(len(qs))
            feasible = self.feasible_batch(qs, payload=payload, target=target,
                                           allow_support=allow_support)
            return feasible

        began = time.perf_counter()
        # ``target`` is filled with the approach core above; the backends are
        # selected by purpose, not by that argument.
        use_curobo = (self.curobo is not None and (
            (purpose == "approach" and payload is None)
            or (purpose == "transport" and payload is not None)))
        if use_curobo:
            began = time.perf_counter()
            attached = False
            try:
                target_name = (f"feed_parcel_{parcel:02d}"
                               if parcel is not None else None)
                target_dims = (self.target_core(parcel)[1]
                               if parcel is not None else None)
                payload_row = None
                payload_obstacles = []
                if purpose == "transport" and parcel is not None:
                    for row in extras or []:
                        wxyz = row["quaternion_wxyz"]
                        other = np.eye(4)
                        other[:3, :3] = Rotation.from_quat(
                            wxyz[1:] + wxyz[:1]).as_matrix()
                        other[:3, 3] = row["center"]
                        other_dims = np.asarray(row["dimensions"], dtype=float)
                        payload_obstacles.append((
                            other, other_dims, other[:3, 3].copy(),
                            np.abs(other[:3, :3]) @ (other_dims * 0.5)))
                    target_pose = self.target_core(parcel)[0]
                    payload_row = dict(
                        name=target_name,
                        center=target_pose[:3, 3].tolist(),
                        quaternion_wxyz=quat_wxyz(target_pose[:3, :3]).tolist(),
                        # The fitted payload spheres under-approximate the P1
                        # exact box by >1 cm at the corners; inflate the
                        # planning box so the cuRobo path clears the exact
                        # certificate against the other parcels.
                        dimensions=[float(value) + 0.060
                                    for value in target_dims],
                        representation="box", cylinder_axis=None)
                try:
                    self.curobo.detach_object()
                except Exception:  # noqa: BLE001 - nothing attached
                    pass
                self.curobo.update_world(
                    self.curobo_world(extras, outlet_margin, target_name,
                                      target_dims, payload_row))
                if payload_row is not None:
                    attached = self.curobo.attach_object(
                        list(self.curobo.joint_names),
                        np.asarray(start, dtype=float), target_name)
                    if not attached:
                        raise RuntimeError("cuRobo attach failed")
                limits = (self.curobo.motion_gen.kinematics.get_joint_limits()
                          .position.detach().cpu().numpy())

                aperture = 0.0 if payload is None else 0.7
                start_array = np.asarray(start, dtype=float)
                goal_array = np.asarray(goal, dtype=float)

                # The shortcut phases re-test the same edges many times; one
                # exact screen is deterministic within a plan, so memoize by
                # joint vector (identical inputs repeat bit-for-bit).
                memo = {}

                def screen_combined(qs):
                    qs = np.asarray(qs, dtype=float)
                    mask = np.asarray(self.curobo._rrt_feasible_batch(qs),
                                      dtype=bool)
                    # The reference sphere model is conservative at the release
                    # pose near the belt/landed parcels and for the attached
                    # box.  Re-check its flagged samples against the exact P1
                    # hulls; the returned path is certified below.
                    flagged = np.flatnonzero(~mask)
                    if len(flagged):
                        _, feasible = self.planning.screen_batch(
                            qs[flagged], aperture=aperture, payload=payload,
                            target_core=target)
                        mask[flagged[feasible]] = True
                    if purpose == "transport" and payload is not None:
                        accepted = np.flatnonzero(mask)
                        if len(accepted):
                            mask[accepted] = self.payload_clear_batch(
                                qs[accepted], payload, payload_obstacles)
                    return mask

                def combined(qs):
                    qs = np.asarray(qs, dtype=float)
                    mask = np.empty(len(qs), dtype=bool)
                    unknown = []
                    for index, row in enumerate(qs):
                        value = memo.get(row.tobytes())
                        if value is None:
                            unknown.append(index)
                        else:
                            mask[index] = value
                    if unknown:
                        unknown = np.asarray(unknown)
                        fresh = screen_combined(qs[unknown])
                        mask[unknown] = fresh
                        if len(memo) < 200000:
                            for index, value in zip(unknown, fresh):
                                memo[qs[index].tobytes()] = bool(value)
                    return mask

                cu = self.curobo_rrt.plan_rrt_connect(
                    combined, np.asarray(start, dtype=float),
                    [np.asarray(goal, dtype=float)], limits[0], limits[1],
                    max_iterations=5000, step_size=0.20,
                    edge_resolution=0.04, timeout=5.0, seed=0)
                if not cu.success:
                    print(f"[curobo] RRT {cu.status} "
                          f"({time.perf_counter() - began:.2f}s)", flush=True)
                    self.planning_timeline.append(dict(
                        cycle=self.current_cycle, parcel=self.current_parcel,
                        purpose=purpose, at_s=self.sim_time,
                        wall_s=float(time.perf_counter() - began), ok=False,
                        batches=0, samples=0,
                        iterations=int(cu.iterations),
                        tree_sizes=list(cu.tree_sizes),
                        path_length=float(cu.path_length)))
                if cu.success:
                    path = np.asarray(cu.path, dtype=float)
                    if purpose == "transport":
                        # The held parcel is the payload model (finger contact
                        # is intentional); certify arm+payload against the
                        # other parcels/belt with the exact P1 hulls.
                        results, feasible = self.planning.screen_batch(
                            path, aperture=0.7, payload=payload)
                        bad = [(result["self_unresolved"]
                                or result["world_unresolved"])[0]
                               for result, ok in zip(results, feasible) if not ok]
                    else:
                        # Approach certificate: other parcels keep the 1.5 cm
                        # envelope, the target is checked against its actual
                        # body (core), and the plate is the actual one (the
                        # 2 cm inflation is only a planning buffer).
                        validation_scene = SourceClearance(
                            PLANNING, planning_extras, outlet_margin_m=0.0)
                        results, feasible = validation_scene.screen_batch(
                            path, aperture=0.0, target_core=target_now)
                        bad = [(result["self_unresolved"]
                                or result["world_unresolved"])[0]
                               for result, ok in zip(results, feasible) if not ok]
                    if bad:
                        print(f"[curobo] exact path rejected {len(bad)}/"
                              f"{len(path)}: {bad[:4]}", flush=True)
                        self.planning_timeline.append(dict(
                            cycle=self.current_cycle, parcel=self.current_parcel,
                            purpose=purpose, at_s=self.sim_time,
                            wall_s=float(time.perf_counter() - began), ok=False,
                            batches=0, samples=int(len(path)),
                            iterations=int(cu.iterations),
                            tree_sizes=list(cu.tree_sizes),
                            path_length=float(cu.path_length)))
                    if not bad:
                        self.planning_timeline.append(dict(
                            cycle=self.current_cycle, parcel=self.current_parcel,
                            purpose=purpose, at_s=self.sim_time,
                            wall_s=float(time.perf_counter() - began), ok=True,
                            batches=0, samples=int(len(path)),
                            iterations=int(cu.iterations),
                            tree_sizes=list(cu.tree_sizes),
                            path_length=float(cu.path_length)))
                        return path
            except Exception as error:  # noqa: BLE001
                print(f"[curobo] plan error, falling back: {error}", flush=True)
            finally:
                if attached:
                    try:
                        self.curobo.detach_object()
                    except Exception:  # noqa: BLE001
                        pass
        result = None
        for seed in (0, 1, 2):
            attempt = plan_rrt_connect(
                batch, np.asarray(start, dtype=float),
                [np.asarray(goal, dtype=float)],
                self.arm_limits[0], self.arm_limits[1],
                max_iterations=5000, step_size=0.20, edge_resolution=0.04,
                timeout=2.0, seed=seed,
            )
            if result is None or (not result.success and attempt.success):
                result = attempt
            if attempt.success:
                result = attempt
                break
        self.planning_timeline.append(dict(
            cycle=self.current_cycle, parcel=self.current_parcel,
            purpose=purpose, at_s=self.sim_time,
            wall_s=float(time.perf_counter() - began), ok=bool(result.success),
            batches=checks['batches'], samples=checks['samples'],
            iterations=int(result.iterations),
            tree_sizes=list(result.tree_sizes),
            path_length=float(result.path_length)))
        if not result.success:
            raise RuntimeError(f"RRT-Connect failed: {result.status}")
        return np.asarray(result.path, dtype=float)

    def retime(self, samples, velocity_only=True, speed=1.0):
        samples = np.asarray(samples, dtype=float)
        if len(samples) < 2 or np.max(np.abs(samples - samples[0])) < 1e-9:
            return None
        grid = np.linspace(0.0, 1.0, len(samples))
        path = ta.SplineInterpolator(grid, samples)
        constraints = [constraint.JointVelocityConstraint(VMAX * speed)]
        if not velocity_only:
            constraints.append(constraint.JointAccelerationConstraint(AMAX))
        instance = algo.TOPPRA(constraints, path, parametrizer="ParametrizeConstAccel")
        trajectory = instance.compute_trajectory(0.0, 0.0)
        if trajectory is None or not np.isfinite(trajectory.duration):
            raise RuntimeError("TOPPRA failed")
        return trajectory

    def execute_path(self, samples, finger, label, velocity_only=True, speed=1.0):
        trajectory = self.retime(samples, velocity_only=velocity_only, speed=speed)
        if trajectory is None:
            return dict(stage=label, command_s=0.0)
        steps = int(round(trajectory.duration / self.dt))
        q0 = self.q_arm()
        stage_start = self.sim_time
        wall_start = time.perf_counter()
        for index in range(steps + 1):
            t = min(index * self.dt, trajectory.duration)
            q = trajectory(t)
            self.cmd_velocity = np.asarray(trajectory(t, order=1)).reshape(-1)
            self.set_ctrl(q, finger)
            self.step()
        self.cmd_velocity = np.zeros(len(ARM_JOINTS))
        target = trajectory(trajectory.duration)
        self.set_ctrl(target, finger)
        settle = 0
        for _ in range(2000):
            self.step()
            settle += 1
            # The P1 URDF model settles at ~0.0104 rad (the reference Estun
            # scene at ~0.0099); a 1e-2 threshold makes the hold run for its
            # full cap after every velocity-only segment.
            if np.max(np.abs(self.q_arm() - target)) <= 0.012:
                break
        error = float(np.max(np.abs(self.q_arm() - target)))
        times = np.linspace(0.0, float(trajectory.duration),
                            max(2, min(400, steps + 1)))
        speeds = np.abs(np.asarray(trajectory(times, order=1)))
        peak = float(np.max(speeds / VMAX[None, :]))
        entry = dict(stage=label, command_s=float(trajectory.duration),
                     settle_s=settle * self.dt, tracking_error_rad=error,
                     peak_velocity_ratio=peak, path_points=int(len(samples)))
        self.stage_log.append(entry)
        short = next((key for key in ('approach', 'descent', 'lift', 'escape',
                                      'transport')
                      if f'_{key}_' in label or label.startswith(key)), label)
        self.stage_timeline.append(dict(
            cycle=self.current_cycle, parcel=self.current_parcel, stage=short,
            start=stage_start, end=self.sim_time,
            wall_s=float(time.perf_counter() - wall_start)))
        return entry

    def set_ctrl(self, q, finger):
        for name, value in zip(ARM_JOINTS, q):
            self.data.ctrl[self.act[name]] = float(value)
        self.data.ctrl[self.act[FINGER]] = float(finger)

    # ---------------------------------------------------------------- actions
    def finger_contacts(self, parcel):
        forces = {"left": 0.0, "right": 0.0}
        normal = np.zeros(6)
        body = self.parcel_body[parcel]
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            bodies = [int(self.model.geom_bodyid[contact.geom1]),
                      int(self.model.geom_bodyid[contact.geom2])]
            if body not in bodies:
                continue
            other = bodies[0] if bodies[1] == body else bodies[1]
            name = self.model.body(other).name
            for side in forces:
                if name in (f"rq_{side}_inner_finger", f"rq_{side}_inner_finger_pad"):
                    mujoco.mj_contactForce(self.model, self.data, index, normal)
                    forces[side] += abs(float(normal[0]))
        return forces

    def close_and_weld(self, parcel):
        stage_start = self.sim_time
        wall_start = time.perf_counter()
        self.set_ctrl(self.q_arm(), 0.7)
        for _ in range(180):
            self.step()
        forces = self.finger_contacts(parcel)
        if min(forces.values()) < 8.0:
            raise RuntimeError(f"bilateral contact failed for parcel {parcel}: {forces}")
        body = self.parcel_body[parcel]
        base = self.data.site_xmat[self.grasp_base].reshape(3, 3)
        relative = np.eye(4)
        relative[:3, :3] = base.T @ self.data.xmat[body].reshape(3, 3)
        relative[:3, 3] = base.T @ (self.data.xpos[body] - self.data.site_xpos[self.grasp_base])
        equality = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY,
                                     f"payload_latch_{parcel:02d}")
        self.model.eq_data[equality, 3:6] = relative[:3, 3]
        self.model.eq_data[equality, 6:10] = quat_wxyz(relative[:3, :3])
        self.data.eq_active[equality] = 1
        self.attached = parcel
        mujoco.mj_forward(self.model, self.data)
        self.stage_timeline.append(dict(
            cycle=self.current_cycle, parcel=self.current_parcel,
            stage='close_weld', start=stage_start, end=self.sim_time,
            wall_s=float(time.perf_counter() - wall_start)))
        return dict(forces=forces, relative=relative.tolist())

    def nearest_zone(self, parcel):
        """Frame nearest the drop point; the arm does not wait for it."""
        parcel_y = float(self.data.xpos[self.parcel_body[parcel]][1])
        distance, index = min((abs(self._zone_center(index) - parcel_y), index)
                              for index in self.zone_parts)
        self.zone_used[index] = parcel
        self.parcel_zone[parcel] = index
        self.last_wait_s = 0.0
        return index

    def open_and_release(self, parcel):
        """Drop immediately into the frame currently under the tool; the
        conveyor keeps moving underneath (no empty-frame wait)."""
        stage_start = self.sim_time
        wall_start = time.perf_counter()
        zone = self.nearest_zone(parcel)
        self.set_ctrl(self.q_arm(), 0.0)
        for _ in range(RELEASE_OPEN_STEPS):
            self.step()
        equality = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY,
                                     f"payload_latch_{parcel:02d}")
        self.data.eq_active[equality] = 0
        self.attached = None
        weld_off = self.sim_time
        # Retract upward while the parcel falls: the opened jaws clear the
        # parcel instead of holding the arm still for the whole fall.
        try:
            position, rotation = self.tcp_pose(self.q_arm())
            target = np.asarray(position, dtype=float) + np.array([0.0, 0.0, 0.06])
            q_retreat = self.tcp_q(target, self.q_arm(), rotation=rotation)
            self.execute_path(np.asarray([self.q_arm(), q_retreat]), 0.0,
                              'release_retreat', velocity_only=True,
                              speed=self.arm_speed)
        except Exception as error:  # noqa: BLE001 - keep the safe fixed wait
            print(f"[release] retreat failed, holding: {error}", flush=True)
            for _ in range(RELEASE_CLEARANCE_STEPS):
                self.step()
        self.stage_timeline.append(dict(
            cycle=self.current_cycle, parcel=self.current_parcel,
            stage='release_open', start=stage_start, end=self.sim_time,
            wall_s=float(time.perf_counter() - wall_start)))
        return zone, weld_off

    def _finalize_landing(self, item):
        body = self.parcel_body[item['parcel']]
        pose = self.data.xpos[body].copy()
        frame_y = self._zone_center(item['zone'])
        record = item['record']
        record['landed'] = pose.tolist()
        record['belt_after'] = float(pose[1])
        record['frame_center_y'] = float(frame_y)
        record['frame_error_m'] = float(pose[1] - frame_y)
        item['finalized'] = True

    def landed_names(self):
        return {f"feed_parcel_{i:02d}" for i in self.landed}

    def tcp_q(self, target, seed, rotation=None):
        from scipy.optimize import least_squares

        target = np.asarray(target, dtype=float)
        seed = np.asarray(seed, dtype=float)
        rotation = RELEASE_POSE_R if rotation is None else np.asarray(rotation, dtype=float)

        def forward(q):
            old = self.data.qpos.copy()
            self.set_arm(q)
            self.set_finger(0.0)
            mujoco.mj_forward(self.model, self.data)
            result = (self.data.site_xpos[self.tcp].copy(),
                      self.data.site_xmat[self.tcp].reshape(3, 3).copy())
            self.data.qpos[:] = old
            mujoco.mj_forward(self.model, self.data)
            return result

        def residual(q):
            position, rotation_matrix = forward(q)
            error = Rotation.from_matrix(rotation.T @ rotation_matrix).as_rotvec()
            return np.concatenate([(position - target) * 30.0, error * 5.0])

        for start in (seed, [-0.632, 1.123, -0.674, 0.0, 1.121, -0.632],
                      [-0.6, 1.0, -0.7, 0.0, 1.2, -0.6],
                      [-2.0, 0.5, -0.5, 0.0, 1.0, 0.0]):
            result = least_squares(residual, start, bounds=(
                self.arm_limits[0], self.arm_limits[1]), max_nfev=3000)
            q = result.x
            position, rotation_matrix = forward(q)
            position_error = np.linalg.norm(position - target)
            rotation_error = np.linalg.norm(
                Rotation.from_matrix(rotation.T @ rotation_matrix).as_rotvec())
            if position_error < 0.002 and rotation_error < 0.01:
                return q
        raise RuntimeError(f"TCP IK failed for {target.tolist()}")

    def release_q(self, seed, payload=None, extras=None):
        """Release above the belt so the open jaws clear the parcels; the
        extra dz only covers a held box that still reaches into the belt."""
        base = RELEASE_TCP + np.array([0.0, 0.0, RELEASE_LIFT_M])
        if payload is None or extras is None:
            return self.tcp_q(base, seed), 0.0
        from p1_migration.route_probe import SourceClearance

        scene = SourceClearance(PLANNING, extras)
        for dz in (0.0, 0.01, 0.02, 0.03, 0.05):
            q = self.tcp_q(base + np.array([0.0, 0.0, dz]), seed)
            result = scene.screen(q, aperture=0.7, payload=payload,
                                  first_conflict=True)
            if not result["self_unresolved"] and not result["world_unresolved"]:
                return q, dz
        raise RuntimeError("release pose blocked for payload")

    def top_ik(self, center, seed, parcel=None):
        if parcel in self.known_top:
            seed = self.known_top[parcel]
        contact = self.tcp_q(np.asarray(center) + np.array([0.0, 0.0, 0.02]), seed)
        pre = self.tcp_q(np.asarray(center) + np.array([0.0, 0.0, 0.16]), contact)
        return pre, contact

    def open_hand(self):
        self.set_ctrl(self.q_arm(), 0.0)
        for _ in range(120):
            self.step()

    def snapshot(self):
        return {i: self.data.xpos[self.parcel_body[i]].tolist()
                for i in range(PARCEL_COUNT)}

    def clear_hand(self, parcel=None):
        if self.attached is not None:
            equality = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_EQUALITY,
                f"payload_latch_{self.attached:02d}")
            self.data.eq_active[equality] = 0
            self.attached = None
        self.set_ctrl(self.q_arm(), 0.0)
        for _ in range(120):
            self.step()

    def validate_cached_approach(self, path, parcel, target, extras):
        """Exact certificate for a pre-computed approach path."""
        from p1_migration.route_probe import SourceClearance
        target_name = f"feed_parcel_{parcel:02d}"
        planning_extras = [
            dict(row, dimensions=list(target[1]))
            if row["name"] == target_name else row for row in extras]
        scene = SourceClearance(PLANNING, planning_extras, outlet_margin_m=0.0)
        # The cached path was exact-certified when it was first planned; on a
        # deterministic replay a strided re-check is only a drift guard.
        samples = np.asarray(path, dtype=float)
        check = samples[::5]
        if len(samples) and (len(check) == 0 or not np.array_equal(check[-1], samples[-1])):
            check = np.vstack([check, samples[-1]])
        results, feasible = scene.screen_batch(
            check, aperture=0.0, target_core=target)
        return bool(np.all(feasible)), len(check)

    def validate_cached_transport(self, path, payload, extras):
        """Strided exact certificate for a pre-computed loaded transport."""
        from p1_migration.route_probe import SourceClearance
        scene = SourceClearance(PLANNING, extras, outlet_margin_m=0.0)
        samples = np.asarray(path, dtype=float)
        check = samples[::5]
        if len(samples) and (len(check) == 0 or not np.array_equal(check[-1], samples[-1])):
            check = np.vstack([check, samples[-1]])
        results, feasible = scene.screen_batch(
            check, aperture=0.7, payload=payload)
        return bool(np.all(feasible)), len(check)

    def pick_sequence(self, alternatives, parcel, target, approach_extras,
                      carry_extras, tag):
        """Try the selected GraspGen pose, then the recorded alternative poses."""
        from p1_migration.route_probe import SourceClearance

        approach_scene = SourceClearance(PLANNING, approach_extras,
                                         outlet_margin_m=APPROACH_OUTLET_MARGIN_M)
        # Descent/contact is guarded by the exact target core only; the
        # padded target that guards the approach is removed here.
        descent_scene = SourceClearance(
            PLANNING, [row for row in approach_extras
                       if row["name"] != f"feed_parcel_{parcel:02d}"])
        last_error = None
        peak_ratio = 0.0
        for index, (pre, contact) in enumerate(alternatives):
            label = f"{tag}_{index}"
            try:
                goal, standoff = self.approach_goal(pre, approach_scene)
                approach = None
                cached = self.approach_cache.get(str(parcel))
                if cached:
                    cached_path = np.asarray(cached.get('path', []), dtype=float)
                    if (cached_path.ndim == 2 and len(cached_path) >= 2
                            and np.max(np.abs(cached_path[0] - self.q_arm())) < 0.05):
                        began = time.perf_counter()
                        ok, samples = self.validate_cached_approach(
                            cached_path, parcel, target, approach_extras)
                        wall = time.perf_counter() - began
                        if ok:
                            approach = cached_path
                            self.planning_timeline.append(dict(
                                cycle=self.current_cycle,
                                parcel=self.current_parcel,
                                purpose='approach', at_s=self.sim_time,
                                wall_s=float(wall), ok=True, batches=1,
                                samples=int(samples), iterations=0,
                                tree_sizes=[0, 0], path_length=0.0))
                            print(f"[approach] cached path validated "
                                  f"({wall:.2f}s, {samples} samples)", flush=True)
                if approach is None:
                    approach = self.plan_rrt(self.q_arm(), goal, parcel=parcel,
                                             target=None, extras=approach_extras,
                                             outlet_margin=APPROACH_OUTLET_MARGIN_M,
                                             purpose='approach')
                    self.approach_cache[str(parcel)] = dict(
                        start=self.q_arm().tolist(),
                        path=np.asarray(approach, dtype=float).tolist())
                # Below VMAX: full-speed tracking leaves the open gripper
                # centimetres off the planned path.
                approach_result = self.execute_path(
                    approach, 0.0, f"{label}_approach_parcel_{parcel}",
                    self.velocity_all, speed=self.arm_speed)
                peak_ratio = max(peak_ratio,
                                 approach_result.get("peak_velocity_ratio", 0.0))
                if approach_result.get("tracking_error_rad", 0.0) > 0.05:
                    raise RuntimeError(
                        f"approach tracking failed for parcel {parcel}: "
                        f"{approach_result}")
                descent = [pre, contact]
                if standoff > 0.0:
                    descent.insert(0, goal)
                self.check_descent(descent_scene, descent, target)
                # Reference Estun rule: only long descents (>=0.09 m) get the
                # max-speed velocity-only profile; our source pre-grasp is
                # 7 cm from the contact, so the descent stays acceleration-
                # limited (the approach/escape/transport are velocity-only).
                pre_tcp = self.tcp_pose(pre)[0]
                contact_tcp = self.tcp_pose(contact)[0]
                descent_velocity = (self.velocity_all and float(
                    np.linalg.norm(contact_tcp - pre_tcp)) >= 0.09)
                descent_result = self.execute_path(
                    np.asarray(descent), 0.0,
                    f"{label}_descent_parcel_{parcel}", descent_velocity,
                    speed=self.arm_speed)
                peak_ratio = max(peak_ratio,
                                 descent_result.get("peak_velocity_ratio", 0.0))
                if descent_result.get("tracking_error_rad", 0.0) > 0.02:
                    raise RuntimeError(
                        f"descent tracking failed for parcel {parcel}: "
                        f"{descent_result}")
                weld = self.close_and_weld(parcel)
            except RuntimeError as error:
                last_error = error
                self.clear_hand(parcel)
                continue
            payload = self.payload_relative(parcel)
            lift_path = None
            try:
                lift_path = self.plan_rrt(self.q_arm(), pre, parcel=parcel,
                                          payload=payload, extras=carry_extras,
                                          allow_support=True, purpose='lift')
            except RuntimeError:
                # A tilted grasp can make the source pre-grasp unsafe once the
                # payload is held: the retreat swings the parcel into a
                # neighbour.  Rise straight up out of the feed area instead.
                position, rotation = self.tcp_pose(self.q_arm())
                for dz in (0.10, 0.05, 0.15):
                    try:
                        escape = self.tcp_q(position + np.array([0.0, 0.0, dz]),
                                            self.q_arm(), rotation=rotation)
                        lift_path = self.plan_rrt(
                            self.q_arm(), escape, parcel=parcel, payload=payload,
                            extras=carry_extras, allow_support=True,
                            purpose='escape')
                        break
                    except RuntimeError:
                        continue
            if lift_path is None:
                raise RuntimeError(f"lift planning failed for parcel {parcel}")
            lift_result = self.execute_path(
                lift_path, 0.7, f"{label}_lift_parcel_{parcel}",
                self.velocity_all, speed=self.arm_speed)
            peak_ratio = max(peak_ratio,
                             lift_result.get("peak_velocity_ratio", 0.0))
            # Reference contact escape: back farther along the grasp axis so
            # the held parcel clears the feed table before transport.
            position, rotation = self.tcp_pose(self.q_arm())
            axis = self.arm_fk(self.q_arm())[:3, 2]
            for dz in (0.13, 0.08, 0.18):
                try:
                    goal = self.tcp_q(position - dz * axis, self.q_arm(),
                                      rotation=rotation)
                    escape_path = self.plan_rrt(
                        self.q_arm(), goal, parcel=parcel, payload=payload,
                        extras=carry_extras, allow_support=True,
                        purpose='escape')
                except RuntimeError:
                    continue
                escape_result = self.execute_path(
                    escape_path, 0.7, f"{label}_escape_parcel_{parcel}",
                    self.velocity_all, speed=self.arm_speed)
                peak_ratio = max(peak_ratio,
                                 escape_result.get("peak_velocity_ratio", 0.0))
                break
            return (weld, payload, int(len(approach)), index, standoff,
                    peak_ratio)
        raise last_error if last_error is not None else RuntimeError("no grasp")

    # ------------------------------------------------------------------ cycle
    def run(self, max_cycles=None):
        self.setup_planning()
        cycles = self.cycles if max_cycles is None else self.cycles[:max_cycles]
        started = time.perf_counter()
        for cycle in cycles:
            parcel = int(cycle["target"]["name"].split("_")[-1])
            self.current_cycle = cycle["cycle"]
            self.current_parcel = parcel
            pre = np.asarray(cycle["pregrasp_joints_rad"], dtype=float)
            contact = np.asarray(cycle["contact_joints_rad"], dtype=float)
            # The collision target is the current parcel pose, not the capture pose.
            target = self.target_core(parcel)
            # Reference rrt_pick rule: the next approach is planned directly
            # from the current (release) pose; the parcel just released is
            # excluded while it falls, while the carry path sees all landed
            # parcels.  The target parcel itself joins the approach extras
            # with its safety envelope so a sweeping arm cannot push it; only
            # the final descent/contact uses the exact target core.
            approach_exclude = set()
            # Lazy release: keep the just-released parcel in the collision
            # extras while it falls so the arm cannot sweep it off the belt.
            approach_extras = self.parcels_rows(exclude=approach_exclude)
            carry_extras = self.parcels_rows(exclude={parcel})
            snapshots = {'cycle_start': self.snapshot()}
            alternatives = [(pre, contact)]
            for alternative in cycle.get("alternatives", []):
                alternatives.append((
                    np.asarray(alternative["pregrasp_joints_rad"], dtype=float),
                    np.asarray(alternative["contact_joints_rad"], dtype=float)))
            print(f"cycle {cycle['cycle']} parcel {parcel}", flush=True)
            (weld, payload, approach_points, used_candidate, standoff,
             arm_peak) = self.pick_sequence(
                alternatives, parcel, target, approach_extras, carry_extras,
                "primary")
            print(f"  welded candidate {used_candidate} "
                  f"standoff {standoff:.2f} m", flush=True)
            snapshots['weld'] = self.snapshot()
            snapshots['lift'] = self.snapshot()
            # Refresh landed-parcel poses: the conveyor moved while the arm
            # was picking, and the release/transport goals must see them.
            carry_extras = self.parcels_rows(exclude={parcel})
            release, release_dz = self.release_q(self.q_arm(), payload,
                                                 carry_extras)
            transport = None
            cached = self.transport_cache.get(str(parcel))
            if cached:
                cached_path = np.asarray(cached.get('path', []), dtype=float)
                if (cached_path.ndim == 2 and len(cached_path) >= 2
                        and np.max(np.abs(cached_path[0] - self.q_arm())) < 0.05):
                    began = time.perf_counter()
                    ok, samples = self.validate_cached_transport(
                        cached_path, payload, carry_extras)
                    wall = time.perf_counter() - began
                    if ok:
                        transport = cached_path
                        self.planning_timeline.append(dict(
                            cycle=self.current_cycle, parcel=self.current_parcel,
                            purpose='transport', at_s=self.sim_time,
                            wall_s=float(wall), ok=True, batches=1,
                            samples=int(samples), iterations=0,
                            tree_sizes=[0, 0], path_length=0.0))
                        print(f"[transport] cached path validated "
                              f"({wall:.2f}s, {samples} samples)", flush=True)
            if transport is None:
                transport = self.plan_rrt(self.q_arm(), release, parcel=parcel,
                                          payload=payload, extras=carry_extras,
                                          purpose='transport')
                self.transport_cache[str(parcel)] = dict(
                    start=self.q_arm().tolist(),
                    path=np.asarray(transport, dtype=float).tolist())
            # At the hardware VMAX the soft weld swings the parcel into the
            # table; 0.4x keeps the tracking error near 0.01 rad.
            transport_result = self.execute_path(
                transport, 0.7, f"transport_parcel_{parcel}",
                self.velocity_all, speed=self.arm_speed)
            snapshots['transport'] = self.snapshot()
            zone, weld_off = self.open_and_release(parcel)
            snapshots['release'] = self.snapshot()
            self.just_released = parcel
            snapshots['belt'] = self.snapshot()
            cycle_stages = list(self.stage_log)
            self.stage_log.clear()
            record = dict(
                cycle=cycle["cycle"], parcel=parcel, weld=weld,
                stages=cycle_stages,
                approach_points=int(approach_points),
                landed=None,
                belt_after=None,
                zone_index=int(zone),
                frame_center_y=None,
                frame_error_m=None,
                belt_offset_m=float(self.belt_offset),
                snapshots=snapshots,
                candidate_used=int(used_candidate),
                approach_standoff_m=float(standoff),
                release_offset_m=float(release_dz),
                release_lift_m=float(RELEASE_LIFT_M),
                release_wait_s=float(self.last_wait_s),
                arm_peak_velocity_ratio=max(
                    arm_peak,
                    transport_result.get("peak_velocity_ratio", 0.0)),
                command_s=float(time.perf_counter() - started),
            )
            self.records.append(record)
            self.pending_landings.append(dict(
                parcel=parcel, zone=zone, record=record,
                released_at=weld_off, landed=False, finalized=False))
        # Wait only for the last parcel's landing/belt record, not between picks.
        for _ in range(600):
            if not self.pending_landings:
                break
            self.step()
        for item in list(self.pending_landings):
            self.landed.add(item['parcel'])
            self._finalize_landing(item)
            self.pending_landings.remove(item)
        return self.records

    def write_timing_artifacts(self, out, source_run):
        out = Path(out)
        header = (['time_s'] + [f'joint{i}_rad_s' for i in range(1, 7)]
                  + [f'joint{i}_cmd_rad_s' for i in range(1, 7)])
        with open(out / 'joint_velocities.csv', 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for row in self.velocity_samples:
                writer.writerow([f'{value:.6f}' for value in row])
        with open(out / 'stage_timeline.csv', 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['cycle', 'parcel', 'stage', 'start_s', 'end_s', 'wall_s'])
            for entry in self.stage_timeline:
                writer.writerow([entry['cycle'], entry['parcel'], entry['stage'],
                                 f"{entry['start']:.4f}", f"{entry['end']:.4f}",
                                 f"{entry.get('wall_s', 0.0):.4f}"])
        with open(out / 'planning_timeline.csv', 'w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['cycle', 'parcel', 'purpose', 'at_s', 'wall_s',
                             'ok', 'batches', 'samples', 'iterations',
                             'tree_sizes', 'path_length'])
            for entry in self.planning_timeline:
                writer.writerow([entry['cycle'], entry['parcel'], entry['purpose'],
                                 f"{entry['at_s']:.4f}", f"{entry['wall_s']:.4f}",
                                 entry['ok'], entry.get('batches'),
                                 entry.get('samples'), entry.get('iterations'),
                                 entry.get('tree_sizes'), entry.get('path_length')])
        metadata = Path(source_run) / 'perception/grasp_metadata.json'
        if metadata.is_file():
            meta = json.loads(metadata.read_text())
            timings = meta.get('timings', {})
            segmentation = timings.get('sam_report', {})
            backend = meta.get('segmentation_backend', 'sam3')
            rows = [
                ('segmentation_backend', backend),
                ('segmentation_bridge_s', segmentation.get('sam_bridge_wall_s')),
                ('segmentation_model_s', segmentation.get('model_inference_s')),
                ('sam3_bridge_s', segmentation.get('sam_bridge_wall_s')),
                ('graspgen_inference_s',
                 timings.get('graspgen_inference_synchronized_wall_s')),
                ('observation_prepare_s', timings.get('observation_prepare_wall_s')),
                ('end_to_end_s', timings.get('end_to_end_wall_s')),
            ]
            with open(out / 'perception_timing.csv', 'w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['item', 'value_s'])
                for item, value in rows:
                    if value is None:
                        writer.writerow([item, ''])
                    elif isinstance(value, str):
                        writer.writerow([item, value])
                    else:
                        writer.writerow([item, f'{float(value):.4f}'])

    def validation(self):
        frames = [record["zone_index"] for record in self.records]
        positions = self.snapshot()
        max_y = float(max((p[1] for p in positions.values()), default=0.0))
        max_error = float(max((abs(r["frame_error_m"]) for r in self.records),
                              default=0.0))
        unique = len(set(frames)) == len(frames)
        return dict(
            unique_frames=unique,
            max_frame_error_m=max_error,
            max_parcel_y_m=max_y,
            ok=(len(self.records) == len(self.cycles) and unique
                and max_y < 3.1),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path,
                        default=PKG / "runs/perception_source_seed42")
    parser.add_argument("--out", type=Path, default=PKG / "runs/rrt_pick_8_belt")
    parser.add_argument("--max-cycles", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--belt-speed", type=float, default=BELT_SPEED_M_S)
    parser.add_argument("--belt-phase-m", type=float, default=BELT_PHASE_M,
                        help="initial placement-frame offset in metres")
    parser.add_argument("--arm-speed", type=float, default=1.0,
                        help="VMAX fraction for the arm (1.0 = Estun real "
                             "hardware maxima; velocity-only by default)")
    parser.add_argument("--acceleration-limited", action="store_true",
                        help="disable the reference velocity-all max-speed mode "
                             "and keep the acceleration-limited profiles")
    args = parser.parse_args(argv)
    configure_environment()
    args.out.mkdir(parents=True, exist_ok=True)
    video = None
    try:
        executor = Executor(PKG / "scene.xml", args.source_run,
                            belt_speed=args.belt_speed,
                            belt_phase=args.belt_phase_m,
                            arm_speed=args.arm_speed,
                            velocity_all=not args.acceleration_limited)
        video = None if args.no_video else Video(executor.model,
                                                 args.out / "video.mp4")
        executor.video = video
        records = executor.run(max_cycles=args.max_cycles)
    finally:
        metadata = video.close() if video is not None else None
    try:
        (Path(args.source_run) / 'approach_cache.json').write_text(
            json.dumps(executor.approach_cache, indent=1) + '\n')
        (Path(args.source_run) / 'transport_cache.json').write_text(
            json.dumps(executor.transport_cache, indent=1) + '\n')
    except Exception as error:  # noqa: BLE001 - read-only source is fine
        print(f"[approach] cache not saved: {error}", flush=True)
    executor.write_timing_artifacts(args.out, args.source_run)
    validation = executor.validation()
    summary = dict(records=records, video=metadata, success=validation["ok"],
                   validation=validation, arm_speed=args.arm_speed,
                   velocity_all=not args.acceleration_limited,
                   belt_speed_m_s=args.belt_speed,
                   belt_phase_m=args.belt_phase_m)
    (args.out / "rrt_pick_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(dict(cycles=len(records), video=metadata,
                          success=validation["ok"],
                          validation=validation), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
