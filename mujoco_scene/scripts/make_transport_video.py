#!/usr/bin/env python3
"""Scripted pick -> lift -> transport -> release video for the P1 MuJoCo scene.

This is a deterministic scripted demonstration of the physics scene, not the
IsaacLab SAM3/GraspGen/cuRobo pipeline.  It solves ER7 IK for a vertical grasp
on feed parcel 0, closes the Robotiq hand, carries it to the empty centre
placement zone, opens the hand and lets the parcel settle.

Run:
    MUJOCO_GL=egl ~/mujoco_env/bin/python scripts/make_transport_video.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PKG = Path(__file__).resolve().parents[1]
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
FINGER = "rq_finger_joint"
TCP_SITE = "grasp_tcp_site"
PARCEL_BODY = "feed_parcel_00"
LIMITS_LOW = np.array([-2.9670597284, -1.3962634016, -3.3161255788,
                       -3.3161255788, -2.0943951024, -6.2831853072])
LIMITS_HIGH = np.array([2.9670597284, 2.3561944902, 1.1344640138,
                        3.3161255788, 2.0943951024, 6.2831853072])
POS_TOL = 0.002
ROT_TOL = 0.01

# Vertical top grasp, fingers closing along world Y.  The ER7 TCP local +z is
# the approach direction and local +x is the pad-closing direction.
DESIRED_X = np.array([0.0, 1.0, 0.0])
DESIRED_Z = np.array([0.0, 0.0, -1.0])
DESIRED_Y = np.cross(DESIRED_Z, DESIRED_X)
R_DESIRED = np.column_stack([DESIRED_X, DESIRED_Y, DESIRED_Z])

# Fixed targets in world coordinates.
MID = np.array([1.70, 0.00, 2.80])
PRE_RELEASE = np.array([2.2322, 0.0, 2.42])
RELEASE = np.array([2.2322, 0.0, 2.31])
GRASP_DX_ALONG_BELT = 0.03
PRE_HEIGHT = 0.16
GRASP_HEIGHT = 0.02
LIFT_HEIGHT = 0.17


class Recorder:
    def __init__(self, model, path, camera="video", every=20, fps=25,
                 width=1280, height=720):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if self.camera_id < 0:
            raise ValueError(f"Missing camera {camera}")
        self.every = max(1, int(every))
        self.fps = int(fps)
        self.width, self.height = int(width), int(height)
        self.steps = 0
        self.frames = 0
        self.dt = float(model.opt.timestep)
        self.renderer = mujoco.Renderer(model, self.height, self.width)
        self.writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps,
            (self.width, self.height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {self.path}")

    def tick(self, data):
        self.steps += 1
        if self.steps % self.every:
            return
        self.renderer.update_scene(data, camera=self.camera_id)
        frame = self.renderer.render()
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self, extra=None):
        self.writer.release()
        self.renderer.close()
        metadata = dict(
            video=str(self.path.resolve()), fps=self.fps, every_steps=self.every,
            frames=self.frames, physics_steps=self.steps,
            simulation_duration_s=round(self.steps * self.dt, 3),
            camera="video", width=self.width, height=self.height,
        )
        if extra:
            metadata.update(extra)
        self.path.with_suffix(self.path.suffix + ".json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        return metadata


class Controller:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.ik_data = mujoco.MjData(model)
        self.qadr = {
            name: int(model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ])
            for name in ARM_JOINTS + (FINGER,)
        }
        self.act = {
            name: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name + "_drive"))
            for name in ARM_JOINTS + (FINGER,)
        }
        self.tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
        self.ready = np.array([data.qpos[self.qadr[name]] for name in ARM_JOINTS])
        self.trace = []

    def forward(self, q):
        self.ik_data.qpos[:] = 0.0
        for name, value in zip(ARM_JOINTS, q):
            self.ik_data.qpos[self.qadr[name]] = value
        mujoco.mj_forward(self.model, self.ik_data)
        return (
            self.ik_data.site_xpos[self.tcp_site].copy(),
            self.ik_data.site_xmat[self.tcp_site].reshape(3, 3).copy(),
        )

    def solve(self, target, seed):
        def residual(q):
            position, rotation = self.forward(q)
            error = Rotation.from_matrix(R_DESIRED.T @ rotation).as_rotvec()
            return np.concatenate([(position - target) * 30.0, error * 5.0])

        candidates = [
            np.asarray(seed, dtype=float),
            self.ready,
            [-2.9, 1.5, -1.05, 0.0, 1.13, -2.9],
            [-1.5, 0.5, -0.5, 0.0, 1.5, -2.9],
            [-0.6, 1.0, -0.7, 0.0, 1.2, -0.6],
            [0.0, 1.2, -1.8, 0.0, 1.0, -2.9],
        ]
        best = None
        for start in candidates:
            result = least_squares(
                residual, start, bounds=(LIMITS_LOW, LIMITS_HIGH), max_nfev=4000
            )
            q = result.x
            position, rotation = self.forward(q)
            position_error = np.linalg.norm(position - target)
            rotation_error = np.linalg.norm(
                Rotation.from_matrix(R_DESIRED.T @ rotation).as_rotvec()
            )
            if position_error <= POS_TOL and rotation_error <= ROT_TOL:
                if best is None or np.linalg.norm(q - seed) < np.linalg.norm(best - seed):
                    best = q
        if best is None:
            raise RuntimeError(f"IK failed for {target.tolist()}")
        return best

    def move(self, q0, q1, duration, finger, recorder):
        steps = max(1, int(round(duration / self.model.opt.timestep)))
        q0 = np.asarray(q0, dtype=float)
        q1 = np.asarray(q1, dtype=float)
        for index in range(steps):
            s = (index + 1) / steps
            blend = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
            q = q0 + (q1 - q0) * blend
            self.command(q, finger)
            mujoco.mj_step(self.model, self.data)
            self.trace.append(self.data.xpos[self.parcel_id].copy())
            recorder.tick(self.data)
        self.command(q1, finger)

    def hold(self, q, finger, duration, recorder):
        self.move(q, q, duration, finger, recorder)

    def command(self, q, finger):
        for name, value in zip(ARM_JOINTS, q):
            self.data.ctrl[self.act[name]] = float(value)
        self.data.ctrl[self.act[FINGER]] = float(finger)

    @property
    def parcel_id(self):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, PARCEL_BODY)

    def robot_parcel_contacts(self):
        pairs = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
            ]
            if any(PARCEL_BODY in name for name in names) and any(
                name.startswith(("rq_", "grasp_", "adapter", "coupling")) for name in names
            ):
                pairs.add(tuple(sorted(names)))
        return pairs

    def robot_scene_contacts(self):
        pairs = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = [
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
                mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
            ]

            def robot(name):
                return name.startswith(
                    ("base_link", "link_", "adapter", "coupling", "rq_", "flange", "grasp_")
                )

            if robot(names[0]) != robot(names[1]) and not any(
                PARCEL_BODY in name for name in names
            ):
                pairs.add(tuple(sorted(names)))
        return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PKG / "renders/transport_demo.mp4")
    parser.add_argument("--camera", default="video")
    parser.add_argument("--every", type=int, default=20)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args(argv)

    model = mujoco.MjModel.from_xml_path(str(PKG / "scene.xml"))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    if key_id < 0:
        raise SystemExit("missing ready keyframe")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)

    controller = Controller(model, data)
    recorder = Recorder(model, args.out, camera=args.camera, every=args.every,
                        fps=args.fps, width=args.width, height=args.height)
    started = time.perf_counter()
    outcome = dict(success=False, scripted=True, perception_stack=False)
    try:
        # Settle at the authored ready pose while the video opens on the cell.
        controller.hold(controller.ready, 0.0, 1.0, recorder)

        parcel = data.xpos[controller.parcel_id].copy()
        parcel_quat = data.xquat[controller.parcel_id].copy()
        belt_rotation = Rotation.from_quat(parcel_quat[[1, 2, 3, 0]]).as_matrix()
        belt_x = belt_rotation[:, 0]
        grasp_center = parcel + belt_x * GRASP_DX_ALONG_BELT
        pre_grasp = grasp_center + np.array([0.0, 0.0, PRE_HEIGHT])
        grasp = grasp_center + np.array([0.0, 0.0, GRASP_HEIGHT])
        lift = grasp_center + np.array([0.0, 0.0, LIFT_HEIGHT])

        q_pre = controller.solve(pre_grasp, controller.ready)
        q_grasp = controller.solve(grasp, q_pre)
        q_lift = controller.solve(lift, q_grasp)
        q_mid = controller.solve(MID, q_grasp)
        q_pre_release = controller.solve(PRE_RELEASE, q_mid)
        q_release = controller.solve(RELEASE, q_pre_release)

        controller.move(controller.ready, q_pre, 2.5, 0.0, recorder)
        controller.move(q_pre, q_grasp, 1.5, 0.0, recorder)
        controller.command(q_grasp, 0.7)
        controller.hold(q_grasp, 0.7, 1.2, recorder)
        contacts = controller.robot_parcel_contacts()
        pad_contacts = {
            name for pair in contacts for name in pair if "inner_finger_pad" in name
        }
        if len(pad_contacts) < 2:
            raise RuntimeError(f"Both finger pads did not contact the parcel: {contacts}")

        controller.move(q_grasp, q_lift, 1.5, 0.7, recorder)
        lifted = data.xpos[controller.parcel_id].copy()
        if lifted[2] - parcel[2] < 0.10:
            raise RuntimeError(f"Parcel did not rise with the gripper: {lifted.tolist()}")

        controller.move(q_lift, q_mid, 2.5, 0.7, recorder)
        controller.move(q_mid, q_pre_release, 2.0, 0.7, recorder)
        controller.move(q_pre_release, q_release, 1.0, 0.7, recorder)
        controller.command(q_release, 0.0)
        controller.hold(q_release, 0.0, 2.5, recorder)
        released = data.xpos[controller.parcel_id].copy()
        if not (2.05 < released[0] < 2.45 and abs(released[1]) < 0.2
                and 2.18 < released[2] < 2.40):
            raise RuntimeError(f"Parcel did not land in the centre zone: {released.tolist()}")
        if controller.robot_parcel_contacts():
            raise RuntimeError(f"Parcel still in hand after release: "
                               f"{controller.robot_parcel_contacts()}")

        controller.move(q_release, controller.ready, 2.5, 0.0, recorder)
        controller.hold(controller.ready, 0.0, 0.5, recorder)
        outcome.update(
            success=True,
            parcel_start=parcel.tolist(),
            parcel_lifted=lifted.tolist(),
            parcel_final=released.tolist(),
            grasp_contacts=sorted(contacts),
            robot_scene_contacts=sorted(controller.robot_scene_contacts()),
        )
    except Exception as exc:  # noqa: BLE001 - keep the video/metadata for debugging
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metadata = recorder.close(outcome)
    print(json.dumps(metadata, indent=2))
    print(f"wall_s={time.perf_counter() - started:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
