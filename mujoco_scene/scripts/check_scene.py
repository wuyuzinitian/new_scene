#!/usr/bin/env python3
"""Headless physics and rendering check for the P1 MuJoCo scene.

Checks:
  * ``ready`` keyframe exists; the arm settles under gravity with small error
  * the eight feed parcels stay on the 30-degree belt (no slider/tipping)
  * the gripper closes and reopens under its position actuator
  * both cameras render non-blank images

Run:
    MUJOCO_GL=egl ~/mujoco_env/bin/python scripts/check_scene.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

PKG = Path(__file__).resolve().parents[1]
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
PARCEL_COUNT = 8
FINGER = "rq_finger_joint"
FINGER_ACTUATOR = "rq_finger_joint_drive"
MAX_ARM_ERROR_RAD = 0.05
MAX_PARCEL_DRIFT_M = 0.02
MAX_PARCEL_SPEED_M_S = 0.01


def settle(model, data, seconds):
    start = data.xpos.copy()
    parcel_bodies = [f"feed_parcel_{i:02d}" for i in range(PARCEL_COUNT)]
    body_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in parcel_bodies
    }
    joint_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in parcel_bodies
    }
    initial = {name: data.xpos[body_ids[name]].copy() for name in parcel_bodies}
    arm_start = {
        name: data.qpos[model.jnt_qposadr[mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )]]
        for name in ARM_JOINTS
    }
    steps = int(round(seconds / model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(model, data)
    arm_errors = {}
    for name in ARM_JOINTS:
        address = model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ]
        arm_errors[name] = float(abs(data.qpos[address] - arm_start[name]))
    parcels = {}
    for name in parcel_bodies:
        drift = float(np.linalg.norm(data.xpos[body_ids[name]] - initial[name]))
        dof = model.jnt_dofadr[joint_ids[name]]
        speed = float(np.linalg.norm(data.qvel[dof : dof + 3]))
        parcels[name] = dict(drift_m=drift, speed_m_s=speed,
                             position=data.xpos[body_ids[name]].tolist())
    return dict(
        seconds=seconds,
        arm_error_rad=arm_errors,
        parcels=parcels,
        finite=bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
    )


def gripper_check(model, data, seconds=1.5):
    mujoco.mj_resetDataKeyframe(model, data, 0)
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, FINGER)
    address = model.jnt_qposadr[joint_id]
    actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, FINGER_ACTUATOR)
    pads = {
        side: mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_pad_site"
        )
        for side in ("left", "right")
    }
    steps = int(round(seconds / model.opt.timestep))

    def pad_gap():
        mujoco.mj_forward(model, data)
        return float(np.linalg.norm(
            data.site_xpos[pads["left"]] - data.site_xpos[pads["right"]]
        ))

    open_gap = pad_gap()
    data.ctrl[actuator_id] = 0.7
    for _ in range(steps):
        mujoco.mj_step(model, data)
    closed_value = float(data.qpos[address])
    closed_gap = pad_gap()
    data.ctrl[actuator_id] = 0.0
    for _ in range(steps):
        mujoco.mj_step(model, data)
    open_value = float(data.qpos[address])
    reopened_gap = pad_gap()
    return dict(
        open_gap_m=open_gap,
        closed_gap_m=closed_gap,
        reopened_gap_m=reopened_gap,
        closed_joint_rad=closed_value,
        reopened_joint_rad=open_value,
    )


def render(model, data, out_dir: Path):
    import numpy as np
    from PIL import Image

    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("rgbd", "overview", "overview_isaac", "feed", "pick_closeup", "video"):
        camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if camera < 0:
            raise ValueError(f"Missing camera {name}")
        renderer.update_scene(data, camera=camera)
        image = renderer.render()
        path = out_dir / f"{name}.png"
        Image.fromarray(image).save(path)
        results[name] = dict(path=str(path), mean=float(np.mean(image)),
                             std=float(np.std(image)))
    renderer.close()
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--render-dir", type=Path, default=PKG / "renders")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    model = mujoco.MjModel.from_xml_path(str(PKG / "scene.xml"))
    if model.nkey < 1:
        raise RuntimeError("scene has no keyframes")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    settle_result = settle(model, data, args.seconds)
    gripper_result = gripper_check(model, data)

    checks = {
        "finite": settle_result["finite"],
        "arm_follows": max(settle_result["arm_error_rad"].values()) <= MAX_ARM_ERROR_RAD,
        "parcels_stable": all(
            parcel["drift_m"] <= MAX_PARCEL_DRIFT_M
            and parcel["speed_m_s"] <= MAX_PARCEL_SPEED_M_S
            for parcel in settle_result["parcels"].values()
        ),
        "gripper_cycles": (
            gripper_result["closed_joint_rad"] > 0.5
            and gripper_result["reopened_joint_rad"] < 0.1
            and gripper_result["closed_gap_m"] < 0.5 * gripper_result["open_gap_m"]
        ),
    }
    images = {} if args.no_render else render(model, data, args.render_dir)
    checks["images"] = all(item["std"] > 5.0 for item in images.values())

    summary = dict(
        model=dict(nq=int(model.nq), nv=int(model.nv), nu=int(model.nu),
                   neq=int(model.neq), nkey=int(model.nkey)),
        checks=checks,
        settle=settle_result,
        gripper=gripper_result,
        images=images,
        passed=all(checks.values()),
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
