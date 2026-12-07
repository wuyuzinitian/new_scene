#!/usr/bin/env python3
"""Verify that every front-staged parcel has a collision-free vertical top grasp.

The scene's 8 feed parcels sit on the outlet plate at the conveyor head.  This
script solves the same vertical TCP grasp used by make_transport_video.py for
each parcel (after the scene settles), reports the IK error/margin, and checks
that the grasp pose does not touch the scene or another parcel.

Run:
    ~/mujoco_env/bin/python scripts/check_reachability.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PKG = Path(__file__).resolve().parents[1]
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
PARCEL_COUNT = 8
TCP_SITE = "grasp_tcp_site"
LIMITS_LOW = np.array([-2.9670597284, -1.3962634016, -3.3161255788,
                       -3.3161255788, -2.0943951024, -6.2831853072])
LIMITS_HIGH = np.array([2.9670597284, 2.3561944902, 1.1344640138,
                        3.3161255788, 2.0943951024, 6.2831853072])
DESIRED_X = np.array([0.0, 1.0, 0.0])
DESIRED_Z = np.array([0.0, 0.0, -1.0])
R_DESIRED = np.column_stack([DESIRED_X, np.cross(DESIRED_Z, DESIRED_X), DESIRED_Z])
SEEDS = (
    ([-2.9, 1.5, -1.05, 0.0, 1.13, -2.9],
     [-1.5, 0.5, -0.5, 0.0, 1.5, -2.9],
     [-0.6, 1.0, -0.7, 0.0, 1.2, -0.6],
     [0.0, 1.2, -1.8, 0.0, 1.0, -2.9],
     [2.8, 0.8, -1.0, 0.0, 1.0, -2.9])
)


def robot_geom(name: str) -> bool:
    return name.startswith(("base_link", "link_", "adapter", "coupling",
                            "rq_", "flange", "grasp_"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--json-out", type=Path, default=PKG / "renders/reachability.json")
    args = parser.parse_args(argv)

    model = mujoco.MjModel.from_xml_path(str(PKG / "scene.xml"))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "ready")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    for _ in range(int(round(args.seconds / model.opt.timestep))):
        mujoco.mj_step(model, data)

    qadr = {
        name: int(model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ])
        for name in ARM_JOINTS
    }
    tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_SITE)
    ik_data = mujoco.MjData(model)
    parcel_bodies = {
        index: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"feed_parcel_{index:02d}")
        for index in range(PARCEL_COUNT)
    }

    def forward(q):
        ik_data.qpos[:] = 0.0
        for name, value in zip(ARM_JOINTS, q):
            ik_data.qpos[qadr[name]] = value
        mujoco.mj_forward(model, ik_data)
        return (
            ik_data.site_xpos[tcp_site].copy(),
            ik_data.site_xmat[tcp_site].reshape(3, 3).copy(),
        )

    def solve(target):
        def residual(q):
            position, rotation = forward(q)
            error = Rotation.from_matrix(R_DESIRED.T @ rotation).as_rotvec()
            return np.concatenate([(position - target) * 30.0, error * 5.0])

        best = None
        for seed in SEEDS:
            result = least_squares(
                residual, seed, bounds=(LIMITS_LOW, LIMITS_HIGH), max_nfev=4000
            )
            q = result.x
            position, rotation = forward(q)
            position_error = np.linalg.norm(position - target)
            rotation_error = np.linalg.norm(
                Rotation.from_matrix(R_DESIRED.T @ rotation).as_rotvec()
            )
            if position_error <= 0.002 and rotation_error <= 0.01:
                margin = float(np.min(np.minimum(q - LIMITS_LOW, LIMITS_HIGH - q)))
                if best is None or margin > best["margin"]:
                    best = dict(q=q, margin=margin, position_error=position_error,
                                rotation_error=rotation_error)
        return best

    check_data = mujoco.MjData(model)
    records = []
    passed = True
    for index in range(PARCEL_COUNT):
        center = data.xpos[parcel_bodies[index]].copy()
        target = center + np.array([0.0, 0.0, 0.02])
        solution = solve(target)
        record = dict(
            index=index,
            body=f"feed_parcel_{index:02d}",
            center_world_m=center.tolist(),
            target_tcp_world_m=target.tolist(),
            reachable=solution is not None,
        )
        if solution is None:
            passed = False
            records.append(record)
            continue
        record.update(
            q_rad=solution["q"].tolist(),
            margin_rad=solution["margin"],
            position_error_m=solution["position_error"],
            rotation_error_rad=solution["rotation_error"],
        )
        # Collision screen at the solved grasp pose.
        check_data.qpos[:] = data.qpos
        for name, value in zip(ARM_JOINTS, solution["q"]):
            check_data.qpos[qadr[name]] = value
        mujoco.mj_forward(model, check_data)
        own = f"feed_parcel_{index:02d}_collision"
        scene_contacts, other_parcel_contacts = set(), set()
        for contact_index in range(check_data.ncon):
            contact = check_data.contact[contact_index]
            names = [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or "",
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or "",
            ]
            robot = [name for name in names if robot_geom(name)]
            if not robot or len(robot) == 2:
                continue
            other = next(name for name in names if name not in robot)
            if other == own:
                continue
            if other.startswith("feed_parcel_"):
                other_parcel_contacts.add(tuple(sorted(names)))
            else:
                scene_contacts.add(tuple(sorted(names)))
        record["scene_contacts"] = sorted(scene_contacts)
        record["other_parcel_contacts"] = sorted(other_parcel_contacts)
        record["collision_free"] = not scene_contacts and not other_parcel_contacts
        if not record["collision_free"]:
            passed = False
        records.append(record)

    summary = dict(
        passed=passed,
        settle_seconds=args.seconds,
        grasp="vertical top grasp, fingers closing along world Y",
        records=records,
    )
    text = json.dumps(summary, indent=2)
    print(text)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(text + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
