#!/usr/bin/env python3
"""Render the approval-time static model for Scene 2 conveyor sorting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

from isaaclab.app import AppLauncher


REPO_DIR = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--parcel-count", type=int, default=8)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_DIR / "test_previews" / "scene2_conveyor_approval",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=30,
        help="Physics frames before the approval screenshot.",
    )
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=0.0,
        help="Keep the GUI open after capture; use a negative value until the window closes.",
    )
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    if args.device != "cpu":
        raise ValueError("Scene 2 uses CPU PhysX for future SurfaceGripper compatibility")
    if args.parcel_count != 8:
        raise ValueError("Scene 2 approval model requires exactly eight parcels")
    if args.settle_steps < 0:
        raise ValueError("settle steps must be non-negative")
    return args


ARGS = parse_args()
APP_LAUNCHER = AppLauncher(ARGS)
SIMULATION_APP = APP_LAUNCHER.app


import cv2
import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from isaaclab_pipeline.scene import convert_parcel_assets
from isaaclab_pipeline.piper_asset import (
    PIPER_ARM_JOINT_NAMES,
    create_piper_surface_gripper,
)
from isaaclab_pipeline.scene2_conveyor import (
    SCENE2_HOME_JOINTS,
    SCENE2_MONITOR_EYE_W,
    SCENE2_MONITOR_TARGET_W,
    build_scene2_cfg,
    scene2_layout_record,
)


def _step(scene, sim, dt, render):
    scene.write_data_to_sim()
    sim.step(render=render)
    scene.update(dt)


def run():
    out_dir = ARGS.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = convert_parcel_assets(ARGS.parcel_count, ARGS.seed)
    sim = SimulationContext(
        sim_utils.SimulationCfg(
            dt=0.01,
            render_interval=2,
            device="cpu",
            gravity=(0.0, 0.0, -9.81),
            enable_scene_query_support=True,
        )
    )
    sim.set_camera_view(
        eye=tuple(float(value) for value in SCENE2_MONITOR_EYE_W),
        target=tuple(float(value) for value in SCENE2_MONITOR_TARGET_W),
    )
    scene = InteractiveScene(build_scene2_cfg(assets, ARGS.seed, freeze_parcels=True))
    create_piper_surface_gripper(f"{scene.env_prim_paths[0]}/Robot/ee_link")
    sim.reset()
    scene.reset()
    robot = scene["robot"]
    joint_ids, _ = robot.find_joints(list(PIPER_ARM_JOINT_NAMES), preserve_order=True)
    home = torch.as_tensor([SCENE2_HOME_JOINTS], dtype=torch.float32)
    zeros = torch.zeros_like(home)
    robot.write_joint_state_to_sim(home, zeros, joint_ids=joint_ids)
    robot.set_joint_position_target(home, joint_ids=joint_ids)
    robot.set_joint_velocity_target(zeros, joint_ids=joint_ids)
    robot.write_data_to_sim()
    dt = sim.get_physics_dt()
    for _ in range(ARGS.settle_steps + 8):
        _step(scene, sim, dt, render=True)

    monitor_rgb = (
        scene["monitor_camera"].data.output["rgb"][0]
        .detach()
        .cpu()
        .numpy()[..., :3]
        .astype(np.uint8)
    )
    overview_path = out_dir / "scene2_overview.png"
    if not cv2.imwrite(
        str(overview_path), cv2.cvtColor(monitor_rgb, cv2.COLOR_RGB2BGR)
    ):
        raise RuntimeError(f"failed to write {overview_path}")
    top_rgb = (
        scene["approval_top_camera"].data.output["rgb"][0]
        .detach()
        .cpu()
        .numpy()[..., :3]
        .astype(np.uint8)
    )
    top_path = out_dir / "scene2_layout_top.png"
    if not cv2.imwrite(str(top_path), cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"failed to write {top_path}")
    layout = scene2_layout_record()
    layout.update(
        {
            "seed": ARGS.seed,
            "parcel_count": ARGS.parcel_count,
            "freeze_parcels": True,
            "overview": str(overview_path),
            "top_view": str(top_path),
            "asset_ids": [asset.asset_id for asset in assets],
        }
    )
    layout_path = out_dir / "scene2_layout.json"
    layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    print(f"overview={overview_path}")
    print(f"top_view={top_path}")
    print(f"layout={layout_path}")
    print(f"maximum_task_distance_to_robot_m={layout['maximum_task_distance_to_robot_m']:.3f}")

    started = time.perf_counter()
    while SIMULATION_APP.is_running() and (
        ARGS.hold_seconds < 0
        or time.perf_counter() - started < ARGS.hold_seconds
    ):
        _step(scene, sim, dt, render=True)
    return 0


def main():
    exit_code = 0
    try:
        run()
    except BaseException:
        exit_code = 1
        traceback.print_exc()
        raise
    finally:
        if ARGS.headless:
            # Replicator camera annotators can remain in STOPPING after the
            # artifacts have been written. Match Scene 1's proven shutdown.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(exit_code)
        else:
            SIMULATION_APP.close(wait_for_replicator=False)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
