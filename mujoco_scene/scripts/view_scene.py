#!/usr/bin/env python3
"""Open the P1 ER7 scene in the MuJoCo interactive viewer.

The arm holds the ``ready`` keyframe with its position actuators, all eight feed
parcels are free rigid bodies, and gravity is on.  Drag with Ctrl+left mouse to
perturb bodies; the arm and gripper are driven by the keyframe ctrl values.

Example:
    ~/mujoco_env/bin/python scripts/view_scene.py
    ~/mujoco_env/bin/python scripts/view_scene.py --camera feed --freeze
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer

PKG = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=PKG / "scene.xml")
    parser.add_argument("--keyframe", default="ready")
    parser.add_argument("--camera", default="overview")
    parser.add_argument("--freeze", action="store_true",
                        help="Do not advance physics (visual inspection only)")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
    if key_id < 0:
        raise SystemExit(f"Unknown keyframe {args.keyframe!r}")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, args.camera)
    if camera_id < 0:
        raise SystemExit(f"Unknown camera {args.camera!r}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = camera_id
        next_time = time.perf_counter()
        while viewer.is_running():
            if not args.freeze:
                mujoco.mj_step(model, data)
                next_time += model.opt.timestep
            else:
                next_time += 1.0 / 60.0
            viewer.sync()
            delay = next_time - time.perf_counter()
            if delay > 0.0:
                time.sleep(min(delay, 0.01))
            else:
                next_time = time.perf_counter()


if __name__ == "__main__":
    main()
