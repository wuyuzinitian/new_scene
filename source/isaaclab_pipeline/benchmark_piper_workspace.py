"""Offline layout sweep using recorded grasps and continuous analytic lift IK."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from isaaclab_pipeline.curobo_planner import Ur10CuroboPlanner, continuous_analytic_route
from isaaclab_pipeline.geometry import suction_tcp_orientations
from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch
from isaaclab_pipeline.piper_asset import PIPER_HOME_JOINTS, PIPER_TABLETOP_MOUNT_HEIGHT_M
from isaaclab_pipeline.scene2_conveyor import (
    SCENE2_ROBOT_BASE_W,
    SCENE2_ROBOT_ROTATION_W,
    SCENE2_RGBD_CAMERA_W,
    scene2_static_cuboids_robot,
)


def recorded_position_world(cycle, position_b):
    camera = json.loads((cycle / "camera_to_robot.json").read_text())
    quaternion = np.asarray(camera["quaternion_xyzw"])
    expected = np.asarray([2**-0.5, -2**-0.5, 0., 0.])
    if abs(float(np.dot(quaternion, expected))) < 1.0 - 1e-6:
        raise ValueError("Workspace sweep requires the fixed overhead camera and +90 degree base yaw")
    return SCENE2_RGBD_CAMERA_W + SCENE2_ROBOT_ROTATION_W @ (
        np.asarray(position_b) - camera["translation_m"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--failed-cycle", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mount-heights", type=float, nargs="+", default=[0.60, 0.65, 0.70])
    parser.add_argument("--base-x", type=float, nargs="+", default=[-0.23, -0.18, -0.13])
    parser.add_argument("--base-y", type=float, nargs="+", default=[-0.45, -0.40, -0.35, -0.30])
    args = parser.parse_args()
    groups = {}
    for run in args.run:
        for filename in sorted(run.glob("cycle_*/selected_suction.json")):
            data = json.loads(filename.read_text())
            if not data.get("actual_sim_target"):
                continue
            candidate = data["candidate"]
            key = f"{run.name}:{data['actual_sim_target']}"
            groups.setdefault(key, []).append((
                recorded_position_world(filename.parent, candidate["contact_m"]),
                np.asarray(candidate["normal"]),
                np.asarray(candidate["orientations_wxyz"]),
            ))
            attempts = json.loads((filename.parent / "planning_attempts.json").read_text())
            rows = np.load(filename.parent / "suction_predictions_robot.npz")["predictions"]
            ids = {int(item["candidate"]) for item in attempts
                   if "candidate" in item and item.get("target") == data["target"]}
            for index in sorted(ids, key=lambda index: -rows[index, 0])[:5]:
                row = rows[index]
                groups[key].append((
                    recorded_position_world(filename.parent, row[1:4] / 1000),
                    row[4:7], suction_tcp_orientations(row[4:7]),
                ))
    for cycle in args.failed_cycle:
        audit = json.loads((cycle / "scene2_parcel_state_audit.json").read_text())
        live = [item["name"] for item in audit["states"] if item["state"] != "released_by_robot"]
        world_path = cycle / "planner_world.json"
        mapping = json.loads(world_path.read_text())["collision_names"] if world_path.exists() else {}
        actual_by_name = {value: name for name, value in mapping.items()}
        attempts = json.loads((cycle / "planning_attempts.json").read_text())
        ids = {}
        for item in attempts:
            if "candidate" not in item:
                continue
            actual = actual_by_name.get(item.get("target"))
            if actual is None and len(live) == 1:
                actual = live[0]
            if actual in live:
                ids[int(item["candidate"])] = actual
        if not ids:
            raise ValueError(f"No recorded candidate-to-parcel mapping for {cycle}")
        rows = np.load(cycle / "suction_predictions_robot.npz")["predictions"]
        for index, actual in ids.items():
            row = rows[index]
            key = f"{cycle.parent.name}/{cycle.name}:{actual}"
            groups.setdefault(key, []).append((
                recorded_position_world(cycle, row[1:4] / 1000), row[4:7],
                suction_tcp_orientations(row[4:7]),
            ))

    planner = Ur10CuroboPlanner(warmup=False)
    mount_boxes = [box for box in scene2_static_cuboids_robot() if box["name"].startswith("robot_platform")]
    results = []
    for height in args.mount_heights:
        for x in args.base_x:
            for y in args.base_y:
                height_offset = PIPER_TABLETOP_MOUNT_HEIGHT_M - height
                trial_boxes = deepcopy(mount_boxes)
                for box in trial_boxes:
                    if box["name"] == "robot_platform_pedestal":
                        box["center"][0] += SCENE2_ROBOT_BASE_W[1] - y
                        box["center"][2] = (height - 0.04) * 0.5 + height_offset
                        box["dimensions"][2] = height - 0.04
                planner.update_world(trial_boxes)
                margins = {}
                for key, candidates in groups.items():
                    for position, normal, quaternions in candidates:
                        normal = normal / np.linalg.norm(normal)
                        if normal[2] < 0.85:
                            continue
                        position_b = SCENE2_ROBOT_ROTATION_W.T @ (position - [x, y, 0.])
                        position_b[2] += height_offset
                        # Include a 5 mm margin above the 100 mm vertical lift.
                        height_along_normal = 0.105 / normal[2]
                        points = position_b + np.linspace(0.002, height_along_normal, 47)[:, None] * normal
                        for quaternion in quaternions:
                            branches = inverse_suction_batch(points, np.tile(quaternion, (len(points), 1)), PIPER_HOME_JOINTS)
                            if any(len(item) == 0 for item in branches):
                                continue
                            for seed in branches[0]:
                                route = continuous_analytic_route(branches[1:], seed, planner.joint_names, planner.joint_limits)
                                if route is None or not all(planner.check_states(planner.joint_names, route)):
                                    continue
                                limits = np.asarray([planner.joint_limits[name] for name in planner.joint_names])
                                margins[key] = float(np.min(np.minimum(route - limits[:, 0], limits[:, 1] - route)))
                                break
                            if key in margins:
                                break
                        if key in margins:
                            break
                result = {"base_xy_w_m": [x, y], "mount_height_m": height,
                          "feasible_groups": len(margins), "group_count": len(groups),
                          "failed_groups": sorted(set(groups) - margins.keys()),
                          "minimum_joint_margin_rad": min(margins.values(), default=0.0)}
                results.append(result)
                print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"scope": "analytic_line_self_collision_and_mount_only", "results": results}, indent=2))


if __name__ == "__main__":
    main()
