#!/usr/bin/env python3
"""Compare numerical and closed-form UR10 IK on a recorded Scene 2 target."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from isaaclab_pipeline.curobo_planner import Ur10CuroboPlanner


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle-dir", type=Path, required=True)
    parser.add_argument("--numeric-repetitions", type=int, default=10)
    parser.add_argument("--analytic-repetitions", type=int, default=50)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def measured(call, repetitions):
    values = []
    result = None
    for _ in range(repetitions):
        started = time.perf_counter()
        result = call()
        values.append(time.perf_counter() - started)
    return values, result


def main():
    args = parse_args()
    cycle_dir = args.cycle_dir.resolve()
    selected = json.loads(
        (cycle_dir / "selected_suction.json").read_text(encoding="utf-8")
    )["candidate"]
    transit = np.load(cycle_dir / "trajectory_00_next_candidate_planning_transit.npz")
    joint_names = [str(value) for value in transit["joint_names"]]
    joint_positions = np.asarray(transit["positions"][-1], dtype=np.float64)
    normal = np.asarray(selected["normal"], dtype=np.float64)
    pregrasp = np.asarray(selected["pregrasp_m"], dtype=np.float64)
    contact = np.asarray(selected["contact_m"], dtype=np.float64) + normal * 0.002
    quaternions = np.asarray(selected["orientations_wxyz"], dtype=np.float64)
    tangent_a = np.cross(normal, [0.0, 0.0, 1.0])
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(normal, tangent_a)
    offsets = (
        np.zeros(3),
        tangent_a * 0.004,
        -tangent_a * 0.004,
        tangent_b * 0.004,
        -tangent_b * 0.004,
    )
    pregrasp_poses = []
    contact_poses = []
    pose_quaternions = []
    for offset in offsets:
        for quaternion in quaternions:
            pregrasp_poses.append(pregrasp + offset)
            contact_poses.append(contact + offset)
            pose_quaternions.append(quaternion)

    planner = Ur10CuroboPlanner(warmup=True)
    numeric_call = lambda: planner.batch_continuous_goal_pairs(
        joint_names,
        joint_positions,
        pregrasp_poses,
        pose_quaternions,
        contact_poses,
        pose_quaternions,
    )
    analytic_call = lambda: planner.analytic_batch_continuous_goal_pairs(
        joint_names,
        joint_positions,
        pregrasp_poses,
        pose_quaternions,
        contact_poses,
        pose_quaternions,
        fallback_to_numerical=False,
    )
    numeric_call()
    analytic_call()
    numeric_times, numeric_records = measured(
        numeric_call, args.numeric_repetitions
    )
    analytic_times, analytic_records = measured(
        analytic_call, args.analytic_repetitions
    )
    numeric_mean = float(np.mean(numeric_times))
    analytic_mean = float(np.mean(analytic_times))
    result = {
        "cycle_dir": str(cycle_dir),
        "pose_count": len(pose_quaternions),
        "includes_curobo_endpoint_collision_check": True,
        "numeric_seconds": summarize(numeric_times),
        "analytic_seconds": summarize(analytic_times),
        "mean_speedup": numeric_mean / analytic_mean,
        "mean_reduction_seconds": numeric_mean - analytic_mean,
        "mean_reduction_percent": (1.0 - analytic_mean / numeric_mean) * 100.0,
        "numeric_feasible": sum(item["success"] for item in numeric_records),
        "analytic_feasible": sum(item["success"] for item in analytic_records),
        "analytic_numeric_fallbacks": sum(
            item.get("numeric_fallback", False) for item in analytic_records
        ),
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
