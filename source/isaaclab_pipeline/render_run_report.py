#!/usr/bin/env python3
"""Regenerate execution overlays and run summaries from saved artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from isaaclab_pipeline.geometry import filter_suction_candidates
from isaaclab_pipeline.scene import PICKUP_MAX_B, PICKUP_MIN_B
from isaaclab_pipeline.visualization import (
    write_execution_3d,
    write_execution_overlay,
    write_run_overview,
)


def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def render_cycle(cycle_dir):
    camera_path = cycle_dir / "suction_predictions_camera.npz"
    robot_path = cycle_dir / "suction_predictions_robot.npz"
    if not camera_path.is_file() or not robot_path.is_file():
        return
    with np.load(camera_path, allow_pickle=False) as data:
        camera_predictions = data["predictions"]
    with np.load(robot_path, allow_pickle=False) as data:
        robot_predictions = data["predictions"]
    extrinsic = read_json(cycle_dir / "camera_to_robot.json")
    candidates = filter_suction_candidates(
        robot_predictions,
        extrinsic["translation_m"],
        PICKUP_MIN_B,
        PICKUP_MAX_B,
    )
    selection_path = cycle_dir / "selected_suction.json"
    selection = read_json(selection_path) if selection_path.is_file() else {}
    selected = selection.get("candidate", {}).get("source_index")
    result_path = cycle_dir / "cycle_result.json"
    result = read_json(result_path).get("result") if result_path.is_file() else None
    params = read_json(cycle_dir / "camera_params.json")
    write_execution_overlay(
        cycle_dir / "suction_execution_overlay.png",
        cycle_dir / "rgb.png",
        camera_predictions,
        params,
        [candidate.source_index for candidate in candidates],
        selected_index=selected,
        target=selection.get("target"),
        result=result,
    )
    if selection and (cycle_dir / "scene_points.ply").is_file():
        drop_path = cycle_dir / "drop_target.json"
        drop_target = read_json(drop_path) if drop_path.is_file() else None
        write_execution_3d(
            cycle_dir / "suction_execution_3d.png",
            cycle_dir / "scene_points.ply",
            extrinsic,
            selection,
            drop_target=drop_target,
            tcp_trace_path=cycle_dir / "tcp_trace.npz",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    for cycle_dir in sorted(path for path in run_dir.glob("cycle_*") if path.is_dir()):
        render_cycle(cycle_dir)
    overview = write_run_overview(run_dir)
    print(f"run_overview={overview}")


if __name__ == "__main__":
    main()
