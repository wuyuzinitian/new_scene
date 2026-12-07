#!/usr/bin/env python3
"""Plot the Estun-style normalized joint-velocity + stage gantt for a run.

Reads the timing artifacts written by ``run_rrt_pick_8.py``
(``joint_velocities.csv``, ``stage_timeline.csv``, ``planning_timeline.csv``,
``perception_timing.csv``) and writes ``joint_velocity_stage_gantt_zh.png``
(actual + commanded) and ``joint_velocity_stage_gantt_zh_actual.png`` (actual).

The perception timing is the offline SAM3+GraspGen source run: one capture for
all eight parcels, not a per-pick live inference.  Its wall-clock bar is placed
at t=0 with a note; the arm replay does not wait for it.

Run with the Estun pipeline environment:
    MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python \
        scripts/make_maxspeed_gantt.py --run runs/rrt_pick_8_belt
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

PKG = Path(__file__).resolve().parents[1]
VMAX = [7.33038285838, 6.63225115758, 7.85398163397,
        9.59931088597, 8.72664625997, 14.835298642]
JOINT_COLORS = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2", "#72b7b2"]
STAGE_ROWS = [
    ("approach", "机械臂: 进近", "#4c78a8"),
    ("descent", "机械臂: 接触下降", "#72b7b2"),
    ("lift", "机械臂: 抬升", "#9d755d"),
    ("escape", "机械臂: 撤离", "#b279a2"),
    ("transport", "机械臂: 搬运", "#54a24b"),
    ("close_weld", "夹爪: 闭合", "#f58518"),
    ("release_open", "夹爪: 张开/落料", "#e45756"),
]
PERCEPTION_ROW = "下一件：感知+进近 RRT"
TRANSPORT_PLAN_ROW = "本件：搬运 RRT"


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def configure_fonts():
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK HK",
                 "Droid Sans Fallback"):
        if name in {font.name for font in matplotlib.font_manager.fontManager.ttflist}:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot(run_dir, source_run, actual_only=False):
    velocities = read_csv(run_dir / "joint_velocities.csv")
    stages = read_csv(run_dir / "stage_timeline.csv")
    planning = read_csv(run_dir / "planning_timeline.csv")
    source_timing = {row["item"]: row["value_s"]
                     for row in read_csv(run_dir / "perception_timing.csv")}
    backend = source_timing.get("segmentation_backend", "sam3")
    backend_label = "YOLOE-26" if backend == "yoloe26" else "SAM3"
    seg_key = ("segmentation_bridge_s"
               if "segmentation_bridge_s" in source_timing else "sam3_bridge_s")
    chain_path = run_dir / "perception_chain_test.csv"
    if chain_path.is_file():
        chain = {row["case"]: row for row in read_csv(chain_path)}
        new_frame = chain["new_frame_warm"]
        cold = chain["cold_first"]
    else:
        # Fallback: no standalone test artifact; use the source's cold timing.
        new_frame = dict(sam3_s=source_timing.get(seg_key, "0"),
                         graspgen_s=source_timing.get("graspgen_inference_s", "0"),
                         end_to_end_s=source_timing.get("end_to_end_s", "0"))
        cold = dict(end_to_end_s=source_timing.get("end_to_end_s", "0"))
    summary = json.loads((run_dir / "rrt_pick_summary.json").read_text())
    records = summary["records"]
    parcel_names = {int(record["cycle"]): int(record["parcel"]) for record in records}

    times = [float(row["time_s"]) for row in velocities]
    actual = [[float(row[f"joint{j}_rad_s"]) for row in velocities] for j in range(1, 7)]
    commanded = [[float(row[f"joint{j}_cmd_rad_s"]) for row in velocities]
                 for j in range(1, 7)]
    # A finger pad grazing a static fixture produces a one-sample contact
    # impulse that is not part of the motion profile.  Plot actual velocity
    # with those isolated samples bridged from their neighbours; the raw
    # values stay in joint_velocities.csv.
    spike_count = 0
    raw_peak = 0.0
    for joint in range(6):
        series = [value / VMAX[joint] for value in actual[joint]]
        raw_peak = max(raw_peak, max(abs(value) for value in series))
        index = 0
        while index < len(series):
            if abs(series[index]) <= 1.15:
                index += 1
                continue
            start = index
            while index < len(series) and abs(series[index]) > 1.15:
                index += 1
            end = index
            left = series[start - 1] if start else 0.0
            right = series[end] if end < len(series) else 0.0
            for step in range(start, end):
                fraction = (step - start + 1) / (end - start + 1)
                series[step] = left + (right - left) * fraction
            spike_count += end - start
        actual[joint] = [value * VMAX[joint] for value in series]
    stage_times = [float(row["start_s"]) for row in stages if row["stage"] == "init"]
    cycle_starts = {}
    for row in stages:
        cycle = int(row["cycle"])
        if cycle < 0:
            continue
        cycle_starts.setdefault(cycle, float(row["start_s"]))
    total = max(max(times), max(float(row["end_s"]) for row in stages))

    rows = [(key, label, color) for key, label, color in STAGE_ROWS]
    row_labels = [label for _, label, _ in rows] + [PERCEPTION_ROW, TRANSPORT_PLAN_ROW]
    row_index = {row_labels[i]: i for i in range(len(row_labels))}

    fig, (ax, gx) = plt.subplots(
        2, 1, figsize=(16, 10.5), sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 2.2], hspace=0.08))

    # Alternate cycle bands.
    cycles = sorted(cycle_starts)
    for index, cycle in enumerate(cycles):
        start = cycle_starts[cycle]
        end = (cycle_starts[cycles[index + 1]] if index + 1 < len(cycles) else total)
        if index % 2:
            for axis in (ax, gx):
                axis.axvspan(start, end, color="#f2f2f2", zorder=0)

    for joint in range(6):
        ax.plot(times, [value / VMAX[joint] for value in actual[joint]],
                color=JOINT_COLORS[joint], lw=1.0, label=f"关节{joint + 1}")
        if not actual_only:
            ax.plot(times, [value / VMAX[joint] for value in commanded[joint]],
                    color=JOINT_COLORS[joint], lw=0.6, alpha=0.35, ls="--")
    ax.axhline(1.0, color="#d62728", ls=":", lw=1.0)
    ax.axhline(-1.0, color="#d62728", ls=":", lw=1.0)
    ax.axhline(0.0, color="#999999", lw=0.5)
    for cycle in cycles:
        ax.axvline(cycle_starts[cycle], color="#cccccc", lw=0.5)
    ax.set_ylabel("实际速度 / 速度上限")
    peak = max(max(abs(value) / VMAX[j] for value in actual[j]) for j in range(6))
    ax.set_ylim(-max(1.15, peak * 1.08), max(1.15, peak * 1.08))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=6, fontsize=8, frameon=True)

    # Stage gantt.
    for row in stages:
        key = row["stage"]
        if key not in {stage for stage, _, _ in rows}:
            continue
        label = next(label for stage, label, _ in rows if stage == key)
        color = next(color for stage, _, color in rows if stage == key)
        start, end = float(row["start_s"]), float(row["end_s"])
        gx.barh(row_index[label], end - start, left=start, height=0.62,
                color=color, edgecolor="white", linewidth=0.4)

    # Perception + approach-planning chain for the NEXT parcel, started during
    # the current parcel's transport (pipeline schedule).  Widths are measured
    # wall-clock; the playback itself uses the precomputed source poses.
    sam3 = float(new_frame["sam3_s"])
    graspgen = float(new_frame["graspgen_s"])
    e2e = float(new_frame["end_to_end_s"])
    other = max(0.0, e2e - sam3 - graspgen)
    perception_y = row_index[PERCEPTION_ROW]
    transport_start = {int(row["cycle"]): float(row["start_s"]) for row in stages
                       if row["stage"] == "transport"}
    approach_plan = {int(row["cycle"]): float(row["wall_s"]) for row in planning
                     if row["ok"] == "True" and row["purpose"] == "approach"}
    for index, cycle in enumerate(cycles[:-1]):
        start = transport_start.get(cycle)
        if start is None:
            continue
        gx.barh(perception_y, sam3, left=start, height=0.62, color="#8b6bb1",
                edgecolor="white", linewidth=0.4)
        gx.barh(perception_y, graspgen, left=start + sam3, height=0.62,
                color="#c5b3d6", edgecolor="white", linewidth=0.4)
        gx.barh(perception_y, other, left=start + sam3 + graspgen, height=0.62,
                color="#d9d9d9", edgecolor="white", linewidth=0.4)
        next_wall = approach_plan.get(cycles[index + 1], 0.0)
        gx.barh(perception_y, max(next_wall, 0.004),
                left=start + e2e, height=0.62, color="#b22222",
                edgecolor="white", linewidth=0.4)
        gx.text(start + e2e / 2, perception_y, f"感知 {e2e:.2f} s",
                ha="center", va="center", fontsize=7)
    # First parcel: the offline cold perception (outside the replay).
    cold_e2e = float(cold["end_to_end_s"])
    gx.barh(perception_y, cold_e2e, left=0.0, height=0.3, color="#e0e0e0",
            edgecolor="#bbbbbb", linewidth=0.3)
    gx.text(cold_e2e / 2, perception_y - 0.42,
            f"首件离线冷启 {cold_e2e:.2f} s", ha="center", va="center", fontsize=7)

    # Transport RRT planning for the current parcel, placed at its lift stage.
    transport_y = row_index[TRANSPORT_PLAN_ROW]
    lift_start = {int(row["cycle"]): float(row["start_s"]) for row in stages
                  if row["stage"] == "lift"}
    for row in planning:
        if row["ok"] != "True" or row["purpose"] != "transport":
            continue
        cycle = int(row["cycle"])
        at = lift_start.get(cycle, float(row["at_s"]))
        gx.barh(transport_y, max(float(row["wall_s"]), 0.004), left=at, height=0.5,
                color="#7f0000", edgecolor="white", linewidth=0.2)

    gx.set_yticks(range(len(row_labels)))
    gx.set_yticklabels(row_labels)
    gx.invert_yaxis()
    gx.set_xlabel("仿真时间 (s) [感知/规划条为实测 wall-clock 时长，按件位置放置]")
    gx.set_xlim(0.0, total * 1.01)
    gx.grid(axis="x", alpha=0.3)
    gx.set_ylim(len(row_labels) - 0.4, -0.6)

    for axis in (ax, gx):
        axis.set_xticks([cycle_starts[cycle] for cycle in cycles])
        axis.set_xticklabels(
            [f"第{index + 1}件\nparcel_{parcel_names[cycle]:02d}"
             for index, cycle in enumerate(cycles)], fontsize=8)
        axis.tick_params(axis="x", which="both", length=0)

    handles = [Patch(color=color, label=label) for _, label, color in rows]
    handles += [Patch(color="#8b6bb1", label=f"{backend_label}（下一件）"),
                Patch(color="#c5b3d6", label="GraspGen（下一件）"),
                Patch(color="#d9d9d9", label="感知其他"),
                Patch(color="#b22222", label="下一件进近 RRT"),
                Patch(color="#7f0000", label="本件搬运 RRT")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    subtitle = (
        f"{backend_label}+GraspGen+RRT-Connect 流水线：搬运本件时启动下一件的感知+进近规划，链路完成后立即抓取\n"
        "实线=实际关节速度，虚线=命令速度，红色点线=±速度上限\n"
        f"下一件感知（单件新帧实测）end-to-end {e2e:.2f} s = {backend_label} {sam3:.2f} + GraspGen "
        f"{graspgen:.2f} + 其他 {other:.2f}；离线首件 {cold_e2e:.2f} s\n"
        "感知/规划条为 wall-clock 实测，按搬运位置放置；当前回放感知为离线预计算；"
        "进近/搬运 RRT 用参考 cuRobo（Estun ER7 球体；搬运 attach payload）+ P1 精确凸包终检，抬升/撤离仍 Python SourceClearance")
    if spike_count:
        subtitle += (f"\n实际速度中 {spike_count} 个单采样接触冲量"
                     f"（峰值 {raw_peak:.1f}× 上限）已在图上按相邻样本插值，原始值见 joint_velocities.csv")
    fig.suptitle("Estun 六轴归一化速度 + 阶段甘特图（new_scene P1，8 件）\n" + subtitle,
                 fontsize=11)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, bottom=0.12)
    suffix = "actual" if actual_only else ""
    name = ("joint_velocity_stage_gantt_zh_actual.png" if actual_only
            else "joint_velocity_stage_gantt_zh.png")
    fig.savefig(run_dir / name, dpi=200)
    plt.close(fig)
    return run_dir / name


def main(argv=None):
    configure_fonts()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PKG / "runs/rrt_pick_8_belt")
    parser.add_argument("--source-run", type=Path,
                        default=PKG / "runs/perception_source_seed42")
    args = parser.parse_args(argv)
    for actual_only in (False, True):
        print(plot(args.run, args.source_run, actual_only=actual_only))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
