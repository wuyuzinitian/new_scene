"""Validate motion continuity artifacts from an IsaacLab depalletizing run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TRACE_SAMPLE_PERIOD_S = 0.02
MAX_STAGE_DURATION_S = {
    "contact": 2.0,
    "lift": 2.5,
    "release_lower": 2.75,
}
MAX_STAGE_WALL_DURATION_S = {
    "contact": 1.7,
    # The runtime profile deliberately reserves 1.8 s for a loaded lift.
    # Leave enough wall-clock margin for a rendered 50 Hz Physics step.
    "lift": 3.2,
    "release_lower": 2.75,
    "release_retreat": 1.8,
}
MAX_POST_LIFT_PLANNER_WAIT_S = 1.5
MAX_SUCTION_PLANNER_WAIT_S = 8.0
MAX_POST_RELEASE_PLANNING_PAUSE_S = 0.4
MIN_PLAYBACK_RATE = 0.70
MAX_PLAYBACK_RATE = 1.15
SPEED_LIMIT_NUMERICAL_TOLERANCE_M_S = 0.02
STAGE_ALIASES = {
    "contact": (
        "contact",
        "approach_contact",
        "contact_planned",
        "contact_rgbd_merged",
        "contact_refine_planned",
    ),
    "lift": ("lift", "lift_planned", "lift_dls_fallback"),
    "perception_transit": (
        "perception_transit",
        "suction_planning_transit",
        "next_candidate_planning_transit",
    ),
}
MONITORED_MOTION_STAGES = (
    "pregrasp",
    "contact",
    "lift",
    "transport_raise",
    "predrop",
    "release_lower",
    "release_retreat",
    "perception_transit",
)
MAX_TCP_SPEED_M_S = {
    "pregrasp": 1.00,
    "contact": 0.35,
    "lift": 0.65,
    "transport_raise": 0.60,
    "predrop": 1.00,
    "release_lower": 0.60,
    "release_retreat": 1.00,
    "perception_transit": 1.00,
}
MAX_PATH_EFFICIENCY = {"transport_raise": 3.0, "predrop": 7.0}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def longest_true_run(values):
    longest = 0
    current = 0
    for value in values:
        current = current + 1 if bool(value) else 0
        longest = max(longest, current)
    return longest


def longest_static_duration(static_steps, sample_durations):
    longest = 0.0
    current = 0.0
    for is_static, duration in zip(static_steps, sample_durations):
        current = current + float(duration) if bool(is_static) else 0.0
        longest = max(longest, current)
    return longest


def _contiguous_stage_runs(stages, stage):
    indices = np.flatnonzero(np.isin(stages, STAGE_ALIASES.get(stage, (stage,))))
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def _stage_run_metrics(
    stage,
    selected,
    selected_times,
    selected_simulation_times,
    selected_tcp_velocities=None,
):
    if len(selected) < 2:
        return {"stage": stage, "samples": len(selected), "passed": False}
    steps = np.linalg.norm(np.diff(selected, axis=0), axis=1)
    wall_sample_durations = np.maximum(np.diff(selected_times), 1e-6)
    sample_durations = np.maximum(np.diff(selected_simulation_times), 1e-6)
    position_delta_speeds = steps / sample_durations
    if selected_tcp_velocities is not None:
        selected_tcp_velocities = np.asarray(
            selected_tcp_velocities, dtype=np.float64
        )
        speeds = np.linalg.norm(selected_tcp_velocities[1:], axis=1)
        speed_source = "physx_tcp_rigid_body_velocity"
    else:
        speeds = position_delta_speeds
        speed_source = "tcp_position_delta"
    chord = float(np.linalg.norm(selected[-1] - selected[0]))
    path_length = float(np.sum(steps))
    efficiency = path_length / chord if chord > 1e-9 else float("inf")
    speed_limit = MAX_TCP_SPEED_M_S.get(stage)
    metrics = {
        "stage": stage,
        "samples": len(selected),
        "wall_duration_s": float(selected_times[-1] - selected_times[0]),
        "simulation_duration_s": float(
            selected_simulation_times[-1] - selected_simulation_times[0]
        ),
        "path_length_m": path_length,
        "chord_length_m": chord,
        "path_efficiency": efficiency,
        "maximum_step_m": float(np.max(steps)),
        "mean_tcp_speed_m_s": float(path_length / np.sum(sample_durations)),
        "p95_tcp_speed_m_s": float(np.percentile(speeds, 95)),
        "maximum_tcp_speed_m_s": float(np.max(speeds)),
        "maximum_position_delta_speed_m_s": float(
            np.max(position_delta_speeds)
        ),
        "speed_source": speed_source,
        "tcp_speed_limit_m_s": speed_limit,
        "maximum_sample_interval_s": float(np.max(sample_durations)),
        "maximum_wall_sample_interval_s": float(np.max(wall_sample_durations)),
        "longest_static_sample_run": longest_true_run(steps < 1e-5),
        "longest_static_duration_s": longest_static_duration(
            steps < 1e-5, sample_durations
        ),
    }
    stationary_noop = bool(stage == "transport_raise" and path_length < 0.005)
    metrics["stationary_noop"] = stationary_noop
    metrics["passed"] = bool(
        metrics["samples"] >= 10
        and metrics["maximum_step_m"] <= 0.045
        and metrics["maximum_sample_interval_s"] <= 0.20
        and (
            stationary_noop
            or (
                metrics["longest_static_duration_s"] <= 0.20
                and metrics["path_efficiency"]
                <= MAX_PATH_EFFICIENCY.get(stage, 1.5)
            )
        )
        and (
            speed_limit is None
            or (
                metrics["maximum_tcp_speed_m_s"]
                <= speed_limit + SPEED_LIMIT_NUMERICAL_TOLERANCE_M_S
                and metrics["maximum_position_delta_speed_m_s"]
                <= speed_limit + SPEED_LIMIT_NUMERICAL_TOLERANCE_M_S
            )
        )
    )
    return metrics


def trace_stage_metrics(path, stage="release_lower"):
    with np.load(path, allow_pickle=False) as archive:
        stages = archive["stages"].astype(str)
        positions = np.asarray(archive["tcp_positions_m"], dtype=np.float64)
        has_wall_times = "wall_times_s" in archive.files
        wall_times = (
            np.asarray(archive["wall_times_s"], dtype=np.float64)
            if has_wall_times
            else np.arange(len(stages), dtype=np.float64) * TRACE_SAMPLE_PERIOD_S
        )
        if "simulation_times_s" in archive.files:
            simulation_times = np.asarray(
                archive["simulation_times_s"], dtype=np.float64
            )
        elif "frames" in archive.files:
            frames = np.asarray(archive["frames"], dtype=np.float64)
            simulation_times = (frames - frames[0]) * 0.01
        else:
            simulation_times = (
                np.arange(len(stages), dtype=np.float64) * TRACE_SAMPLE_PERIOD_S
            )
        tcp_velocities = (
            np.asarray(archive["tcp_velocities_m_s"], dtype=np.float64)
            if "tcp_velocities_m_s" in archive.files
            else None
        )
    runs = _contiguous_stage_runs(stages, stage)
    if not runs:
        return {"stage": stage, "samples": 0, "segment_count": 0, "passed": False}
    segments = [
        _stage_run_metrics(
            stage,
            positions[run],
            wall_times[run],
            simulation_times[run],
            tcp_velocities[run] if tcp_velocities is not None else None,
        )
        for run in runs
    ]
    valid = [item for item in segments if item["samples"] >= 2]
    if not valid:
        return {
            "stage": stage,
            "samples": sum(item["samples"] for item in segments),
            "segment_count": len(segments),
            "passed": False,
        }
    simulation_duration = sum(item["simulation_duration_s"] for item in valid)
    path_length = sum(item["path_length_m"] for item in valid)
    return {
        "stage": stage,
        "samples": sum(item["samples"] for item in segments),
        "segment_count": len(segments),
        "wall_duration_s": sum(item["wall_duration_s"] for item in valid),
        "simulation_duration_s": simulation_duration,
        "path_length_m": path_length,
        "chord_length_m": sum(item["chord_length_m"] for item in valid),
        "path_efficiency": max(item["path_efficiency"] for item in valid),
        "maximum_step_m": max(item["maximum_step_m"] for item in valid),
        "mean_tcp_speed_m_s": path_length / max(simulation_duration, 1e-9),
        "p95_tcp_speed_m_s": max(item["p95_tcp_speed_m_s"] for item in valid),
        "maximum_tcp_speed_m_s": max(
            item["maximum_tcp_speed_m_s"] for item in valid
        ),
        "maximum_position_delta_speed_m_s": max(
            item["maximum_position_delta_speed_m_s"] for item in valid
        ),
        "speed_source": valid[0]["speed_source"],
        "tcp_speed_limit_m_s": MAX_TCP_SPEED_M_S.get(stage),
        "maximum_sample_interval_s": max(
            item["maximum_sample_interval_s"] for item in valid
        ),
        "maximum_wall_sample_interval_s": max(
            item["maximum_wall_sample_interval_s"] for item in valid
        ),
        "longest_static_sample_run": max(
            item["longest_static_sample_run"] for item in valid
        ),
        "longest_static_duration_s": max(
            item["longest_static_duration_s"] for item in valid
        ),
        "passed": all(item["passed"] for item in segments),
    }


def trace_motion_metrics(path):
    return {
        stage: trace_stage_metrics(path, stage)
        for stage in MONITORED_MOTION_STAGES
    }


def trace_stage_durations(path):
    with np.load(path, allow_pickle=False) as archive:
        stages = archive["stages"].astype(str)
    return {
        stage: max(
            (max(0, len(run) - 1) for run in _contiguous_stage_runs(stages, stage)),
            default=0,
        )
        * TRACE_SAMPLE_PERIOD_S
        for stage in MAX_STAGE_DURATION_S
    }


def stage_wall_durations(timing):
    durations = {stage: [] for stage in MAX_STAGE_WALL_DURATION_S}
    for item in timing.get("stages", []):
        actual_stage = item.get("stage")
        for stage in durations:
            if (
                actual_stage in STAGE_ALIASES.get(stage, (stage,))
                and item.get("ok")
            ):
                durations[stage].append(float(item.get("wall_duration_s", 0.0)))
    return {
        stage: max(values, default=float("inf"))
        for stage, values in durations.items()
    }


def motion_playback_records(run_summary, timing):
    records = []
    for item in run_summary.get("trajectories", []):
        if "playback_rate" in item:
            records.append(
                {
                    "stage": item["stage"],
                    "controller": "joint_trajectory",
                    "command_duration_s": item.get("command_duration_s"),
                    "wall_duration_s": item.get("wall_duration_s"),
                    "playback_rate": item["playback_rate"],
                    "ok": item.get("ok", False),
                }
            )
    for item in run_summary.get("events", []):
        if item.get("controller") != "differential_ik_dls":
            continue
        records.append(
            {
                "stage": item["stage"],
                "controller": item["controller"],
                "command_duration_s": item.get("profile_duration_s"),
                "wall_duration_s": item.get("wall_duration_s"),
                "playback_rate": item.get("playback_rate"),
                "ok": item.get("ok", False),
            }
        )
    return records or timing.get("motion_playback", [])


def post_release_planning_pause(timing):
    retreat = [
        float(item.get("wall_duration_s", 0.0))
        for item in timing.get("stages", [])
        if item.get("stage") == "release_retreat_planning"
    ]
    transit = [
        float(item.get("wall_duration_s", 0.0))
        for item in timing.get("stages", [])
        if item.get("stage") == "perception_transit_preplanning"
    ]
    count = max(len(retreat), len(transit))
    return max(
        (
            (retreat[index] if index < len(retreat) else 0.0)
            + (transit[index] if index < len(transit) else 0.0)
            for index in range(count)
        ),
        default=0.0,
    )


def post_lift_planner_wait(waits, realtime_pacing, lift_duration_s):
    observed = max(
        (float(item.get("post_lift_wait_wall_s", 0.0)) for item in waits),
        default=0.0,
    )
    if realtime_pacing:
        return observed, observed
    projected = max(
        (
            max(
                0.0,
                float(
                    item.get(
                        "request_to_result_wall_s",
                        item.get("wall_duration_s", 0.0),
                    )
                )
                - float(lift_duration_s),
            )
            for item in waits
        ),
        default=0.0,
    )
    return observed, projected


def analyze_run(run_dir):
    run_dir = Path(run_dir).expanduser().resolve()
    timing = _read(run_dir / "timing_summary.json")
    run_summary = _read(run_dir / "run_summary.json")
    run_config_path = run_dir / "run_config.json"
    run_config = _read(run_config_path) if run_config_path.is_file() else {}
    wall_durations = stage_wall_durations(timing)
    cycles = []
    for cycle_dir in sorted(run_dir.glob("cycle_*")):
        result_path = cycle_dir / "cycle_result.json"
        if not result_path.is_file():
            continue
        result = _read(result_path)
        if not result.get("ok"):
            continue
        trace_path = cycle_dir / "tcp_trace.npz"
        trace = trace_stage_metrics(trace_path)
        motion = trace_motion_metrics(trace_path)
        stage_durations = trace_stage_durations(cycle_dir / "tcp_trace.npz")
        physical = _read(cycle_dir / "physical_validation.json")
        drop = _read(cycle_dir / "drop_target.json")
        segment = drop.get("release_segment_validation") or {}
        cycle = {
            "cycle": cycle_dir.name,
            "result": result.get("result"),
            "trace": trace,
            "motion": motion,
            "stage_durations_s": stage_durations,
            "release_settle_mode": physical.get("release_settle_mode"),
            "remaining_settle_steps": physical.get("remaining_settle_steps"),
            "release_segment_acceptable": segment.get("acceptable"),
        }
        cycle["passed"] = bool(
            result.get("result") == "success"
            and trace["passed"]
            and all(
                item["passed"]
                for stage, item in motion.items()
                if stage in MAX_TCP_SPEED_M_S and item["samples"] >= 2
            )
            and all(
                stage_durations[stage] <= limit
                for stage, limit in MAX_STAGE_DURATION_S.items()
            )
            and cycle["release_settle_mode"] == "overlapped_with_retreat"
            and (
                cycle["remaining_settle_steps"] == 0
                or bool((physical.get("conveyor_advance") or {}).get("enabled"))
            )
            and cycle["release_segment_acceptable"] is True
        )
        cycles.append(cycle)
    waits = list(timing.get("drop_planning_runs", []))
    realtime_pacing = bool(timing.get("realtime_pacing", {}).get("enabled", False))
    observed_planner_wait, maximum_planner_wait = post_lift_planner_wait(
        waits,
        realtime_pacing,
        float(run_config.get("lift_min_duration_s", 1.5)),
    )
    maximum_suction_planner_wait = max(
        (
            float(item.get("wall_duration_s", 0.0))
            for item in timing.get("stages", [])
            if item.get("stage") == "suction_planner_wait" and item.get("ok")
        ),
        default=0.0,
    )
    motion_playback = motion_playback_records(run_summary, timing)
    playback_rates_valid = bool(motion_playback) and (
        not realtime_pacing
        or all(
            MIN_PLAYBACK_RATE <= float(item["playback_rate"]) <= MAX_PLAYBACK_RATE
            for item in motion_playback
            if item.get("ok")
            and item.get("playback_rate") is not None
            and float(item.get("command_duration_s") or 0.0) >= 0.25
        )
    )
    release_planning_pause = post_release_planning_pause(timing)
    video_stats_path = run_dir / "video_writer.json"
    video_stats = _read(video_stats_path) if video_stats_path.is_file() else None
    video_rendering_valid = bool(
        video_stats is None
        or (
            video_stats.get("error") is None
            and int(video_stats.get("submitted_frames", 0)) > 0
            and video_stats.get("submitted_frames") == video_stats.get("written_frames")
            and int(video_stats.get("dropped_frames", 0)) == 0
        )
    )
    report = {
        "run_dir": str(run_dir),
        "successful_cycles": len(cycles),
        "cycles": cycles,
        "stage_duration_limits_s": MAX_STAGE_DURATION_S,
        "maximum_stage_wall_durations_s": wall_durations,
        "stage_wall_duration_limits_s": MAX_STAGE_WALL_DURATION_S,
        "maximum_post_lift_planner_wait_s": maximum_planner_wait,
        "maximum_observed_headless_post_lift_planner_wait_s": (
            observed_planner_wait if not realtime_pacing else None
        ),
        "post_lift_planner_wait_basis": (
            "observed_realtime"
            if realtime_pacing
            else "projected_realtime_from_planning_wall_minus_lift_profile"
        ),
        "maximum_post_lift_planner_wait_limit_s": MAX_POST_LIFT_PLANNER_WAIT_S,
        "maximum_suction_planner_wait_s": maximum_suction_planner_wait,
        "maximum_suction_planner_wait_limit_s": MAX_SUCTION_PLANNER_WAIT_S,
        "motion_playback": motion_playback,
        "playback_rate_limits": [MIN_PLAYBACK_RATE, MAX_PLAYBACK_RATE],
        "realtime_pacing_enabled": realtime_pacing,
        "playback_rates_valid": playback_rates_valid,
        "maximum_post_release_planning_pause_s": release_planning_pause,
        "maximum_post_release_planning_pause_limit_s": MAX_POST_RELEASE_PLANNING_PAUSE_S,
        "video_rendering": video_stats,
        "video_rendering_valid": video_rendering_valid,
        "passed": bool(cycles)
        and all(item["passed"] for item in cycles)
        and all(
            wall_durations[stage] <= limit
            for stage, limit in MAX_STAGE_WALL_DURATION_S.items()
        )
        and maximum_planner_wait <= MAX_POST_LIFT_PLANNER_WAIT_S
        and maximum_suction_planner_wait <= MAX_SUCTION_PLANNER_WAIT_S
        and release_planning_pause <= MAX_POST_RELEASE_PLANNING_PAUSE_S
        and playback_rates_valid
        and video_rendering_valid,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = analyze_run(args.run_dir)
    output = args.output or args.run_dir / "smoothness_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
