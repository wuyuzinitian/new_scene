"""Strictly validate a completed IsaacLab depalletizing run directory."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


REQUIRED_TRACE_STAGES = {
    "pregrasp",
    "contact",
    "gripper_close",
    "lift",
    "transport_raise",
    "predrop",
    "gripper_open",
}
RELEASE_RETREAT_STAGES = {
    "release_retreat",
    "release_fallback_retreat",
    "release_retreat_dls_fallback",
    "release_fallback_retreat_dls_fallback",
}
REQUIRED_CYCLE_FILES = (
    "rgb.png",
    "depth.npy",
    "camera_params.json",
    "camera_to_robot.json",
    "metadata.json",
    "foreground_mask.png",
    "mask_overlay.png",
    "sam_instances.npz",
    "sam_overlay.png",
    "workspace_mask.png",
    "workspace_mask_overlay.png",
    "scene_points.ply",
    "suction_3d_preview.png",
    "suction_cylinders_topk.ply",
    "suction_predictions_camera.npz",
    "suction_predictions_robot.npz",
    "suction_normal_quality.npz",
    "suction_rgb_overlay.png",
    "suction_execution_overlay.png",
    "cycle_summary.png",
    "perceived_obbs.json",
    "support_plane.json",
    "selected_suction.json",
    "surface_gripper_contact.json",
    "physical_validation.json",
    "tcp_trace.npz",
)

REPO_DIR = Path(__file__).resolve().parents[1]
LEAN_OMITTED_FILES = {
    "mask_overlay.png", "sam_instances.npz", "sam_overlay.png",
    "workspace_mask_overlay.png", "scene_points.ply", "suction_3d_preview.png",
    "suction_cylinders_topk.ply", "suction_rgb_overlay.png",
}


def required_cycle_files(metadata):
    omitted = LEAN_OMITTED_FILES if metadata.get("outputs", {}).get("mode") == "lean" else set()
    return tuple(name for name in REQUIRED_CYCLE_FILES if name not in omitted)


def direct_release_endpoint_ok(diagnostics, handoff, target, measured):
    """A checked release endpoint replaces the legacy high-hover endpoint."""
    target = np.asarray(target, dtype=float)
    measured = np.asarray(measured, dtype=float)
    return bool(
        diagnostics.get("accepted") is True
        and diagnostics.get("status") == "INTERPOLATED_COLLISION_FREE"
        and diagnostics.get("endpoint") == "checked_release_pose"
        and handoff.get("ok") is True
        and handoff.get("transport_ends_at_release") is True
        and target.shape == (3,) and measured.shape == (3,)
        and np.all(np.isfinite(target)) and np.all(np.isfinite(measured))
        and np.linalg.norm(measured - target) <= 0.02
    )


def revalidated_loaded_endpoint_ok(report, handoff, positions, measured):
    """Verify the actual full-chain proof, not a failed shortcut's metadata."""
    values = np.asarray(positions, dtype='<f8')
    target = np.asarray(report.get('release_tcp_m', []), dtype=float)
    measured = np.asarray(measured, dtype=float)
    check = report.get('collision_check', {})
    return bool(
        report.get('accepted') is True
        and report.get('execution_geometry') == 'reanchored_complete_loaded_chain'
        and check.get('passed') is True
        and check.get('other_obstacles_and_self_clear') is True
        and check.get('payload_obb', {}).get('passed') is True
        and float(report.get('planned_vertical_lift_m', 0.)) >= .1
        and values.ndim == 2 and len(values) >= 2 and values.shape[1] == 6
        and np.all(np.isfinite(values))
        and report.get('positions_sha256') == hashlib.sha256(values.tobytes()).hexdigest()
        and handoff.get('ok') is True and handoff.get('transport_ends_at_release') is True
        and target.shape == (3,) and measured.shape == (3,)
        and np.all(np.isfinite(target)) and np.all(np.isfinite(measured))
        and np.linalg.norm(measured - target) <= .02
    )


def executed_loaded_endpoint_ok(record, handoff, positions, joint_names, target, measured):
    """Bind a fresh loaded cubic proof to successful execution and release."""
    report = record.get('dynamics_timing_report') or {}
    check = report.get('curve_collision_check') or {}
    values = np.asarray(positions, dtype='<f8')
    target = np.asarray(target, dtype=float)
    measured = np.asarray(measured, dtype=float)
    phases = {phase.get('stage') for phase in record.get('motion_phases', [])}
    return bool(
        record.get('ok') is True and record.get('tracking_abort_reason') is None
        and record.get('stage') == 'lift_transport_continuous'
        and report.get('stage') == record['stage']
        and report.get('execution_geometry') == 'toppra_cubic_spline'
        and report.get('collision_revalidation') == 'sampled_executed_cubic_spline'
        and check.get('passed') is True
        and check.get('other_obstacles_and_self_clear') is True
        and check.get('payload_obb', {}).get('passed') is True
        and {'lift_planned', 'predrop'} <= phases
        and values.ndim == 2 and len(values) >= 2 and values.shape[1] == 6
        and np.all(np.isfinite(values))
        and report.get('source_positions_sha256') == hashlib.sha256(values.tobytes()).hexdigest()
        and report.get('source_joint_names') == list(joint_names)
        and handoff.get('ok') is True and handoff.get('transport_ends_at_release') is True
        and target.shape == (3,) and measured.shape == (3,)
        and np.all(np.isfinite(target)) and np.all(np.isfinite(measured))
        and np.linalg.norm(measured - target) <= .02
    )


def _read(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _prediction_contract(path, expected_frame):
    with np.load(path, allow_pickle=False) as archive:
        predictions = np.asarray(archive["predictions"], dtype=np.float64)
        frame = str(archive["frame"].item())
        unit = str(archive["position_unit"].item())
    return bool(
        predictions.ndim == 2
        and predictions.shape[1] == 7
        and len(predictions) > 0
        and np.all(np.isfinite(predictions))
        and np.any(predictions[:, 0] > 0)
        and frame == expected_frame
        and unit == "mm"
    ), predictions


def _quaternion_xyzw_matrix(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("camera-to-robot quaternion is invalid")
    x, y, z, w = np.asarray([x, y, z, w]) / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _frame_transform_contract(camera_predictions, robot_predictions, transform):
    if camera_predictions.shape != robot_predictions.shape:
        return False, float("inf")
    rotation = _quaternion_xyzw_matrix(transform["quaternion_xyzw"])
    translation_mm = np.asarray(transform["translation_m"], dtype=np.float64) * 1000.0
    expected = camera_predictions.copy()
    expected[:, 1:4] = camera_predictions[:, 1:4] @ rotation.T + translation_mm
    expected[:, 4:7] = camera_predictions[:, 4:7] @ rotation.T
    error = float(np.max(np.abs(expected - robot_predictions)))
    return bool(np.isfinite(error) and error <= 1e-3), error


def _normal_quality_contract(path, expected_count):
    with np.load(path, allow_pickle=False) as archive:
        required = ("quality", "curvature", "residual_mm", "planarity")
        if any(name not in archive.files for name in required):
            return False
        values = {name: np.asarray(archive[name], dtype=np.float64) for name in required}
    return bool(
        all(value.shape == (expected_count,) for value in values.values())
        and all(np.all(np.isfinite(value)) for value in values.values())
        and np.all((values["quality"] >= 0.0) & (values["quality"] <= 1.0))
        and np.all(values["curvature"] >= 0.0)
        and np.all(values["residual_mm"] >= 0.0)
        and np.all((values["planarity"] >= 0.0) & (values["planarity"] <= 1.0))
    )


def _source_manifest_contract(manifest):
    if not isinstance(manifest, dict) or not manifest:
        return False, []
    mismatches = []
    for relative, expected in manifest.items():
        path = REPO_DIR / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != expected:
            mismatches.append(relative)
    return not mismatches, mismatches


def _trajectory_contract(paths):
    stages = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            positions = np.asarray(archive["positions"], dtype=np.float64)
            velocities = np.asarray(archive["velocities"], dtype=np.float64)
            dt = float(archive["interpolation_dt"].item())
        stationary = bool(
            positions.ndim == 2
            and positions.shape == (1, 6)
            and velocities.shape == positions.shape
            and np.all(np.isfinite(positions))
            and np.all(np.isfinite(velocities))
            and np.allclose(velocities, 0.0, atol=1e-9)
            and dt > 0.0
        )
        sampled = bool(
            positions.ndim == 2
            and positions.shape[1] == 6
            and len(positions) >= 2
            and velocities.shape == positions.shape
            and np.all(np.isfinite(positions))
            and np.all(np.isfinite(velocities))
            and abs(dt - 0.02) <= 1e-6
        )
        if not (stationary or sampled):
            return False, stages
        stages.append(path.stem.split("_", 2)[-1])
    return bool(paths), stages


def trace_stage_contract(stages, require_home=True, direct_release_verified=False):
    stages = set(stages)
    if any(stage.startswith("contact") for stage in stages):
        stages.add("contact")
    if any(stage.startswith("lift") for stage in stages):
        stages.add("lift")
    required_motion = REQUIRED_TRACE_STAGES - {"pregrasp"}
    has_pregrasp_transition = bool(
        {"pregrasp", "next_candidate_planning_transit"} & stages
    )
    return (
        required_motion.issubset(stages)
        and has_pregrasp_transition
        and (bool(stages & RELEASE_RETREAT_STAGES) or direct_release_verified)
        and (not require_home or "home" in stages)
    )


def validate_run(run_dir, expected_picks=None, allow_legacy_camera_contract=False):
    run_dir = Path(run_dir).expanduser().resolve()
    summary = _read(run_dir / "run_summary.json")
    config = _read(run_dir / "run_config.json")
    if expected_picks is None:
        expected_picks = int(config["max_picks"])
    expected_picks = int(expected_picks)
    checks = []

    def add(name, passed, details=None):
        checks.append({"name": name, "passed": bool(passed), "details": details or {}})

    add(
        "summary_completion",
        summary.get("successful_picks") == expected_picks
        and summary.get("cycles") == expected_picks
        and summary.get("stop_reason") == "max_picks",
        {
            "successful_picks": summary.get("successful_picks"),
            "expected_picks": expected_picks,
            "cycles": summary.get("cycles"),
            "stop_reason": summary.get("stop_reason"),
        },
    )
    source_ok, source_mismatches = _source_manifest_contract(
        config.get("runtime_source_sha256")
    )
    add(
        "runtime_source_manifest",
        source_ok,
        {
            "recorded_file_count": len(config.get("runtime_source_sha256") or {}),
            "mismatches": source_mismatches,
        },
    )
    assets = config.get("assets", [])
    add(
        "asset_contract",
        len(assets) >= expected_picks
        and all(Path(item["obj_path"]).is_file() for item in assets)
        and all(Path(item["usd_path"]).is_file() for item in assets)
        and all(np.all(np.asarray(item["dimensions_m"], dtype=float) > 0) for item in assets),
        {"asset_count": len(assets)},
    )
    camera_contract = config.get("camera_intrinsics_contract")
    camera_ok = bool(
        camera_contract
        and camera_contract.get("renderer_model") == "omniverse_pinhole_square_pixels"
        and camera_contract.get("maximum_requested_relative_focal_error", 1.0) < 0.001
    )
    add(
        "camera_intrinsics_contract",
        camera_ok or bool(allow_legacy_camera_contract),
        {"legacy_allowed": bool(allow_legacy_camera_contract), "contract": camera_contract},
    )

    perception_events = [
        event["perception"]
        for event in summary.get("events", [])
        if isinstance(event, dict) and isinstance(event.get("perception"), dict)
    ]
    worker_pids = {item.get("pid") for item in perception_events if item.get("ok")}
    sam_pids = {item.get("sam_pid") for item in perception_events if item.get("ok")}
    add(
        "persistent_perception_workers",
        bool(perception_events) and len(worker_pids) == 1 and len(sam_pids) == 1,
        {
            "request_count": len(perception_events),
            "worker_pids": sorted(worker_pids),
            "sam_pids": sorted(sam_pids),
        },
    )

    success_cycles = []
    cycle_reports = []
    for cycle_dir in sorted(path for path in run_dir.glob("cycle_*" ) if path.is_dir()):
        result_path = cycle_dir / "cycle_result.json"
        if not result_path.is_file():
            continue
        result = _read(result_path)
        if result.get("ok") is not True:
            continue
        success_cycles.append(cycle_dir)
        metadata = _read(cycle_dir / "metadata.json")
        lean = metadata.get("outputs", {}).get("mode") == "lean"
        missing = [name for name in required_cycle_files(metadata) if not (cycle_dir / name).is_file()]
        params = _read(cycle_dir / "camera_params.json")
        selection = _read(cycle_dir / "selected_suction.json")
        gripper = _read(cycle_dir / "surface_gripper_contact.json")
        physical = _read(cycle_dir / "physical_validation.json")
        post_pick_home_path = cycle_dir / "post_pick_home.json"
        post_pick_transition_path = cycle_dir / "post_pick_transition.json"
        post_pick_home = _read(post_pick_home_path) if post_pick_home_path.is_file() else {}
        post_pick_transition = (
            _read(post_pick_transition_path)
            if post_pick_transition_path.is_file()
            else {}
        )
        legacy_home = post_pick_home_path.is_file()
        continuous_transition = post_pick_transition_path.is_file()
        if not legacy_home and not continuous_transition:
            missing.append("post_pick_completion")
        rgb = cv2.imread(str(cycle_dir / "rgb.png"), cv2.IMREAD_COLOR)
        depth = np.load(cycle_dir / "depth.npy", allow_pickle=False)
        foreground = cv2.imread(
            str(cycle_dir / "foreground_mask.png"), cv2.IMREAD_GRAYSCALE
        )
        camera_prediction_ok, camera_predictions = _prediction_contract(
            cycle_dir / "suction_predictions_camera.npz", "camera"
        )
        robot_prediction_ok, robot_predictions = _prediction_contract(
            cycle_dir / "suction_predictions_robot.npz", "robot"
        )
        camera_count = len(camera_predictions)
        robot_count = len(robot_predictions)
        camera_to_robot = _read(cycle_dir / "camera_to_robot.json")
        frame_transform_ok, frame_transform_error = _frame_transform_contract(
            camera_predictions, robot_predictions, camera_to_robot
        )
        normal_quality_ok = _normal_quality_contract(
            cycle_dir / "suction_normal_quality.npz", robot_count
        )
        selected_candidate = selection.get("candidate") or {}
        selected_index = int(selected_candidate.get("source_index", -1))
        selected_contact = np.asarray(
            selected_candidate.get("contact_m", []), dtype=float
        )
        selected_normal = np.asarray(
            selected_candidate.get("normal", []), dtype=float
        )
        selected_prediction_ok = bool(
            0 <= selected_index < robot_count
            and selected_contact.shape == (3,)
            and selected_normal.shape == (3,)
            and np.isclose(
                float(selected_candidate.get("score", -1.0)),
                robot_predictions[selected_index, 0],
                atol=1e-6,
            )
            and np.allclose(
                selected_contact * 1000.0,
                robot_predictions[selected_index, 1:4],
                atol=1e-3,
            )
            and np.allclose(
                selected_normal,
                robot_predictions[selected_index, 4:7],
                atol=1e-6,
            )
        )
        trajectory_paths = sorted(cycle_dir.glob("trajectory_*.npz"))
        trajectory_ok, trajectory_stages = _trajectory_contract(trajectory_paths)
        zero_motion_transport = False
        for trajectory_path in trajectory_paths:
            if "transport_raise" not in trajectory_path.stem:
                continue
            with np.load(trajectory_path, allow_pickle=False) as archive:
                zero_motion_transport = bool(
                    np.atleast_2d(archive["positions"]).shape[0] == 1
                )
            if zero_motion_transport:
                break
        with np.load(cycle_dir / "tcp_trace.npz", allow_pickle=False) as archive:
            trace_points = np.asarray(archive["tcp_positions_m"], dtype=np.float64)
            trace_stage_values = archive["stages"].astype(str)
            trace_stages = set(trace_stage_values.tolist())
            trace_joint_arrays = [
                np.asarray(archive[name], dtype=np.float64)
                for name in (
                    "joint_positions_rad",
                    "joint_velocities_rad_s",
                    "joint_position_targets_rad",
                    "joint_velocity_targets_rad_s",
                )
                if name in archive.files
            ]
        handoff = _read(cycle_dir / "release_handoff.json") if (cycle_dir / "release_handoff.json").exists() else {}
        asynchronous_release = physical.get("release_settle_mode") == "overlapped_with_next_pick"
        stable_record = _read(cycle_dir / "release_stability_async.json") if (cycle_dir / "release_stability_async.json").exists() else {}
        immediate_next_pick_handoff = bool(
            physical.get("release_settle_mode") == "no_post_release_tracking"
            and physical.get("release_lower_ok")
            and physical.get("in_target_zone")
            and handoff.get("ok")
            and handoff.get("mode") in {
                "validated_release_arrival",
                "continuous_velocity_waypoint_event",
            }
        )
        direct_release_verified = bool(
            immediate_next_pick_handoff
            or (
                physical.get("release_mode") == "direct_from_measured_release"
                and physical.get("release_lower_ok")
                and physical.get("post_retreat_state_valid")
                and handoff.get("ok")
                and handoff.get("mode") == "validated_release_arrival"
                and (not asynchronous_release or (
                    stable_record.get("ok") and (
                        stable_record.get("stable_observations", 0) >= 3
                        or stable_record.get("acceptance")
                        == "supported_on_belt_at_deadline"
                    )
                ))
            )
        )
        trace_ok = (
            trace_points.ndim == 2
            and trace_points.shape[1] == 3
            and len(trace_points) > 0
            and np.all(np.isfinite(trace_points))
            and len(trace_joint_arrays) == 4
            and all(
                value.shape == (len(trace_points), 6)
                and np.all(np.isfinite(value))
                for value in trace_joint_arrays
            )
            and trace_stage_contract(
                trace_stages
                | ({"transport_raise"} if zero_motion_transport else set())
                | ({"gripper_close"} if gripper.get("closed") is True else set())
                | ({"gripper_open"} if physical.get("release_lower_ok") else set()),
                require_home=legacy_home,
                direct_release_verified=direct_release_verified,
            )
        )
        transport_trace = trace_points[trace_stage_values == "transport_raise"]
        transport_clearance_source = "transport_raise"
        if not len(transport_trace):
            if zero_motion_transport:
                continuous_transport = any(
                    "lift_transport_continuous" in path.stem
                    for path in trajectory_paths
                )
                if continuous_transport:
                    transport_trace = trace_points[
                        np.isin(trace_stage_values, ["lift_planned", "predrop"])
                    ]
                    transport_clearance_source = (
                        "continuous_lift_predrop_before_zero_motion_transport"
                    )
                else:
                    # Legacy direct tilted transport can already end the
                    # physical lift above clearance. Its merged transport stage
                    # records a one-point no-op and emits no simulation frame.
                    transport_trace = trace_points[
                        trace_stage_values == "lift_planned"
                    ]
                    transport_clearance_source = (
                        "lift_planned_before_zero_motion_transport"
                    )
        transport_clearance_ok = bool(
            len(transport_trace) > 0
            and transport_trace[-1, 2]
            >= float(config.get("transport_clearance_tcp_z_m", 0.74)) - 0.02
        )
        direct_path = cycle_dir / "direct_release_transport.json"
        if direct_path.exists() and _read(direct_path).get("accepted") is True:
            # No high-hover waypoint exists on a direct delivery. Validate its
            # measured endpoint instead; physical lift and placement remain
            # independently required below.
            handoff_path = cycle_dir / "release_handoff.json"
            transport_clearance_ok = direct_release_endpoint_ok(
                _read(direct_path),
                _read(handoff_path) if handoff_path.exists() else {},
                _read(direct_path).get("release_position_m", []),
                transport_trace[-1] if len(transport_trace) else [],
            )
            transport_clearance_source = "collision_checked_direct_release_endpoint"
        loaded_path = cycle_dir / 'cached_loaded_route_validation.json'
        if loaded_path.exists() and _read(loaded_path).get('accepted') is True:
            # A checked composite may include descent before the zero-motion
            # raise stage. Its release point is not the old hover checkpoint.
            # Bind the current-world collision proof to the executed NPZ path.
            loaded_trajectories = [path for path in trajectory_paths
                                   if 'lift_transport_continuous' in path.stem]
            transport_clearance_ok = False
            if len(loaded_trajectories) == 1:
                with np.load(loaded_trajectories[0], allow_pickle=False) as archive:
                    transport_clearance_ok = revalidated_loaded_endpoint_ok(
                        _read(loaded_path), handoff, archive['positions'],
                        transport_trace[-1] if len(transport_trace) else [])
            transport_clearance_source = 'revalidated_complete_loaded_release_endpoint'
        if not transport_clearance_ok and zero_motion_transport:
            # A fresh checked full chain can also end at release, without a
            # high-hover waypoint or an accepted cached/shortcut diagnostic.
            loaded_trajectories = [path for path in trajectory_paths
                                   if 'lift_transport_continuous' in path.stem]
            drop_path = cycle_dir / 'drop_target.json'
            if len(loaded_trajectories) == 1 and drop_path.exists():
                path = loaded_trajectories[0]
                records = [item for item in summary.get('trajectories', [])
                           if Path(item.get('path', '')).name == path.name
                           and Path(item.get('path', '')).parent.name == cycle_dir.name]
                if len(records) == 1:
                    with np.load(path, allow_pickle=False) as archive:
                        transport_clearance_ok = executed_loaded_endpoint_ok(
                            records[0], handoff, archive['positions'],
                            archive['joint_names'].tolist(),
                            _read(drop_path).get('release_position', []),
                            transport_trace[-1] if len(transport_trace) else [])
                    if transport_clearance_ok:
                        transport_clearance_source = 'executed_complete_loaded_release_endpoint'
        actual_contract = params.get("simulation_camera_contract")
        actual_camera_ok = bool(
            actual_contract
            and actual_contract.get("actual_matches_renderer_equivalent") is True
            and actual_contract.get("maximum_requested_relative_focal_error", 1.0) < 0.001
        )
        shape_ok = (
            rgb is not None
            and rgb.shape == (720, 1280, 3)
            and depth.shape == (720, 1280)
            and depth.dtype == np.float32
            and np.all(np.isfinite(depth))
            and np.all(depth > 0.0)
            and foreground is not None
            and foreground.shape == depth.shape
            and np.count_nonzero(foreground) > 0
        )
        if lean:
            sam_record = metadata.get("segmentation", {}).get("sam_response") or {}
            sam_instance_ok = bool(
                sam_record.get("ok") is True
                and sam_record.get("transport") == "uncompressed_npz_tmpfs"
                and int(sam_record.get("instance_count", 0)) > 0
                and int(sam_record.get("foreground_pixels", 0)) > 0
            )
        else:
            with np.load(cycle_dir / "sam_instances.npz", allow_pickle=False) as archive:
                sam_instance_ok = bool(
                    "masks" in archive.files and archive["masks"].ndim == 3
                    and archive["masks"].shape[1:] == depth.shape and len(archive["masks"]) > 0
                )
        visual_paths = (
            "mask_overlay.png",
            "sam_overlay.png",
            "workspace_mask_overlay.png",
            "suction_3d_preview.png",
            "suction_rgb_overlay.png",
            "suction_execution_overlay.png",
            "cycle_summary.png",
        )
        visual_ok = all(
            (image := cv2.imread(str(cycle_dir / name), cv2.IMREAD_COLOR)) is not None
            and image.size > 0
            and float(np.std(image)) > 1.0
            for name in visual_paths if not (lean and name in LEAN_OMITTED_FILES)
        )
        ray_distance = gripper.get("raycast", {}).get("forward", {}).get("distance_m")
        rgbd_contact = gripper.get("contact_geometry_source") == "rgbd_point_normal"
        gripper_contact_ok = bool(
            gripper.get("closed") is True
            and float(gripper.get("state_after_close", -1.0)) == 1.0
            and gripper.get("close_attempt_allowed") is True
            and (
                (
                    rgbd_contact
                    and gripper.get("physx_raycast_used_for_control") is False
                    and gripper.get("surface_gripper_feedback_closed") is True
                    and gripper.get("simulation_target_association_match") is True
                    and float(gripper.get("tip_to_contact_distance_m", 1.0)) <= 0.020
                )
                or (
                    not rgbd_contact
                    and gripper.get("raycast_target_match") is True
                    and ray_distance is not None
                    and float(ray_distance) <= 0.0075 + 1e-6
                )
            )
        )
        input_contract_ok = bool(
            metadata.get("inputs", {}).get("depth", "").endswith(".npy")
            and not any(
                str(value).lower().endswith((".h5", ".hdf5"))
                for value in metadata.get("inputs", {}).values()
            )
            and metadata.get("point_cloud", {}).get("depth_encoding") == "metric"
        )
        terminal_completion = bool(
            summary.get("stop_reason") == "max_picks"
            and len(success_cycles) == expected_picks
        )
        cycle_ok = (
            not missing
            and metadata.get("deployment_geometry", {}).get(
                "uses_simulator_ground_truth"
            )
            is False
            and metadata.get("point_cloud", {}).get("sampled_points") == 16384
            and metadata.get("deployment_geometry", {}).get("perceived_obb_count", 0) > 0
            and selection.get("target_source") == "sam3_rgbd_obb"
            and selected_prediction_ok
            and gripper_contact_ok
            and physical.get("in_bin") is True
            and float(physical.get("lift_delta_m", 0.0))
            >= float(selection.get("minimum_physical_lift_m", 0.1))
            and (
                post_pick_home.get("ok") is True
                or terminal_completion
                or (
                    post_pick_transition.get("mode")
                    in {
                        "camera_clear_prefetch",
                        "continuous_staging",
                        "continuous_hold",
                        "continuous_prefetch_transit",
                    }
                    and post_pick_transition.get("ok") is True
                    and (
                        post_pick_transition.get("mode") != "continuous_hold"
                        or post_pick_transition.get(
                            "no_motion_command_after_release_retreat"
                        )
                        is True
                    )
                )
            )
            and shape_ok
            and camera_prediction_ok
            and robot_prediction_ok
            and camera_count == robot_count
            and frame_transform_ok
            and normal_quality_ok
            and sam_instance_ok
            and visual_ok
            and input_contract_ok
            and trajectory_ok
            and trace_ok
            and transport_clearance_ok
            and (actual_camera_ok or allow_legacy_camera_contract)
        )
        cycle_reports.append(
            {
                "cycle": cycle_dir.name,
                "passed": bool(cycle_ok),
                "result": result.get("result"),
                "missing_files": missing,
                "prediction_count": robot_count,
                "selected_prediction_ok": selected_prediction_ok,
                "frame_transform_max_error": frame_transform_error,
                "normal_quality_ok": normal_quality_ok,
                "sam_instance_ok": sam_instance_ok,
                "visual_ok": visual_ok,
                "gripper_contact_ok": gripper_contact_ok,
                "input_contract_ok": input_contract_ok,
                "trajectory_stages": trajectory_stages,
                "trace_stages": sorted(trace_stages),
                "transport_clearance_ok": transport_clearance_ok,
                "transport_clearance_source": transport_clearance_source,
                "zero_motion_transport": zero_motion_transport,
                "transport_raise_final_tcp_z_m": (
                    float(transport_trace[-1, 2]) if len(transport_trace) else None
                ),
                "lift_delta_m": physical.get("lift_delta_m"),
                "minimum_physical_lift_m": selection.get("minimum_physical_lift_m", 0.1),
                "in_bin": physical.get("in_bin"),
                "post_pick_home_ok": post_pick_home.get("ok"),
                "post_pick_transition_ok": post_pick_transition.get("ok"),
                "terminal_completion": terminal_completion,
                "camera_contract_ok": actual_camera_ok,
            }
        )
    add(
        "successful_cycle_artifacts",
        len(success_cycles) == expected_picks
        and len(cycle_reports) == expected_picks
        and all(item["passed"] for item in cycle_reports),
        {"successful_cycle_count": len(success_cycles), "cycles": cycle_reports},
    )

    trajectory_records = [
        item
        for item in summary.get("trajectories", [])
        if isinstance(item, dict) and "stage" in item
    ]
    tracking_records = [
        item
        for item in trajectory_records
        if "maximum_joint_tracking_error_rad" in item
    ]
    tracking_ok = bool(
        tracking_records
        and all(item.get("ok") is True for item in tracking_records)
        and all(item.get("tracking_abort_reason") is None for item in tracking_records)
        and all(
            float(item.get("maximum_joint_tracking_error_rad", 1.0)) <= 0.04 + 1e-6
            for item in tracking_records
        )
        and sum(item.get("stage") == "transport_raise" for item in tracking_records)
        == expected_picks
    )
    add(
        "joint_tracking_execution",
        tracking_ok,
        {
            "record_count": len(tracking_records),
            "maximum_error_rad": max(
                (
                    float(item.get("maximum_joint_tracking_error_rad", 1.0))
                    for item in tracking_records
                ),
                default=None,
            ),
            "abort_reasons": [
                item.get("tracking_abort_reason")
                for item in tracking_records
                if item.get("tracking_abort_reason") is not None
            ],
        },
    )

    final_capture = summary.get("final_capture", {})
    final_rgb = Path(str(final_capture.get("rgb", "")))
    final_depth = Path(str(final_capture.get("depth", "")))
    final_scene = Path(str(summary.get("final_scene", "")))
    final_ok = final_rgb.is_file() and final_depth.is_file() and final_scene.is_file()
    if final_ok:
        image = cv2.imread(str(final_rgb), cv2.IMREAD_COLOR)
        scene_image = cv2.imread(str(final_scene), cv2.IMREAD_COLOR)
        depth = np.load(final_depth, allow_pickle=False)
        final_ok = bool(
            image is not None
            and image.shape == (720, 1280, 3)
            and scene_image is not None
            and scene_image.shape == (720, 1280, 3)
            and float(np.std(scene_image)) > 1.0
            and depth.shape == (720, 1280)
        )
    add(
        "final_scene_capture",
        final_ok,
        {
            "rgb": str(final_rgb),
            "depth": str(final_depth),
            "scene": str(final_scene),
        },
    )
    add(
        "run_visualization",
        (run_dir / "run_overview.png").is_file()
        and (overview := cv2.imread(
            str(run_dir / "run_overview.png"), cv2.IMREAD_COLOR
        ))
        is not None
        and overview.size > 0
        and float(np.std(overview)) > 1.0,
        {"path": str(run_dir / "run_overview.png")},
    )
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "seed": config.get("seed"),
        "parcel_count": config.get("parcel_count"),
        "expected_picks": expected_picks,
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
    }
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--expected-picks", type=int)
    parser.add_argument("--allow-legacy-camera-contract", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        report = validate_run(
            args.run_dir,
            expected_picks=args.expected_picks,
            allow_legacy_camera_contract=args.allow_legacy_camera_contract,
        )
    except Exception as exc:
        report = {
            "schema_version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_dir": str(args.run_dir.expanduser().resolve()),
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "checks": [],
        }
    output = args.output or args.run_dir / "validation_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "run_dir": report["run_dir"],
                "check_count": len(report.get("checks", [])),
                "failed_checks": [
                    item["name"] for item in report.get("checks", []) if not item["passed"]
                ],
                "output": str(output),
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
