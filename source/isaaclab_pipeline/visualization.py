"""Compact visual diagnostics for closed-loop depalletizing runs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np


PANEL_SIZE = (640, 360)


def _read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _project(points_mm, intrinsics):
    points = np.asarray(points_mm, dtype=np.float64)
    z = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 1e-6)
    uv = np.full((len(points), 2), np.nan, dtype=np.float64)
    uv[valid, 0] = intrinsics["fx"] * points[valid, 0] / z[valid] + intrinsics["cx"]
    uv[valid, 1] = intrinsics["fy"] * points[valid, 1] / z[valid] + intrinsics["cy"]
    return uv, valid


def _score_color(score):
    value = np.asarray([[int(round(np.clip(score, 0.0, 1.0) * 255.0))]], dtype=np.uint8)
    return tuple(int(channel) for channel in cv2.applyColorMap(value, cv2.COLORMAP_TURBO)[0, 0])


def _put_label(image, text, origin, color=(245, 245, 245), scale=0.58):
    x, y = origin
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(image, (x - 4, y - height - 5), (x + width + 4, y + baseline + 4), (22, 25, 29), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def write_execution_overlay(
    path,
    rgb_path,
    predictions_camera,
    intrinsics,
    candidate_indices,
    selected_index=None,
    target=None,
    result=None,
):
    """Draw geometry-filtered candidates and the actually selected suction."""
    image = _load_rgb(rgb_path)
    predictions = np.asarray(predictions_camera, dtype=np.float32)
    all_indices = [
        int(index) for index in candidate_indices if 0 <= int(index) < len(predictions)
    ]
    indices = all_indices[:12]
    if selected_index is not None and int(selected_index) in all_indices:
        selected_index = int(selected_index)
        if selected_index not in indices:
            indices[-1:] = [selected_index]
    contacts, contact_valid = _project(predictions[:, 1:4], intrinsics)
    normal_ends, normal_valid = _project(
        predictions[:, 1:4] + predictions[:, 4:7] * 35.0, intrinsics
    )
    height, width = image.shape[:2]

    for rank, index in reversed(list(enumerate(indices, start=1))):
        uv = contacts[index]
        if not contact_valid[index] or not np.isfinite(uv).all():
            continue
        center = tuple(np.rint(uv).astype(np.int32))
        if not (0 <= center[0] < width and 0 <= center[1] < height):
            continue
        selected = selected_index is not None and index == int(selected_index)
        color = (70, 220, 90) if selected else _score_color(predictions[index, 0])
        if normal_valid[index] and np.isfinite(normal_ends[index]).all():
            endpoint = tuple(np.rint(normal_ends[index]).astype(np.int32))
            cv2.arrowedLine(image, center, endpoint, (20, 20, 20), 5, cv2.LINE_AA, tipLength=0.22)
            cv2.arrowedLine(image, center, endpoint, color, 2, cv2.LINE_AA, tipLength=0.22)
        radius = 11 if selected else 6
        cv2.circle(image, center, radius, (20, 20, 20), -1, cv2.LINE_AA)
        if selected:
            cv2.circle(image, center, radius - 2, color, -1, cv2.LINE_AA)
            cv2.circle(image, center, 3, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(image, center, radius - 2, color, 2, cv2.LINE_AA)

    status = f"feasible {len(all_indices)}  shown {len(indices)}"
    if selected_index is not None and 0 <= int(selected_index) < len(predictions):
        selected_rank = (
            all_indices.index(int(selected_index)) + 1
            if int(selected_index) in all_indices
            else "?"
        )
        status += (
            f"  selected #{selected_rank} score "
            f"{predictions[int(selected_index), 0]:.3f}"
        )
    if target:
        status += f"  {target}"
    if result:
        status += f"  {result}"
    _put_label(image, status, (18, 31))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"failed to write {path}")
    return path


def write_execution_3d(
    path,
    scene_points_path,
    extrinsic,
    selection,
    drop_target=None,
    tcp_trace_path=None,
):
    """Render the selected suction and executed or planned TCP path in base frame."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import open3d as o3d

    from isaaclab_pipeline.geometry import quat_wxyz_to_matrix

    point_cloud = o3d.io.read_point_cloud(str(scene_points_path))
    points = np.asarray(point_cloud.points, dtype=np.float64) * 0.001
    colors = np.asarray(point_cloud.colors, dtype=np.float64)
    if not len(points):
        raise ValueError(f"empty scene point cloud: {scene_points_path}")
    quaternion_xyzw = np.asarray(extrinsic["quaternion_xyzw"], dtype=np.float64)
    rotation = quat_wxyz_to_matrix(
        [
            quaternion_xyzw[3],
            quaternion_xyzw[0],
            quaternion_xyzw[1],
            quaternion_xyzw[2],
        ]
    )
    points = points @ rotation.T + np.asarray(extrinsic["translation_m"])
    stride = max(1, int(math.ceil(len(points) / 12000)))
    points = points[::stride]
    colors = colors[::stride] if len(colors) else np.full((len(points), 3), 0.55)

    candidate = selection.get("candidate", {})
    contact = np.asarray(candidate["contact_m"], dtype=np.float64)
    normal = np.asarray(candidate["normal"], dtype=np.float64)
    task_path = [
        np.asarray(candidate["pregrasp_m"], dtype=np.float64),
        np.asarray(candidate["tcp_contact_m"], dtype=np.float64),
        np.asarray(candidate["tcp_contact_m"], dtype=np.float64)
        + np.asarray([0.0, 0.0, 0.16]),
    ]
    if drop_target:
        attempts = drop_target.get("planning_attempts", [])
        chosen = next(
            (attempt for attempt in attempts if attempt.get("planner_success")),
            drop_target,
        )
        task_path.extend(
            [
                np.asarray(chosen["predrop_position"], dtype=np.float64),
                np.asarray(chosen["release_position"], dtype=np.float64),
            ]
        )
    task_path = np.asarray(task_path)

    trace = None
    trace_stages = None
    if tcp_trace_path and Path(tcp_trace_path).is_file():
        with np.load(tcp_trace_path, allow_pickle=False) as data:
            trace = np.asarray(data["tcp_positions_m"], dtype=np.float64)
            trace_stages = np.asarray(data["stages"])

    figure = plt.figure(figsize=(10.5, 7.2), dpi=150)
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=np.clip(colors, 0.0, 1.0),
        s=1.1,
        alpha=0.58,
        depthshade=False,
    )
    if trace is not None and len(trace):
        axis.plot(
            trace[:, 0],
            trace[:, 1],
            trace[:, 2],
            color="#087e8b",
            linewidth=2.4,
            label="executed TCP",
        )
        for stage in ("contact", "lift", "predrop", "release_lower"):
            stage_points = trace[trace_stages == stage]
            if len(stage_points):
                axis.scatter(*stage_points[-1], s=28, color="#087e8b")
    axis.plot(
        task_path[:, 0],
        task_path[:, 1],
        task_path[:, 2],
        color="#e76f51",
        linewidth=1.8,
        linestyle="--",
        marker="o",
        markersize=4,
        label="task waypoints",
    )
    axis.scatter(
        *contact,
        s=95,
        color="#2a9d4b",
        marker="*",
        label="selected suction",
    )
    axis.quiver(
        contact[0],
        contact[1],
        contact[2],
        normal[0],
        normal[1],
        normal[2],
        length=0.09,
        color="#2a9d4b",
        linewidth=2.4,
        arrow_length_ratio=0.22,
    )
    axis.set_xlim(0.30, 1.08)
    axis.set_ylim(-0.92, 0.52)
    axis.set_zlim(0.10, 1.02)
    axis.set_box_aspect((0.78, 1.44, 0.92))
    axis.view_init(elev=31, azim=-132)
    axis.set_xlabel("base X (m)")
    axis.set_ylabel("base Y (m)")
    axis.set_zlabel("base Z (m)")
    axis.set_title(
        f"Selected suction and motion | {selection.get('target', 'unknown')} | "
        f"score {float(candidate.get('score', 0.0)):.3f}"
    )
    axis.legend(loc="upper left")
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _fit_panel(image, size=PANEL_SIZE):
    target_w, target_h = size
    canvas = np.full((target_h, target_w, 3), 242, dtype=np.uint8)
    scale = min(target_w / image.shape[1], target_h / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    x = (target_w - resized.shape[1]) // 2
    y = (target_h - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def _missing_panel(label):
    panel = np.full((PANEL_SIZE[1], PANEL_SIZE[0], 3), 238, dtype=np.uint8)
    cv2.putText(panel, label, (32, PANEL_SIZE[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2, cv2.LINE_AA)
    return panel


def _panel(cycle_dir, names, missing):
    for name in names:
        path = cycle_dir / name
        if not path.is_file():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            return _fit_panel(image)
    return _missing_panel(missing)


def write_cycle_summary(cycle_dir):
    cycle_dir = Path(cycle_dir)
    result = _read_json(cycle_dir / "cycle_result.json", {}) or {}
    panels = [
        _panel(cycle_dir, ["rgb.png"], "RGB unavailable"),
        _panel(cycle_dir, ["workspace_mask_overlay.png", "mask_overlay.png", "sam_overlay.png"], "Mask unavailable"),
        _panel(cycle_dir, ["suction_execution_overlay.png", "suction_rgb_overlay.png"], "Suction unavailable"),
        _panel(cycle_dir, ["suction_execution_3d.png", "suction_3d_preview.png"], "3D preview unavailable"),
    ]
    foreground_label = (
        "Effective foreground"
        if (cycle_dir / "workspace_mask_overlay.png").is_file()
        else "SAM foreground"
    )
    labels = ["RGB", foreground_label, "Feasible and selected", "Selected suction and path 3D"]
    for panel, label in zip(panels, labels):
        cv2.rectangle(panel, (0, 0), (PANEL_SIZE[0], 32), (22, 25, 29), -1)
        cv2.putText(panel, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
    body = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])
    header = np.full((58, body.shape[1], 3), 250, dtype=np.uint8)
    cycle_name = cycle_dir.name.replace("_", " ")
    status = result.get("result", "pending")
    ok = result.get("ok")
    color = (36, 145, 70) if ok else ((40, 120, 210) if ok is False else (70, 70, 70))
    cv2.putText(header, cycle_name, (16, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(header, str(status), (210, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    output = np.vstack([header, body])
    path = cycle_dir / "cycle_summary.png"
    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"failed to write {path}")
    return path


def write_run_overview(run_dir):
    run_dir = Path(run_dir)
    summaries = []
    for cycle_dir in sorted(path for path in run_dir.glob("cycle_*" ) if path.is_dir()):
        summaries.append(_load_rgb(write_cycle_summary(cycle_dir)))
    if not summaries:
        return None
    tile_w = 600
    tiles = []
    for image in summaries:
        scale = tile_w / image.shape[1]
        tiles.append(cv2.resize(image, (tile_w, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA))
    tile_h = max(tile.shape[0] for tile in tiles)
    columns = min(3, len(tiles))
    rows = int(math.ceil(len(tiles) / columns))
    canvas = np.full((rows * tile_h, columns * tile_w, 3), 235, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        canvas[row * tile_h : row * tile_h + tile.shape[0], column * tile_w : (column + 1) * tile_w] = tile
    summary = _read_json(run_dir / "run_summary.json", {}) or {}
    config = _read_json(run_dir / "run_config.json", {}) or {}
    scenario = config.get("scenario")
    task_name = "conveyor sorting" if scenario == "conveyor" else "depalletizing"
    header = np.full((72, canvas.shape[1], 3), 250, dtype=np.uint8)
    title = f"Diffusion-Suction {task_name} | picks {summary.get('successful_picks', '?')} | {summary.get('stop_reason', 'running')}"
    cv2.putText(header, title, (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    output = np.vstack([header, canvas])
    path = run_dir / "run_overview.png"
    if not cv2.imwrite(str(path), output):
        raise RuntimeError(f"failed to write {path}")
    return path
