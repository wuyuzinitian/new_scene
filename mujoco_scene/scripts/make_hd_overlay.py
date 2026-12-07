#!/usr/bin/env python3
"""HD (1920x1080) live-style perception HUD for the new_scene 8-pick replay.

The main frame is the 1080p/50 fps scene video.  A translucent top-left panel
shows the current pick, the live arm stage and two progress bars; the top-right
panel is the YOLOE-26 perception view with the target mask and the selected
GraspGen grasp, plus the measured segmentation/GraspGen/chain timings.  All
stage text, progress and the LIVE pulse update on every frame from
``stage_timeline.csv``; the perception snapshot switches with the current pick.

Run:
    ~/opt/anaconda3/envs/estun_pipeline/bin/python scripts/make_hd_overlay.py \
        --source-run runs/perception_source_yoloe26_compat_g512 \
        --main-video runs/rrt_pick_8_yoloe26/video.mp4 \
        --stage-timeline runs/rrt_pick_8_yoloe26/stage_timeline.csv \
        --out runs/rrt_pick_8_yoloe26/video_perception_overlay.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

PKG = Path(__file__).resolve().parents[1]
ROBOT_BASE = np.array([1.55, 0.5, 2.22])
CAMERA_PARAMS = dict(fx=924.277380, fy=925.738464, cx=640.0, cy=360.0)
CAMERA_TO_ROBOT_T = np.array([-0.570400, -1.180000, 0.891300])
CAMERA_TO_ROBOT_Q = np.array([0.930397, 0.196116, -0.063872, -0.303018])
VIDEO_CAMERA_EYE = np.array([4.60, -5.20, 5.70])
VIDEO_CAMERA_TARGET = np.array([1.65, 0.00, 2.15])
VIDEO_CAMERA_FOVY = 55.0

FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

COLORS = dict(
    panel=(17, 21, 28, 218),
    panel_edge=(255, 255, 255, 28),
    shadow=(0, 0, 0, 110),
    text=(240, 244, 248, 255),
    muted=(150, 161, 176, 255),
    accent=(84, 227, 165, 255),
    accent_dim=(84, 227, 165, 70),
    warn=(255, 176, 32, 255),
    live=(255, 84, 84, 255),
    mask=(255, 79, 61),
    grasp=(255, 255, 255),
)
STAGE_ZH = {
    "approach": "机械臂进近",
    "descent": "接触下降",
    "close_weld": "夹爪闭合",
    "lift": "载物抬升",
    "escape": "撤离",
    "transport": "载物搬运",
    "release_open": "张爪释放",
    "release_retreat": "释放上退",
    "init": "初始化",
    "done": "完成",
}
STAGE_COLOR = {
    "approach": (76, 141, 246),
    "descent": (74, 178, 176),
    "close_weld": (255, 158, 64),
    "lift": (190, 142, 108),
    "escape": (164, 120, 210),
    "transport": (84, 227, 165),
    "release_open": (255, 105, 105),
    "release_retreat": (255, 134, 120),
    "init": (120, 132, 148),
    "done": (84, 227, 165),
}


def quat_matrix(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


CAMERA_R = quat_matrix(CAMERA_TO_ROBOT_Q)
K = np.array([[CAMERA_PARAMS["fx"], 0.0, CAMERA_PARAMS["cx"]],
              [0.0, CAMERA_PARAMS["fy"], CAMERA_PARAMS["cy"]],
              [0.0, 0.0, 1.0]])


def project(points_robot):
    points = np.asarray(points_robot, dtype=float)
    camera = (points - CAMERA_TO_ROBOT_T) @ CAMERA_R
    pixels = (K @ camera.T).T
    pixels[:, 0] /= pixels[:, 2]
    pixels[:, 1] /= pixels[:, 2]
    return pixels[:, :2], camera[:, 2]


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)


def rounded(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline,
                           width=width)


def text(draw, xy, value, size, fill, bold=False, anchor="la"):
    draw.text(xy, value, font=font(size, bold), fill=fill, anchor=anchor)


def source_cycles(source_run):
    sequence = json.loads((source_run / "sequence.json").read_text())["cycles"]
    return {int(cycle["target"]["name"].split("_")[-1]): cycle for cycle in sequence}


def find_cycle(source_run, parcel):
    cycles = source_cycles(source_run)
    if parcel not in cycles:
        raise ValueError(f"parcel {parcel} not in source run")
    return cycles[parcel]


def perception_crop(source_run, parcel, size):
    cycle = find_cycle(source_run, parcel)
    perception = source_run / "perception"
    instances = np.load(perception / "observed_instances.npz", allow_pickle=False)
    masks = instances["masks"]
    predicted = instances["predicted_mask_indices"]
    mask = masks[int(cycle["target"]["instance_mask_index"])].astype(bool)
    pose = np.asarray(cycle["pose"], dtype=float)
    rgb = cv2.imread(str(perception / "rgb.png"), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(perception / "rgb.png")
    ys, xs = np.where(masks[predicted].any(axis=0))
    pad = 45
    x0 = max(0, int(xs.min()) - pad) if len(xs) else 700
    x1 = min(rgb.shape[1], int(xs.max()) + pad) if len(xs) else 1200
    y0 = max(0, int(ys.min()) - pad) if len(ys) else 100
    y1 = min(rgb.shape[0], int(ys.max()) + pad) if len(ys) else 560
    crop = rgb[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    overlay = crop.astype(np.float32)
    overlay[crop_mask] = (overlay[crop_mask] * 0.55
                          + np.array(COLORS["mask"][::-1], dtype=np.float32) * 0.45)
    crop = np.clip(overlay, 0, 255).astype(np.uint8)
    mask_ys, mask_xs = np.where(crop_mask)
    center = (np.array([mask_xs.mean(), mask_ys.mean()])
              if len(mask_xs) else np.array([crop.shape[1] / 2, crop.shape[0] / 2]))
    base = pose[:3, 3]
    pixels, depth = project(np.vstack([
        base, base + pose[:3, 2] * 0.05, base + pose[:3, 0] * 0.05]))
    if (depth > 0.05).all():
        base_px, approach_px, closing_px = pixels
        approach_dir = approach_px - base_px
        closing_dir = closing_px - base_px
        if np.linalg.norm(approach_dir) > 1e-6:
            approach_dir /= np.linalg.norm(approach_dir)
        if np.linalg.norm(closing_dir) > 1e-6:
            closing_dir /= np.linalg.norm(closing_dir)
        center = center.astype(int)
        cv2.ellipse(crop, tuple(center), (34, 27), 0, 0, 360,
                    COLORS["grasp"], 2, cv2.LINE_AA)
        palm = center - approach_dir * 19
        finger_a = center + closing_dir * 23
        finger_b = center - closing_dir * 23
        cv2.line(crop, tuple(palm.astype(int)), tuple(finger_a.astype(int)),
                 COLORS["grasp"], 3, cv2.LINE_AA)
        cv2.line(crop, tuple(palm.astype(int)), tuple(finger_b.astype(int)),
                 COLORS["grasp"], 3, cv2.LINE_AA)
        cv2.circle(crop, tuple(center), 4, COLORS["grasp"], -1, cv2.LINE_AA)
    image = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    image = ImageOps.pad(image, size, color=(22, 27, 34), centering=(0.5, 0.5))
    mask_round = Image.new("L", size, 0)
    ImageDraw.Draw(mask_round).rounded_rectangle(
        (0, 0, size[0] - 1, size[1] - 1), radius=16, fill=255)
    rounded_image = Image.new("RGB", size, (22, 27, 34))
    rounded_image.paste(image, (0, 0), mask_round)
    return rounded_image, cycle


def load_stage_rows(path):
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["cycle"]) < 0:
                continue
            rows.append(dict(cycle=int(row["cycle"]), parcel=int(row["parcel"]),
                             stage=row["stage"], start=float(row["start_s"]),
                             end=float(row["end_s"])))
    rows.sort(key=lambda row: (row["start"], row["end"]))
    return rows


def cycle_windows(rows):
    windows = {}
    for row in rows:
        item = windows.setdefault(row["cycle"], dict(start=row["start"],
                                                      end=row["end"],
                                                      parcel=row["parcel"]))
        item["start"] = min(item["start"], row["start"])
        item["end"] = max(item["end"], row["end"])
    return windows


def perception_timing(run_dir, source_run):
    chain_path = run_dir / "perception_chain_test.csv"
    if chain_path.is_file():
        rows = {row["case"]: row for row in csv.DictReader(chain_path.open())}
        warm = rows.get("new_frame_warm", {})
        return dict(backend=warm.get("backend", "yoloe26"),
                    segmentation=float(warm.get("sam3_s", 0.0)),
                    graspgen=float(warm.get("graspgen_s", 0.0)),
                    e2e=float(warm.get("end_to_end_s", 0.0)))
    metadata = json.loads((source_run / "perception/grasp_metadata.json").read_text())
    timings = metadata.get("timings", {})
    sam = timings.get("sam_report", {})
    return dict(backend=metadata.get("segmentation_backend", "sam3"),
                segmentation=float(sam.get("sam_bridge_wall_s", 0.0)),
                graspgen=float(timings.get("graspgen_inference_synchronized_wall_s", 0.0)),
                e2e=float(timings.get("end_to_end_wall_s", 0.0)))


def project_video(points, width, height):
    """Project world points into the fixed ``video`` camera image."""
    points = np.asarray(points, dtype=float)
    forward = VIDEO_CAMERA_TARGET - VIDEO_CAMERA_EYE
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = points - VIDEO_CAMERA_EYE
    depth = relative @ forward
    focal = (height / 2.0) / np.tan(np.radians(VIDEO_CAMERA_FOVY) / 2.0)
    pixels = np.empty((len(points), 2), dtype=np.float64)
    pixels[:, 0] = width / 2.0 + focal * (relative @ right) / np.maximum(depth, 1e-6)
    pixels[:, 1] = height / 2.0 - focal * (relative @ up) / np.maximum(depth, 1e-6)
    return pixels, depth


TRAIL_WINDOW_S = 1.5


def draw_trail(frame, trajectory, t, trail_color=(200, 214, 90),
               recent_color=(70, 200, 255)):
    """Draw only a short 3-D tail of the end-effector path."""
    if trajectory is None or len(trajectory) < 2:
        return frame
    times = trajectory[:, 0]
    end = int(np.searchsorted(times, t, side="right"))
    start = int(np.searchsorted(times, max(times[0], t - TRAIL_WINDOW_S),
                                side="left"))
    if end - start < 2:
        return frame
    height, width = frame.shape[:2]
    pixels, depth = project_video(trajectory[start:end, 1:4], width, height)
    valid = depth > 0.05
    if not valid.any():
        return frame
    points = pixels[valid].astype(np.int32)
    if len(points) < 2:
        return frame
    # Only the recent window is kept; older path is discarded.  A short
    # gradient tail (teal -> orange) plus a soft glow keeps it readable.
    glow = frame.copy()
    for index in range(len(points) - 1):
        cv2.line(glow, tuple(points[index]), tuple(points[index + 1]),
                 trail_color, 5, cv2.LINE_AA)
    frame = cv2.addWeighted(glow, 0.16, frame, 0.84, 0)
    for index in range(len(points) - 1):
        fraction = index / max(1, len(points) - 2)
        color = tuple(int(trail_color[c] + (recent_color[c] - trail_color[c]) * fraction)
                      for c in range(3))
        cv2.line(frame, tuple(points[index]), tuple(points[index + 1]),
                 color, 2, cv2.LINE_AA)
    tip = points[-1]
    cv2.circle(frame, tuple(tip), 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(tip), 6, recent_color, 1, cv2.LINE_AA)
    cv2.putText(frame, "TCP", (int(tip[0]) + 10, int(tip[1]) - 7),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (15, 18, 22), 3, cv2.LINE_AA)
    cv2.putText(frame, "TCP", (int(tip[0]) + 10, int(tip[1]) - 7),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def load_ee_trajectory(path):
    if path is None or not path.is_file():
        return None
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append((float(row["time_s"]), float(row["x_m"]),
                         float(row["y_m"]), float(row["z_m"])))
    return np.asarray(rows, dtype=float) if rows else None


def draw_hud(base, t, active, rows, windows, insets, timings, backend_label,
             total_picks):
    width, height = base.size
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    if active is not None:
        pick = active["cycle"] + 1
        parcel = active["parcel"]
        stage = active["stage"]
        stage_zh = STAGE_ZH.get(stage, stage)
        stage_color = STAGE_COLOR.get(stage, COLORS["accent"][:3])
        cycle_window = windows[active["cycle"]]
        cycle_progress = float(np.clip(
            (t - cycle_window["start"]) / max(1e-6, cycle_window["end"] - cycle_window["start"]),
            0.0, 1.0))
        stage_progress = float(np.clip(
            (t - active["start"]) / max(1e-6, active["end"] - active["start"]),
            0.0, 1.0))
        inset = insets.get(parcel)
        status = "实时"
    else:
        pick = 1 if t < rows[0]["start"] else total_picks
        parcel = rows[0]["parcel"] if t < rows[0]["start"] else rows[-1]["parcel"]
        stage = "init" if t < rows[0]["start"] else "done"
        stage_zh = STAGE_ZH[stage]
        stage_color = STAGE_COLOR[stage][:3]
        cycle_progress = 0.0 if stage == "init" else 1.0
        stage_progress = 0.0 if stage == "init" else 1.0
        inset = insets.get(parcel)
        status = "等待" if stage == "init" else "完成"

    # ----- left status panel -----
    left = (36, 32, 36 + 880, 32 + 252)
    draw.rounded_rectangle((left[0] + 4, left[1] + 10, left[2] + 4, left[3] + 10),
                           radius=26, fill=COLORS["shadow"])
    draw.rounded_rectangle(left, radius=26, fill=COLORS["panel"],
                           outline=COLORS["panel_edge"], width=1)
    draw.rounded_rectangle((left[0], left[1] + 20, left[0] + 7, left[3] - 20),
                           radius=4, fill=COLORS["accent"])
    text(draw, (left[0] + 30, left[1] + 20),
         "YOLOE-26  ·  GraspGen  ·  RRT-Connect", 38, COLORS["text"], bold=True)
    text(draw, (left[0] + 30, left[1] + 76),
         f"第 {pick} / {total_picks} 件     feed_parcel_{parcel:02d}",
         30, COLORS["accent"])
    chip = (left[0] + 30, left[1] + 126, left[0] + 30 + 250, left[1] + 176)
    draw.rounded_rectangle(chip, radius=12, fill=stage_color + (235,))
    text(draw, ((chip[0] + chip[2]) // 2, (chip[1] + chip[3]) // 2),
         stage_zh, 27, (15, 18, 22, 255), bold=True, anchor="mm")
    text(draw, (chip[2] + 22, chip[1] + 2),
         f"{stage_progress * 100:3.0f}%", 25, COLORS["muted"])
    # pick progress bar
    bar = (left[0] + 30 + 250 + 130, left[1] + 140,
           left[2] - 30, left[1] + 164)
    draw.rounded_rectangle(bar, radius=12, fill=(255, 255, 255, 26))
    draw.rounded_rectangle((bar[0], bar[1], bar[0] + max(8, int((bar[2] - bar[0]) * cycle_progress)),
                            bar[3]), radius=12, fill=COLORS["accent"])
    timing = (f"感知链路 {timings['e2e']*1000:.0f} ms   ·   "
              f"分割 {timings['segmentation']*1000:.0f} ms   ·   "
              f"GraspGen {timings['graspgen']*1000:.0f} ms")
    text(draw, (left[0] + 30, left[1] + 180), timing, 23, COLORS["muted"])
    text(draw, (left[0] + 30, left[1] + 212),
         "末端 3D 轨迹（最近 1.5 s）  ·  grasp_tcp_site  ·  50 Hz", 22, COLORS["muted"])

    # ----- right perception panel -----
    right_w, right_h = 700, 626
    right = (width - 36 - right_w, 32, width - 36, 32 + right_h)
    draw.rounded_rectangle((right[0] + 4, right[1] + 10, right[2] + 4, right[3] + 10),
                           radius=26, fill=COLORS["shadow"])
    draw.rounded_rectangle(right, radius=26, fill=COLORS["panel"],
                           outline=COLORS["panel_edge"], width=1)
    text(draw, (right[0] + 24, right[1] + 18),
         f"实时感知  ·  {backend_label}", 30, COLORS["text"], bold=True)
    # LIVE pulse
    pulse = 4 + 2.3 * (0.5 + 0.5 * math.sin(t * math.tau * 1.6))
    cx, cy = right[2] - 62, right[1] + 38
    draw.ellipse((cx - pulse, cy - pulse, cx + pulse, cy + pulse),
                 fill=COLORS["live"][:3] + (255,))
    text(draw, (cx + 14, cy), "LIVE", 22, COLORS["live"], bold=True, anchor="lm")
    text(draw, (right[0] + 24, right[1] + 62),
         f"目标  feed_parcel_{parcel:02d}   ·   {stage_zh}", 24, COLORS["muted"])
    box = (right[0] + 20, right[1] + 98,
           right[2] - 20, right[1] + 98 + 408)
    if inset is not None:
        insert = inset.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
        overlay.paste(insert, (box[0], box[1]))
        draw.rounded_rectangle(box, radius=16, outline=(255, 255, 255, 60), width=2)
    foot_y = box[3] + 18
    text(draw, (right[0] + 24, foot_y),
         "YOLOE-26 掩码 + GraspGen 抓取", 24, COLORS["text"])
    text(draw, (right[0] + 24, foot_y + 38),
         f"分割 {timings['segmentation']*1000:.0f} ms   ·   "
         f"GraspGen {timings['graspgen']*1000:.0f} ms   ·   "
         f"e2e {timings['e2e']*1000:.0f} ms", 23, COLORS["muted"])

    return Image.alpha_composite(base, overlay)


def active_row(t, rows):
    candidates = [row for row in rows if row["start"] - 1e-9 <= t <= row["end"] + 1e-9]
    if not candidates:
        return None
    # release_retreat and release_open overlap; prefer the retreat sub-stage.
    candidates.sort(key=lambda row: (row["start"], row["end"]))
    return candidates[-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path,
                        default=PKG / "runs/perception_source_yoloe26_compat_g512")
    parser.add_argument("--main-video", type=Path,
                        default=PKG / "runs/rrt_pick_8_yoloe26/video.mp4")
    parser.add_argument("--stage-timeline", type=Path,
                        default=PKG / "runs/rrt_pick_8_yoloe26/stage_timeline.csv")
    parser.add_argument("--out", type=Path,
                        default=PKG / "runs/rrt_pick_8_yoloe26/video_perception_overlay.mp4")
    parser.add_argument("--run-dir", type=Path,
                        default=PKG / "runs/rrt_pick_8_yoloe26")
    parser.add_argument("--ee-trajectory", type=Path, default=None,
                        help="TCP trajectory CSV (default: RUN_DIR/ee_trajectory.csv)")
    parser.add_argument("--no-hud", action="store_true",
                        help="draw only the 3-D TCP trail, without the HUD panels")
    args = parser.parse_args(argv)
    ee_path = args.ee_trajectory or (args.run_dir / "ee_trajectory.csv")
    rows = load_stage_rows(args.stage_timeline)
    windows = cycle_windows(rows)
    trajectory = load_ee_trajectory(ee_path)
    timings = perception_timing(args.run_dir, args.source_run)
    backend_label = "YOLOE-26" if timings["backend"] == "yoloe26" else "SAM3"
    parcels = sorted({row["parcel"] for row in rows})
    insets = {parcel: perception_crop(args.source_run, parcel, (660, 408))[0]
              for parcel in parcels}
    summary = json.loads((args.run_dir / "rrt_pick_summary.json").read_text())
    total_picks = len(summary.get("records", parcels))
    capture = cv2.VideoCapture(str(args.main_video))
    if not capture.isOpened():
        raise FileNotFoundError(args.main_video)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or summary.get("video", {}).get("fps", 50))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(args.out)
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t = frames / fps
        frame = draw_trail(frame, trajectory, t)
        if not args.no_hud:
            active = active_row(t, rows)
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            image = draw_hud(image, t, active, rows, windows, insets, timings,
                             backend_label, total_picks)
            frame = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        writer.write(frame)
        frames += 1
    capture.release()
    writer.release()
    report = dict(video=str(args.out.resolve()), frames=frames, fps=fps,
                  width=width, height=height,
                  duration_s=round(frames / fps, 3),
                  backend=timings["backend"],
                  perception_e2e_s=round(timings["e2e"], 4),
                  ee_trail_points=(0 if trajectory is None else int(len(trajectory))),
                  ee_trail_csv=str(ee_path) if trajectory is not None else None)
    (args.out.with_suffix(args.out.suffix + ".json")).write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
