#!/usr/bin/env python3
"""Composite a SAM3 + GraspGen perception overlay onto a MuJoCo run video.

The main view is the existing scene video (``renders/transport_demo.mp4`` by
default).  A top-left banner names the pipeline and pick, and a top-right inset
shows the perception camera with the target SAM3 mask and the selected
GraspGen grasp, matching the reference ``video_perception_overlay.mp4`` style.

Run:
    ~/mujoco_env/bin/python scripts/make_perception_overlay.py --parcel 0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parents[1]
ROBOT_BASE = np.array([1.55, 0.5, 2.22])
CAMERA_PARAMS = dict(fx=924.277380, fy=925.738464, cx=640.0, cy=360.0)
CAMERA_TO_ROBOT_T = np.array([-0.570400, -1.180000, 0.891300])
CAMERA_TO_ROBOT_Q = np.array([0.930397, 0.196116, -0.063872, -0.303018])
INSET_SIZE = (360, 270)
BANNER_HEIGHT = 88
BANNER_WIDTH = 700
MASK_COLOR = (255, 79, 61)
GRASP_COLOR = (255, 255, 255)


def quat_matrix(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


CAMERA_R = quat_matrix(CAMERA_TO_ROBOT_Q)  # camera optical -> robot base
K = np.array([[CAMERA_PARAMS["fx"], 0.0, CAMERA_PARAMS["cx"]],
              [0.0, CAMERA_PARAMS["fy"], CAMERA_PARAMS["cy"]],
              [0.0, 0.0, 1.0]])


def project(points_robot):
    """Project robot-base points into the perception image."""
    points = np.asarray(points_robot, dtype=float)
    camera = (points - CAMERA_TO_ROBOT_T) @ CAMERA_R
    pixels = (K @ camera.T).T
    pixels[:, 0] /= pixels[:, 2]
    pixels[:, 1] /= pixels[:, 2]
    return pixels[:, :2], camera[:, 2]


def find_cycle(source_run, parcel):
    sequence = json.loads((source_run / "sequence.json").read_text())
    for cycle in sequence["cycles"]:
        if cycle["target"]["name"] == f"feed_parcel_{parcel:02d}":
            return cycle
    raise ValueError(f"parcel {parcel} not in source run")


def load_target(source_run, parcel):
    cycle = find_cycle(source_run, parcel)
    perception = source_run / "perception"
    instances = np.load(perception / "observed_instances.npz", allow_pickle=False)
    masks = instances["masks"]
    predicted = instances["predicted_mask_indices"]
    mask_index = int(cycle["target"]["instance_mask_index"])
    mask = masks[mask_index].astype(bool)
    pose = np.asarray(cycle["pose"], dtype=float)
    return cycle, mask, pose, masks, predicted, perception


def make_inset(perception, mask, pose, masks, predicted, cycle, backend_label="SAM3"):
    rgb = cv2.imread(str(perception / "rgb.png"), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(perception / "rgb.png")
    # Crop around all predicted parcel masks so the inset shows the whole
    # front staging patch, not just a single parcel.
    ys, xs = np.where(masks[predicted].any(axis=0))
    if len(xs):
        pad = 35
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(rgb.shape[1], int(xs.max()) + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(rgb.shape[0], int(ys.max()) + pad)
    else:
        x0, y0, x1, y1 = 700, 100, 1200, 560
    crop = rgb[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    overlay = crop.astype(np.float32)
    overlay[crop_mask] = overlay[crop_mask] * 0.55 + np.array(MASK_COLOR[::-1]) * 0.45
    crop = np.clip(overlay, 0, 255).astype(np.uint8)

    # The selected GraspGen pose is drawn as a 2D gripper anchored on the
    # target mask centroid (the reference overlay shows the hand on the
    # target).  The pose supplies the approach/closing orientation.
    mask_ys, mask_xs = np.where(crop_mask)
    if len(mask_xs):
        center = np.array([mask_xs.mean(), mask_ys.mean()])
    else:
        center = np.array([crop.shape[1] / 2.0, crop.shape[0] / 2.0])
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
        cv2.ellipse(crop, tuple(center), (32, 26), 0, 0, 360, GRASP_COLOR, 2,
                    cv2.LINE_AA)
        palm = center - approach_dir * 18
        finger_a = center + closing_dir * 22
        finger_b = center - closing_dir * 22
        cv2.line(crop, tuple(palm.astype(int)), tuple(finger_a.astype(int)),
                 GRASP_COLOR, 3, cv2.LINE_AA)
        cv2.line(crop, tuple(palm.astype(int)), tuple(finger_b.astype(int)),
                 GRASP_COLOR, 3, cv2.LINE_AA)
        cv2.circle(crop, tuple(center), 4, GRASP_COLOR, -1, cv2.LINE_AA)

    inset = cv2.resize(crop, INSET_SIZE, interpolation=cv2.INTER_AREA)
    inset = cv2.copyMakeBorder(inset, 2, 2, 2, 2, cv2.BORDER_CONSTANT,
                               value=(255, 255, 255))
    pick = int(cycle["cycle"]) + 1
    total = len(json.loads((Path(cycle["_source"]).parent / "sequence.json").read_text())["cycles"]) \
        if "_source" in cycle else 8
    label = f"pick {pick}/{total}  {cycle['target']['name']}"
    cv2.rectangle(inset, (0, 0), (inset.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(inset, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(inset, (0, inset.shape[0] - 28),
                  (inset.shape[1], inset.shape[0]), (0, 0, 0), -1)
    cv2.putText(inset, f"{backend_label} mask + GraspGen grasp",
                (8, inset.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (235, 235, 235), 1, cv2.LINE_AA)
    return inset


def draw_banner(frame, parcel, cycle, total, backend_label="SAM3"):
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (BANNER_WIDTH, BANNER_HEIGHT), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.putText(frame, f"{backend_label} + GraspGen -> RRT-Connect", (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2, cv2.LINE_AA)
    pick = int(cycle["cycle"]) + 1
    cv2.putText(frame, f"pick {pick}/{total}  {cycle['target']['name']}",
                (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                (120, 255, 120), 2, cv2.LINE_AA)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path,
                        default=PKG / "runs/perception_source_seed42")
    parser.add_argument("--main-video", type=Path,
                        default=PKG / "renders/transport_demo.mp4")
    parser.add_argument("--parcel", type=int, default=0)
    parser.add_argument("--stage-timeline", type=Path,
                        help="stage_timeline.csv for a per-cycle 8-pick overlay")
    parser.add_argument("--out", type=Path,
                        default=PKG / "renders/video_perception_overlay.mp4")
    args = parser.parse_args(argv)
    metadata_path = args.source_run / "perception/grasp_metadata.json"
    backend = "sam3"
    if metadata_path.is_file():
        backend = json.loads(metadata_path.read_text()).get("segmentation_backend", "sam3")
    backend_label = "YOLOE-26" if backend == "yoloe26" else "SAM3"
    source_cycles = {}
    for cycle in json.loads((args.source_run / "sequence.json").read_text())["cycles"]:
        source_cycles[int(cycle["target"]["name"].split("_")[-1])] = cycle

    segments = []
    insets = {}
    total = len(source_cycles)
    if args.stage_timeline is not None:
        rows = list(csv.DictReader(args.stage_timeline.open()))
        per_cycle = {}
        for row in rows:
            cycle_index = int(row["cycle"])
            if cycle_index < 0:
                continue
            record = per_cycle.setdefault(cycle_index, dict(
                parcel=int(row["parcel"]),
                start=float(row["start_s"]), end=float(row["end_s"])))
            record["start"] = min(record["start"], float(row["start_s"]))
            record["end"] = max(record["end"], float(row["end_s"]))
        for cycle_index in sorted(per_cycle):
            record = per_cycle[cycle_index]
            parcel = record["parcel"]
            cycle = dict(source_cycles[parcel])
            cycle["_source"] = str(args.source_run / "sequence.json")
            if parcel not in insets:
                found_cycle, mask, pose, masks, predicted, perception = load_target(
                    args.source_run, parcel)
                cycle = dict(found_cycle)
                cycle["_source"] = str(args.source_run / "sequence.json")
                insets[parcel] = make_inset(perception, mask, pose, masks,
                                            predicted, cycle, backend_label)
            segments.append(dict(cycle=cycle, start=record["start"],
                                 end=record["end"], parcel=parcel))
        if not segments:
            raise RuntimeError("empty stage timeline")
    else:
        cycle, mask, pose, masks, predicted, perception = load_target(
            args.source_run, args.parcel)
        cycle = dict(cycle)
        cycle["_source"] = str(args.source_run / "sequence.json")
        insets[args.parcel] = make_inset(perception, mask, pose, masks,
                                        predicted, cycle, backend_label)
        segments.append(dict(cycle=cycle, start=0.0, end=1e9, parcel=args.parcel))

    capture = cv2.VideoCapture(str(args.main_video))
    if not capture.isOpened():
        raise FileNotFoundError(args.main_video)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(args.out)
    frames = 0
    inset_x = width - list(insets.values())[0].shape[1] - 12
    inset_y = 12
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t = frames / fps
        segment = segments[0]
        for candidate in segments:
            if t >= candidate["start"]:
                segment = candidate
            else:
                break
        cycle = segment["cycle"]
        inset = insets[segment["parcel"]]
        frame = draw_banner(frame, segment["parcel"], cycle, total, backend_label)
        x0, y0 = inset_x, inset_y
        x1, y1 = x0 + inset.shape[1], y0 + inset.shape[0]
        frame[y0:y1, x0:x1] = inset
        writer.write(frame)
        frames += 1
    capture.release()
    writer.release()
    metadata = dict(video=str(args.out.resolve()), frames=frames, fps=fps,
                    main_video=str(args.main_video), source_run=str(args.source_run),
                    stage_timeline=str(args.stage_timeline),
                    segments=[dict(parcel=s["parcel"], start=s["start"], end=s["end"],
                                   cycle=int(s["cycle"]["cycle"])) for s in segments],
                    total=total)
    args.out.with_suffix(args.out.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
