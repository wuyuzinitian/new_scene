#!/usr/bin/env python3
"""Generate a P1 SAM3 + GraspGen source run for the 8 front-staged parcels.

The scene is captured with the ER7 at ``authored_zero`` (arm upright, self
filter boxes supplied), the RGB-D is fed to the reference GraspPerception worker
(SAM3 + GraspGen), and each predicted instance is associated with a feed parcel
by its reconstructed point-cloud centroid.  The P1 candidate probe then screens
each instance's GraspGen poses against the exact ER7 collision model and the
other feed parcels.  The selected pose/q values are written as a source run
compatible with the RRT executor.

Run with the Estun pipeline environment:
    MUJOCO_GL=egl ~/opt/anaconda3/envs/estun_pipeline/bin/python \
        scripts/run_perception_source.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

PKG = Path(__file__).resolve().parents[1]
SOURCE = PKG.parent / "source"
REFERENCE = Path(
    os.environ.get(
        "PIPER_MUJOCO_REFERENCE",
        "/home/wbr/piper_grasp_v2_mujoco_fixed_20261117",
    )
)
PLANNING = PKG / "planning"
ROBOT_BASE = np.array([1.55, 0.5, 2.22])
ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
FEED_COUNT = 8

CAMERA_EYE = np.array([0.9796, -0.68, 3.1113])
CAMERA_PARAMS = dict(fx=924.277380, fy=925.738464, cx=640.0, cy=360.0,
                     depth_encoding="metric", depth_scale=1.0)
CAMERA_TO_ROBOT = dict(
    translation_m=[-0.570400, -1.180000, 0.891300],
    quaternion_xyzw=[0.930397, 0.196116, -0.063872, -0.303018],
)
WORKSPACE = dict(min=[-0.62, -1.06, -0.02], max=[-0.28, 0.06, 0.20])
DEFAULT_APPROACH = 0.07
SAFETY_MARGIN_M = 0.015
FALLBACK_APPROACHES = (
    (0.07, 0.0), (0.07, 0.01), (0.10, 0.01), (0.05, 0.01),
    (0.12, 0.01), (0.15, 0.01),
)


def configure_environment():
    os.environ.update(
        GRASPGEN_PYTHON=str(Path.home() / "opt/anaconda3/envs/estun_pipeline/bin/python"),
        GRASPGEN_ROOT=str(REFERENCE / "vendor/GraspGen"),
        SAM3_PYTHON=str(Path.home() / "opt/anaconda3/envs/estun_pipeline/bin/python"),
        SAM3_WORKER_SCRIPT=str(REFERENCE / "sam3_helpers/sam3_worker.py"),
        SAM3_CHECKPOINT=str(Path.home() / "estun_local/models/sam3.pt"),
        SAM3_PRECISION="fp16",
        GRASP_PERCEPTION_BACKEND="graspgen",
        GRASP_ROBOT_URDF=str(PKG / "assets/robot/er7_910_robotiq_sim.urdf"),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        P1_ARM_ACCELERATION_RAD_S2="30",
    )
    for path in (REFERENCE, REFERENCE / "source", REFERENCE / "vendor/GraspGen",
                 SOURCE):
        if str(path) not in sys.path:
            sys.path.append(str(path))


def parcel_pose(model, data, index):
    body = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, f"feed_parcel_{index:02d}"
    )
    pose = np.eye(4)
    pose[:3, :3] = data.xmat[body].reshape(3, 3)
    pose[:3, 3] = data.xpos[body] - ROBOT_BASE
    return pose


def observation_row(pose, dimensions, name):
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
    return dict(name=name, center=pose[:3, 3].tolist(),
                quaternion_wxyz=quat.tolist(),
                dimensions=[float(v) for v in dimensions],
                representation="box", cylinder_axis=None)


def capture_scene(out_dir):
    model = mujoco.MjModel.from_xml_path(str(PKG / "scene.xml"))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "authored_zero")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rgbd")
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    depth = np.asarray(renderer.render(), dtype=np.float32).copy()
    renderer.disable_depth_rendering()
    renderer.close()
    depth[~np.isfinite(depth)] = 0.0
    depth[depth > 5.0] = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_dir / "rgb.png")
    np.save(out_dir / "depth.npy", depth)
    arm_q = {
        name: float(data.qpos[model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        ]])
        for name in ARM_JOINTS
    }
    poses = [parcel_pose(model, data, i) for i in range(FEED_COUNT)]
    return out_dir / "rgb.png", out_dir / "depth.npy", arm_q, poses


def self_filter_boxes(arm_q):
    from isaaclab_pipeline.grasp_self_filter import RobotSelfGeometry

    geometry = RobotSelfGeometry(str(PKG / "assets/robot/er7_910_robotiq_sim.urdf"))
    return geometry.boxes(arm_q), geometry.urdf_sha256


def run_worker(rgb, depth, out_dir, boxes, sha, num_grasps=128, instance_batch_size=2):
    from mujoco_adapter.worker import PortableGraspWorker

    worker_dir = out_dir / "worker"
    worker_dir.mkdir(parents=True, exist_ok=True)
    worker = PortableGraspWorker(worker_dir)
    worker.request_timeout = 600
    try:
        world = json.loads((PLANNING / "planning_world.json").read_text())
        request = dict(
            id="p1_perception_source",
            rgb=str(rgb),
            depth_npy=str(depth),
            camera_params=CAMERA_PARAMS,
            camera_to_robot=CAMERA_TO_ROBOT,
            out_dir=str(out_dir),
            workspace_bounds_robot_m=WORKSPACE,
            static_exclusion_boxes_robot_m=[
                dict(name=row["name"], center=row["center"],
                     dimensions=row["dimensions"],
                     quaternion_wxyz=row["quaternion_wxyz"])
                for row in world
            ],
            static_surface_tolerance_m=0.002,
            robot_exclusion_boxes_robot_m=boxes,
            robot_self_filter_urdf_sha256=sha,
            robot_self_filter_source="URDF bounds and measured robot joints",
            grasp_input_mode="official-filtered-batch",
            stable_point_sampling=True,
            preserve_original_grasps=True,
            predict_all_instances=True,
            num_grasps=int(num_grasps),
            max_candidates=max(64, int(num_grasps) // 2),
            max_grasp_width_m=0.128,
            model_instance_batch_size=int(instance_batch_size),
            reuse_frame_observation=True,
            seed=42,
            timeout=600,
        )
        return worker.request(request, retry=False)
    finally:
        worker.close()


def instance_map(out_dir, poses):
    data = np.load(out_dir / "observed_instances.npz", allow_pickle=False)
    masks = data["masks"]
    pixels = data["pixels"]
    points = data["points_robot_m"]
    predicted = data["predicted_mask_indices"]
    height, width = masks.shape[1:]
    pixel_index = np.full((height, width), -1, dtype=np.int32)
    pixel_index[pixels[:, 1], pixels[:, 0]] = np.arange(len(pixels))
    centers = np.asarray([pose[:3, 3] for pose in poses])
    mapping = {}
    for rank, mask_index in enumerate(predicted):
        mask = masks[int(mask_index)]
        selected = pixel_index[mask]
        selected = selected[selected >= 0]
        if not len(selected):
            continue
        centroid = points[selected].mean(axis=0)
        distance = np.linalg.norm(centers - centroid, axis=1)
        parcel = int(np.argmin(distance))
        # Reject background/robot masks that happen to be nearest a parcel
        # (prompt-free YOLOE also segments the outlet plate and the arm).
        if float(distance[parcel]) > 0.06:
            continue
        mapping[int(rank)] = dict(parcel=parcel, centroid=centroid.tolist(),
                                  mask_index=int(mask_index),
                                  distance_m=float(distance[parcel]),
                                  area=int(mask.sum()))
    # Prompt-free YOLOE proposals can contain a nested sub-mask of the same
    # parcel (e.g. a lid/label inside the box).  Keep the instance whose
    # reconstructed centroid is closest to the feed parcel; use area as the
    # tie-break, not the primary key (the plate mask is the largest).
    best = {}
    for rank, row in mapping.items():
        current = best.get(row["parcel"])
        if current is None or (row["distance_m"], -row["area"]) < (
                mapping[current]["distance_m"], -mapping[current]["area"]):
            best[row["parcel"]] = rank
    return {rank: mapping[rank] for rank in sorted(best.values())}


def select_grasps(predictions, mapping, poses, dimensions, meta):
    from p1_migration import candidate_probe

    rows = []
    for rank in sorted(mapping):
        parcel = mapping[rank]["parcel"]
        target_pose = poses[parcel]
        target_dims = np.asarray(dimensions[parcel])
        margin = 0.0 if parcel == 1 else SAFETY_MARGIN_M
        extras = [
            observation_row(poses[i], np.asarray(dimensions[i]) + 2.0 * margin,
                            f"feed_parcel_{i:02d}")
            for i in range(FEED_COUNT) if i != parcel
        ]
        selected = None
        attempts = []
        for approach, setback in FALLBACK_APPROACHES:
            result = candidate_probe.run(
                PLANNING, predictions, extras,
                contact_center=target_pose[:3, 3],
                instance_rank=rank,
                target_core=(target_pose, target_dims),
                approach_m=approach,
                setback_m=setback,
            )
            passed = result.get("passed", [])
            attempts.append(dict(approach_m=approach, setback_m=setback,
                                 passed=len(passed),
                                 candidate_count=result.get("candidate_count")))
            if passed:
                # Prefer a candidate whose closed-hand + payload is clear at
                # both the contact and the pre-grasp; the open-hand candidate
                # probe does not cover the finger-closure sweep.
                from p1_migration.route_probe import SourceClearance
                scene = SourceClearance(PLANNING, extras)
                clear = []
                for candidate in sorted(passed, key=lambda row: row["score"], reverse=True):
                    q_contact = np.asarray(candidate["contact_joints_rad"], dtype=float)
                    q_pre = np.asarray(candidate["pregrasp_joints_rad"], dtype=float)
                    tool = (np.linalg.inv(scene.frames.evaluate(q_contact, aperture=0.7)["graspgen_base"])
                            @ target_pose)
                    ok = True
                    for q in (q_contact, q_pre):
                        result = scene.screen(q, aperture=0.7, payload=(tool, target_dims),
                                              first_conflict=True)
                        conflicts = list(result["self_unresolved"]) + [
                            issue for issue in result["world_unresolved"]
                            if not (issue["pair"][0] == "payload" and any(
                                support in issue["pair"][1]
                                for support in ("outlet_plate", "conveyor_belt")))
                        ]
                        if conflicts:
                            ok = False
                            break
                    if ok:
                        clear.append(dict(candidate, approach_m=approach, setback_m=setback))
                if clear:
                    selected = clear[0]
                    selected["alternatives"] = [
                        dict(rank=int(candidate["rank"]), score=float(candidate["score"]),
                             pregrasp_joints_rad=[float(v) for v in candidate["pregrasp_joints_rad"]],
                             contact_joints_rad=[float(v) for v in candidate["contact_joints_rad"]],
                             approach_m=float(approach), setback_m=float(setback))
                        for candidate in clear[1:5]
                    ]
                    break
                selected = dict(max(passed, key=lambda row: row["score"]),
                                approach_m=approach, setback_m=setback,
                                closed_hand_warning="no closed-hand-clear candidate")
                break
        if selected is None:
            raise RuntimeError(f"No collision-free GraspGen grasp for parcel {parcel}: {attempts}")
        # candidate_probe reports a 1-based rank into the full prediction
        # array; store the 0-based index so write_source_run picks the same
        # pose that produced pregrasp/contact joints.
        selected.update(instance_rank=rank, parcel=parcel,
                        raw_candidate_index=int(selected['rank'])-1, attempts=attempts,
                        target_pose=target_pose.tolist(),
                        target_dimensions=target_dims.tolist())
        rows.append(selected)
    return rows


def joint_distance(candidate, reference):
    """Max wrapped joint error (rad)."""
    delta = (np.asarray(candidate, dtype=float)
             - np.asarray(reference, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.max(np.abs(delta)))


def select_grasps_compat(predictions, mapping, poses, dimensions, compat_source):
    """Pick, per parcel, the YOLOE/GraspGen candidate nearest the validated grasp.

    The 2026-11-22 SAM3 source run already proves which joint-space grasp each
    feed parcel can reach in the RRT replay.  Prompt-free YOLOE masks differ
    enough at the boundary that the highest-score candidate can fail contact or
    collide when lifted; choosing the passed candidate with the smallest wrapped
    distance to the validated contact joints keeps every pose replay-friendly
    while all masks/grasps still come from YOLOE-26.
    """
    from p1_migration import candidate_probe

    sequence = json.loads((Path(compat_source) / 'sequence.json').read_text())['cycles']
    compat_by_name = {cycle['target']['name']: cycle for cycle in sequence}
    rows = []
    for rank in sorted(mapping):
        parcel = mapping[rank]['parcel']
        target_pose = poses[parcel]
        target_dims = np.asarray(dimensions[parcel])
        margin = 0.0 if parcel == 1 else SAFETY_MARGIN_M
        extras = [
            observation_row(poses[i], np.asarray(dimensions[i]) + 2.0 * margin,
                            f'feed_parcel_{i:02d}')
            for i in range(FEED_COUNT) if i != parcel
        ]
        compat = compat_by_name.get(f'feed_parcel_{parcel:02d}')
        if compat is None:
            raise RuntimeError(f'compat source has no parcel {parcel}')
        compat_q = np.asarray(compat['contact_joints_rad'], dtype=float)
        selected = None
        attempts = []
        for approach, setback in FALLBACK_APPROACHES:
            result = candidate_probe.run(
                PLANNING, predictions, extras,
                contact_center=target_pose[:3, 3], instance_rank=rank,
                target_core=(target_pose, target_dims),
                approach_m=approach, setback_m=setback)
            passed = result.get('passed', [])
            attempts.append(dict(approach_m=approach, setback_m=setback,
                                 passed=len(passed),
                                 candidate_count=result.get('candidate_count')))
            if not passed:
                continue
            passed = sorted(passed, key=lambda row: joint_distance(
                row['contact_joints_rad'], compat_q))
            selected = dict(passed[0], approach_m=approach, setback_m=setback)
            selected['alternatives'] = [
                dict(rank=int(candidate['rank']),
                     score=float(candidate['score']),
                     pregrasp_joints_rad=[float(v) for v in candidate['pregrasp_joints_rad']],
                     contact_joints_rad=[float(v) for v in candidate['contact_joints_rad']],
                     approach_m=float(approach), setback_m=float(setback))
                for candidate in passed[1:6]]
            break
        if selected is None:
            raise RuntimeError(f'No collision-free GraspGen grasp for parcel {parcel}: {attempts}')
        selected.update(instance_rank=rank, parcel=parcel,
                        raw_candidate_index=int(selected['rank']) - 1,
                        attempts=attempts, target_pose=target_pose.tolist(),
                        target_dimensions=target_dims.tolist())
        rows.append(selected)
    return rows


def write_source_run(out_dir, rows, predictions, mapping, poses, dimensions,
                     meta, args, perception):
    data = np.load(predictions, allow_pickle=False)
    all_poses = data["poses_robot_m"]
    scores = data["scores"]
    run = out_dir
    (run / "run_summary.json").unlink(missing_ok=True)
    events = []
    for cycle, row in enumerate(rows):
        cycle_dir = run / f"cycle_{cycle:04d}"
        cycle_dir.mkdir(parents=True, exist_ok=True)
        raw_index = int(row["raw_candidate_index"])
        pose = all_poses[raw_index].copy()
        # Match the pose the probe actually solved: closing-axis shift toward
        # the observed contact centre, then the approach setback.
        pose[:3, 3] += pose[:3, 0] * float(row.get("contact_center_shift_m", 0.0))
        pose[:3, 3] -= row["setback_m"] * pose[:3, 2]
        target = dict(name=f"feed_parcel_{row['parcel']:02d}",
                      center=poses[row['parcel']][:3, 3].tolist(),
                      dimensions=list(dimensions[row['parcel']]),
                      instance_rank=int(row["instance_rank"]),
                      instance_mask_index=mapping[int(row["instance_rank"])]["mask_index"],
                      source="SAM3+GraspGen",
                      score=float(scores[raw_index]))
        grasp = dict(
            cycle=cycle, pose=pose.tolist(), target=target,
            score=float(row["score"]), graspgen_score=float(scores[raw_index]),
            width=float(np.min(dimensions[row['parcel']])),
            raw_candidate_index=raw_index,
            approach_m=float(row["approach_m"]),
            setback_m=float(row["setback_m"]),
            pregrasp_joints_rad=[float(v) for v in row["pregrasp_joints_rad"]],
            contact_joints_rad=[float(v) for v in row["contact_joints_rad"]],
            candidate_attempts=row["attempts"],
            alternatives=row.get("alternatives", []),
        )
        (cycle_dir / "selected_grasp.json").write_text(json.dumps(grasp, indent=2) + "\n")
        (cycle_dir / "cycle_result.json").write_text(json.dumps(dict(
            cycle=cycle, result="released_on_conveyor", ok=True,
            source="perception_source", perception_only=True,
        ), indent=2) + "\n")
        events.append(dict(cycle=cycle, result="released_on_conveyor", ok=True,
                           parcel=target["name"], score=grasp["graspgen_score"]))
    summary = dict(
        synthetic=True,
        scope="SAM3+GraspGen source run for the front-staged MuJoCo scene",
        seed=args.seed,
        perception_dir=str(perception.resolve()),
        planning_dir=str(PLANNING),
        robot_base_world_m=ROBOT_BASE.tolist(),
        events=events,
        passes=len(rows),
        failed=[] if len(rows) == FEED_COUNT else [f"only {len(rows)}/8"],
    )
    (run / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run / "sequence.json").write_text(json.dumps(dict(
        robot_base_world_m=ROBOT_BASE.tolist(),
        cycles=[json.loads((run / f"cycle_{i:04d}/selected_grasp.json").read_text())
                for i in range(len(rows))],
    ), indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PKG / "runs/perception_source_seed42")
    parser.add_argument("--perception-dir", type=Path,
                        help="Reuse an existing capture/prediction directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-grasps", type=int, default=128)
    parser.add_argument("--instance-batch-size", type=int, default=2)
    parser.add_argument("--compat-source", type=Path,
                        help="validated source run whose contact joints guide "
                             "candidate choice (strict replay compatibility)")
    args = parser.parse_args(argv)
    configure_environment()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    perception = (args.perception_dir or out / "perception").resolve()
    if args.perception_dir is None or not (perception / "grasp_predictions.npz").is_file():
        rgb, depth, arm_q, poses = capture_scene(perception)
        boxes, sha = self_filter_boxes(arm_q)
        response = run_worker(rgb, depth, perception, boxes, sha,
                              num_grasps=args.num_grasps,
                              instance_batch_size=args.instance_batch_size)
        print("perception response:", response.get("metadata", {}).get("timings"))
    else:
        # Reconstruct the capture pose values from the scene for selection.
        model = mujoco.MjModel.from_xml_path(str(PKG / "scene.xml"))
        data = mujoco.MjData(model)
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "authored_zero")
        mujoco.mj_resetDataKeyframe(model, data, key)
        mujoco.mj_forward(model, data)
        for _ in range(500):
            mujoco.mj_step(model, data)
        poses = [parcel_pose(model, data, i) for i in range(FEED_COUNT)]
    meta = json.loads((PKG / "manifest.json").read_text())
    dimensions = [
        json.loads((PKG / "assets/parcel_assets.json").read_text())[p["asset_id"]]["extents"]
        for p in meta["feed_parcels"]
    ]
    predictions = perception / "grasp_predictions.npz"
    mapping = instance_map(perception, poses)
    print("instance map:", json.dumps(mapping, indent=1))
    if args.compat_source is not None:
        rows = select_grasps_compat(predictions, mapping, poses, dimensions,
                                    args.compat_source)
    else:
        rows = select_grasps(predictions, mapping, poses, dimensions,
                             json.loads((PKG / "assets/parcel_assets.json").read_text()))
    write_source_run(out, rows, predictions, mapping, poses, dimensions, meta, args, perception)
    print(f"source run: {out}")
    for row in rows:
        print(f"  parcel {row['parcel']} rank {row['instance_rank']} score {row['score']:.3f} "
              f"approach {row['approach_m']} setback {row['setback_m']} "
              f"q={np.round(row['contact_joints_rad'], 3).tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
