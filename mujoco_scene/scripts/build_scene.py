#!/usr/bin/env python3
"""Build a physics-interactive MuJoCo scene for the P1 ER7 parcel sorter.

The source scene lives in ``new_scene`` (IsaacLab delivery):
  * geometry: source/Collected_all.zip -> Collected_all/usd conveyor module
    (authored as boxes/cylinders; exact world transforms in
    assets/scene_layout.json)
  * robot: source/p1.zip ER7 URDF + the plus90 Robotiq 2F-140 tool in
    source/robot_assets, assembled exactly like p1_migration/task_assets.py
  * parcels: source/data_new/merged_assets/OBJ with metadata from
    cache/test_parcel_cache

The generated scene is self-contained; all meshes are copied under assets/.
Run with the MuJoCo environment:

    ~/mujoco_env/bin/python scripts/build_scene.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
SOURCE = PKG.parent / "source"
ASSETS = PKG / "assets"
ROBOT_DIR = ASSETS / "robot"
PARCEL_DIR = ASSETS / "parcels"
LAYOUT = json.loads((ASSETS / "scene_layout.json").read_text())
PARCEL_META = json.loads((ASSETS / "parcel_assets.json").read_text())

ARM_ARCHIVE = SOURCE / "p1.zip"
ARM_URDF_MEMBER = "p1/ER7_910_URDF/er7_910_description/er7_910.urdf"
ARM_MEMBER_PREFIX = "p1/ER7_910_URDF/er7_910_description/"
TOOL_URDF = SOURCE / "robot_assets/tool_yaw_variants/plus90/piper_robotiq_2f140.urdf"

# The ER7 visual STLs in p1.zip are a multi-shell triangle soup that renders as
# black/white facets in MuJoCo.  The reference MuJoCo package carries clean
# Estun visual meshes (converted from the official DAE); reuse those and map
# them into the P1 geometric URDF link frames.
ESTUN_SOURCE = Path(
    os.environ.get(
        "PIPER_MUJOCO_ESTUN",
        "/home/wbr/piper_grasp_v2_mujoco_fixed_20261117/source/robot_assets_estun",
    )
)
ESTUN_VISUAL_NAMES = {"base_link": "base_link", **{f"link_{i}": f"link{i}" for i in range(1, 7)}}

ROBOT_BASE = (1.55, 0.5, 2.22)
ADAPTER_OFFSET_M = 0.008
ADAPTER_SEAT_M = 0.0064
ADAPTER_SEAT_RADIUS_M = 0.018

ARM_JOINTS = tuple(f"joint_{i}" for i in range(1, 7))
ARM_GAINS = dict(
    kp=(8000.0, 8000.0, 6000.0, 3000.0, 2000.0, 2000.0),
    kd=(350.0, 350.0, 250.0, 120.0, 80.0, 80.0),
    # Estun reference hardware effort limits (piper_grasp_v2_mujoco_fixed
    # estun/build_scene.py ARM_FORCE); the P1 URDF's 100 Nm cannot track the
    # ESTUN_MAX_SPEED velocity-only trajectories.
    force=(500.0, 450.0, 200.0, 50.0, 50.0, 50.0),
)
FINGER_GAINS = dict(joint="rq_finger_joint", kp=40.0, kd=1.0, force=25.0)
FINGER_RANGE = (0.0, 0.7)
READY_JOINTS = (-2.418, 0.767, -0.308, 0.037, 1.150, -0.863)

FEED_PARCEL_IDS = ("32", "91", "20", "25", "31", "32", "25", "91")
FEED_CAMERA_TARGET = (0.6796, 0.0, 2.0913)      # feed_center + axis_x * 1.30
FEED_CAMERA_EYE = (0.9796, -0.68, 3.1113)       # target + (.30, -.68, 1.02)
D435_FY = 925.738464
D435_HEIGHT = 720
FEED_FOVY = math.degrees(2.0 * math.atan(D435_HEIGHT / 2.0 / D435_FY))
OVERVIEW_EYE = (3.9, -4.3, 5.0)
OVERVIEW_TARGET = (0.7, 0.05, 1.8)
OVERVIEW_FOVY = 50.0
ISAAC_OVERVIEW_EYE = (4.5, -5.3, 4.0)
ISAAC_OVERVIEW_TARGET = (0.65, 0.0, 1.5)
FEED_CAMERA_HIGH = (1.10, -2.20, 4.30)
FEED_TARGET_HIGH = (0.55, 0.15, 2.05)
VIDEO_CAMERA_EYE = (4.60, -5.20, 5.70)
VIDEO_CAMERA_TARGET = (1.65, 0.00, 2.15)
VIDEO_CAMERA_FOVY = 55.0

# Placement conveyor: lengthened for the continuous one-parcel-per-frame run.
PLACEMENT_BELT_LENGTH_M = 6.4
PLACEMENT_FRAME_RAIL_LENGTH_M = 6.5
PLACEMENT_FRAME_PLATE_LENGTH_M = 6.3
PLACEMENT_FRAME_BRACE_LENGTH_M = 6.2
PLACEMENT_ZONE_LENGTH_M = 0.30
PLACEMENT_ZONE_PITCH_M = 0.33
PLACEMENT_ZONE_COUNT = 18
PLACEMENT_ROLLER_Y_M = 3.2

MATERIAL_COLORS = {
    "material_black_rubber_belt": (0.055, 0.055, 0.05),
    "material_black_steel_plate": (0.09, 0.09, 0.10),
    "material_kraft_cardboard": (0.62, 0.47, 0.30),
    "material_orange_painted_steel": (0.847, 0.325, 0.098),
    "material_packing_tape": (0.78, 0.66, 0.46),
    "material_roller_steel": (0.47, 0.48, 0.50),
    "material_safety_yellow": (0.93, 0.70, 0.05),
}
EXTRA_MATERIALS = {
    "material_pedestal": (0.30, 0.31, 0.33),
    "material_arm": (0.80, 0.82, 0.85),
    "material_hand": (0.12, 0.12, 0.13),
    "material_pad": (0.05, 0.05, 0.05),
    "material_floor": (0.52, 0.53, 0.55),
}


# ---------------------------------------------------------------- utilities
def values(seq) -> str:
    return " ".join(f"{float(v):.15g}" for v in seq)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def qrot(q, v):
    w, x, y, z = q
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]


def qnormalize(q):
    norm = math.sqrt(sum(v * v for v in q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Invalid quaternion {q}")
    return [v / norm for v in q]


def rpy_to_quat(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def urdf_frames(urdf_path):
    """Zero-configuration link poses for a fixed serial URDF (relative to root)."""
    root = ET.parse(urdf_path).getroot()
    by_parent = {}
    child_names = set()
    for joint in root.findall("joint"):
        by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
        child_names.add(joint.find("child").get("link"))
    root_name, = [link.get("name") for link in root.findall("link")
                  if link.get("name") not in child_names]
    poses = {root_name: np.eye(4)}

    def visit(link_name):
        for joint in by_parent.get(link_name, []):
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = rpy_matrix(
                    np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                )
            poses[joint.find("child").get("link")] = poses[link_name] @ transform
            visit(joint.find("child").get("link"))

    visit(root_name)
    return poses


def camera_xyaxes(eye, target):
    f = np.asarray(target, dtype=float) - np.asarray(eye, dtype=float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(f @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return values(np.concatenate([r, u]))


def add_mesh_asset(asset, mesh_dir: Path, path: Path, scale=(1.0, 1.0, 1.0), name=None):
    import hashlib

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
    key = name or f"mesh_{path.stem}_{digest}"
    existing = {m.get("name") for m in asset.findall("mesh")}
    if key in existing:
        return key
    ET.SubElement(
        asset,
        "mesh",
        name=key,
        file=str(path.relative_to(mesh_dir)),
        scale=values(scale),
    )
    return key


def add_scene_material(asset, name: str):
    if any(m.get("name") == name for m in asset.findall("material")):
        return name
    rgba = MATERIAL_COLORS.get(name) or EXTRA_MATERIALS.get(name)
    if rgba is None:
        raise KeyError(f"No color for material {name}")
    ET.SubElement(asset, "material", name=name, rgba=values([*rgba, 1.0]))
    return name


# ------------------------------------------------------------- asset staging
def stage_assets():
    """Copy/convert robot and parcel meshes into assets/ (idempotent)."""
    robot_meshes = ROBOT_DIR / "meshes"
    for sub in ("er7/visual", "er7/collision", "robotiq/visual", "robotiq/collision"):
        (robot_meshes / sub).mkdir(parents=True, exist_ok=True)
    PARCEL_DIR.mkdir(parents=True, exist_ok=True)

    import trimesh

    vendor = ROBOT_DIR / "estun_visual"
    vendor.mkdir(parents=True, exist_ok=True)
    vendor_urdf = vendor / "estun_robotiq_2f140.urdf"
    if not vendor_urdf.is_file():
        source_urdf = ESTUN_SOURCE / "estun_robotiq_2f140.urdf"
        if not source_urdf.is_file():
            raise FileNotFoundError(
                f"Missing Estun visual reference (set PIPER_MUJOCO_ESTUN): {source_urdf}"
            )
        shutil.copyfile(source_urdf, vendor_urdf)
    for p1_name, est_name in ESTUN_VISUAL_NAMES.items():
        target = vendor / f"{est_name}.obj"
        if target.is_file():
            continue
        source = ESTUN_SOURCE / "meshes/visual_obj" / f"{est_name}.obj"
        if not source.is_file():
            raise FileNotFoundError(
                f"Missing Estun visual mesh (set PIPER_MUJOCO_ESTUN): {source}"
            )
        shutil.copyfile(source, target)

    with tempfile.TemporaryDirectory(prefix="p1_robot_") as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(ARM_ARCHIVE) as archive:
            archive.extractall(tmp)
            arm_urdf_path = tmp / ARM_URDF_MEMBER
            arm_root = arm_urdf_path.parent
            arm = ET.parse(arm_urdf_path).getroot()

            p1_frames = urdf_frames(arm_urdf_path)
            estun_frames = urdf_frames(vendor_urdf)
            base_map = np.linalg.inv(p1_frames["base_link"]) @ estun_frames["base_link"]
            for link in arm.findall("link"):
                link_name = link.get("name")
                if link_name not in ESTUN_VISUAL_NAMES:
                    continue
                est_name = ESTUN_VISUAL_NAMES[link_name]
                if link_name not in p1_frames or est_name not in estun_frames:
                    raise ValueError(f"Missing link frame for {link_name}/{est_name}")
                mapping = (
                    np.linalg.inv(p1_frames[link_name])
                    @ base_map
                    @ estun_frames[est_name]
                )
                source_mesh = trimesh.load(
                    vendor / f"{est_name}.obj", force="mesh", process=False
                )
                mapped = trimesh.Trimesh(
                    vertices=trimesh.transform_points(source_mesh.vertices, mapping),
                    faces=source_mesh.faces,
                    process=False,
                )
                target = robot_meshes / "er7/visual" / f"{link_name}.stl"
                mapped.export(target)
                for visual in link.findall("visual"):
                    mesh = visual.find("geometry/mesh")
                    if mesh is not None:
                        mesh.set("filename", f"meshes/er7/visual/{link_name}.stl")

            for mesh in arm.iter("mesh"):
                rel = Path(mesh.get("filename"))
                if "visual" in rel.parts:
                    continue
                src = arm_root / rel
                target = robot_meshes / "er7/collision" / rel.name
                target.write_bytes(src.read_bytes())
                mesh.set("filename", f"meshes/er7/collision/{rel.name}")

        tool_root = ET.parse(TOOL_URDF).getroot()
        for mesh in tool_root.iter("mesh"):
            rel = Path(mesh.get("filename"))
            src = (TOOL_URDF.parent / rel).resolve()
            if src.name == "adapter_m.stl":
                target = robot_meshes / "adapter_m.stl"
                new_name = "meshes/adapter_m.stl"
            elif "robotiq_description" in str(rel):
                kind = "visual" if "visual" in rel.parts else "collision"
                target = robot_meshes / "robotiq" / kind / src.name
                new_name = f"meshes/robotiq/{kind}/{src.name}"
            else:
                continue  # piper arm meshes are not part of the grafted tool
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file() or target.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, target)
            mesh.set("filename", new_name)

        assembly = build_assembly(arm, tool_root)
        robot_urdf = ROBOT_DIR / "er7_910_robotiq_sim.urdf"
        ET.indent(assembly)
        ET.ElementTree(assembly).write(
            robot_urdf, encoding="utf-8", xml_declaration=True
        )
        print(
            f"[assets] robot URDF: {robot_urdf.relative_to(PKG)} "
            f"(ER7 visuals from Estun reference)"
        )

    for asset_id, meta in PARCEL_META.items():
        out = PARCEL_DIR / asset_id
        out.mkdir(parents=True, exist_ok=True)
        for key in ("obj", "tex"):
            src = Path(meta[key])
            target = out / src.name
            if not target.is_file() or target.stat().st_size != src.stat().st_size:
                shutil.copyfile(src, target)
    print(f"[assets] parcels: {', '.join(sorted(PARCEL_META))}")
    return robot_urdf


def build_assembly(arm, tool):
    """Graft the plus90 Robotiq subtree onto the ER7 flange (P1 semantics)."""
    arm = deepcopy(arm)
    arm.set("name", "er7_910_robotiq_2f140_simulation")
    joints, links = [], {"adapter_link"}
    pending = list(tool.findall("joint"))
    while True:
        ready = [j for j in pending if j.find("parent").get("link") in links]
        if not ready:
            break
        for joint in ready:
            links.add(joint.find("child").get("link"))
            joints.append(deepcopy(joint))
            pending.remove(joint)
    # The tool file also carries the stale Piper arm chain and piper_mount_joint;
    # only the adapter_link subtree is grafted. adapter_fixed is re-parented below.
    pending = [j for j in pending if j.get("name") != "adapter_fixed"]
    if any(j.find("child").get("link") in links for j in pending):
        raise ValueError("Tool subtree graft did not converge")

    adapter = deepcopy(tool.find("joint[@name='adapter_fixed']"))
    adapter.find("parent").set("link", "flange")
    origin = adapter.find("origin")
    if origin is None:
        origin = ET.SubElement(adapter, "origin")
    origin.set("xyz", f"0 0 {ADAPTER_OFFSET_M}")
    origin.set("rpy", "0 0 0")

    arm.extend(deepcopy(link) for link in tool.findall("link") if link.get("name") in links)
    plate = arm.find("link[@name='adapter_link']")
    length = ADAPTER_OFFSET_M - ADAPTER_SEAT_M
    for role in ("visual", "collision"):
        seat = ET.SubElement(plate, role, name="er7_flange_seat")
        ET.SubElement(seat, "origin", xyz=f"0 0 {-length / 2}", rpy="0 0 0")
        ET.SubElement(
            ET.SubElement(seat, "geometry"),
            "cylinder",
            radius=str(ADAPTER_SEAT_RADIUS_M),
            length=str(length),
        )
    arm.append(adapter)
    arm.extend(joints)
    for mesh in arm.iter("mesh"):
        name = mesh.get("filename", "")
        if not name.startswith("meshes/"):
            raise ValueError(f"Unstaged mesh path: {name}")
    return arm


# ------------------------------------------------------------------- scene
def group_geom_world(group_name, record):
    group = LAYOUT["groups"][group_name]
    parent = record["local_parent"]
    local = record["local"]
    parent_pos = [
        parent["pos"][i] + qrot(parent["quat"], local["pos"])[i] for i in range(3)
    ]
    pos = [group["pos"][i] + qrot(group["quat"], parent_pos)[i] for i in range(3)]
    quat = qnormalize(qmul(group["quat"], qmul(parent["quat"], local["quat"])))
    scale = [
        group["scale"][i] * parent["scale"][i] * local["scale"][i]
        for i in range(3)
    ]
    return pos, quat, scale


def check_visual_collider_pairs():
    visuals = {(v["group"], v["mesh"]): v for v in LAYOUT["visuals"]}
    colliders = {(v["group"], v["mesh"]): v for v in LAYOUT["colliders"]}
    if visuals.keys() != colliders.keys():
        raise ValueError("Visual/collider prim sets differ")
    for key, visual in visuals.items():
        collider = colliders[key]
        for field in ("local", "local_parent"):
            for part in ("pos", "quat", "scale"):
                if not np.allclose(visual[field][part], collider[field][part], atol=1e-9):
                    raise ValueError(f"Visual/collider mismatch at {key}:{field}:{part}")
        if visual.get("size") != collider.get("size"):
            raise ValueError(f"Visual/collider size mismatch at {key}")


def add_placement_zone_grid(world):
    """Visual-only orange frames for the continuous placement conveyor."""
    center_x = LAYOUT["groups"]["placement_belt"]["pos"][0]
    center_z = 2.225
    half_y = PLACEMENT_ZONE_LENGTH_M / 2.0
    for index in range(PLACEMENT_ZONE_COUNT):
        center_y = (index - (PLACEMENT_ZONE_COUNT - 1) / 2.0) * PLACEMENT_ZONE_PITCH_M
        bars = (
            ("mesh_0", [center_x - 0.244, center_y, center_z],
             [0.006, half_y, 0.025]),
            ("mesh_1", [center_x + 0.244, center_y, center_z],
             [0.006, half_y, 0.025]),
            ("mesh_2", [center_x, center_y - half_y + 0.006, center_z],
             [0.238, 0.006, 0.025]),
            ("mesh_3", [center_x, center_y + half_y - 0.006, center_z],
             [0.238, 0.006, 0.025]),
        )
        for mesh, pos, half in bars:
            ET.SubElement(
                world,
                "geom",
                name=f"placement_zone_{index:02d}_{mesh}",
                type="box",
                pos=values(pos),
                size=values(half),
                material="material_orange_painted_steel",
                contype="0",
                conaffinity="0",
            )


def add_static_scene(xml, asset, world):
    check_visual_collider_pairs()
    for name in MATERIAL_COLORS:
        add_scene_material(asset, name)
    for name in EXTRA_MATERIALS:
        add_scene_material(asset, name)

    # Rollers are decorative in this scene: the source USD has them as collision
    # prims, but the head roller intersects the authored feed layout at
    # belt-local x=1.40 (fixture.py), so keep them visual-only here.
    visual_only_groups = {
        "floor_marking",
        "roller_head",
        "roller_tail",
        "placement_roller_in",
        "placement_roller_out",
        "placement_zone_1",
        "placement_zone_2",
        "placement_zone_3",
    }
    # The two demo "already delivered" boxes are removed so the placement
    # belt starts empty for the moving-belt 8-parcel run.
    removed_groups = {"parcel_1", "parcel_2"}
    # The source's three 0.5 m zones are replaced by the procedural grid below.
    replaced_groups = {"placement_zone_1", "placement_zone_2", "placement_zone_3"}
    # Emitted geom lengths along the belt (local X under the +90 deg group yaw).
    length_overrides = {
        ("placement_belt", "mesh_0"): PLACEMENT_BELT_LENGTH_M,
        ("placement_frame", "mesh_0"): PLACEMENT_FRAME_RAIL_LENGTH_M,
        ("placement_frame", "mesh_1"): PLACEMENT_FRAME_RAIL_LENGTH_M,
        ("placement_frame", "mesh_2"): PLACEMENT_FRAME_PLATE_LENGTH_M,
        ("placement_frame", "mesh_13"): PLACEMENT_FRAME_BRACE_LENGTH_M,
        ("placement_frame", "mesh_14"): PLACEMENT_FRAME_BRACE_LENGTH_M,
    }
    for record in LAYOUT["visuals"]:
        group = record["group"]
        if group in removed_groups or group in replaced_groups:
            continue
        if (group, record["mesh"]) in length_overrides:
            record = deepcopy(record)
            record["local_parent"] = dict(record["local_parent"])
            record["local_parent"]["scale"] = list(record["local_parent"]["scale"])
            record["local_parent"]["scale"][0] = length_overrides[(group, record["mesh"])]
        pos, quat, scale = group_geom_world(group, record)
        if group in ("placement_roller_in", "placement_roller_out"):
            pos = [pos[0], math.copysign(PLACEMENT_ROLLER_Y_M, pos[1]), pos[2]]
        material = record["material"] or "material_black_steel_plate"
        if record["type"] == "Cube":
            half = np.asarray(scale) * float(record["size"]) / 2.0
            size = values(half)
        elif record["type"] == "Cylinder":
            radius = float(record["radius"]) * 0.5 * (scale[0] + scale[1])
            half_height = float(record["height"]) * scale[2] / 2.0
            size = values([radius, half_height])
        else:
            raise ValueError(f"Unsupported scene primitive: {record['type']}")
        attributes = dict(
            name=f"{group}_{record['mesh']}",
            type="cylinder" if record["type"] == "Cylinder" else "box",
            pos=values(pos),
            quat=values(quat),
            size=size,
            material=material,
        )
        if group == "conveyor_belt":
            attributes.update(
                friction="1.0 .005 .0001",
                condim="4",
                solref=".004 1",
                solimp=".95 .99 .001",
                priority="1",
                contype="1",
                conaffinity="3",
            )
        elif group in visual_only_groups:
            attributes.update(contype="0", conaffinity="0")
        else:
            attributes.update(
                friction=".8 .005 .0001",
                condim="4",
                solref=".004 1",
                solimp=".95 .99 .001",
                priority="1",
                contype="1",
                conaffinity="3",
            )
        ET.SubElement(world, "geom", **attributes)

    # Extra visual-only leg sets under the extended belt ends; the original
    # collidable legs stay where the source scene placed them.
    leg_meshes = {f"mesh_{index}" for index in range(3, 13)}
    for record in LAYOUT["visuals"]:
        if (record["group"] != "placement_frame"
                or record["mesh"] not in leg_meshes
                or record["type"] != "Cube"):
            continue
        pos, quat, scale = group_geom_world(record["group"], record)
        if abs(pos[1]) < 0.5:
            continue
        leg_y = math.copysign(PLACEMENT_ROLLER_Y_M - 0.3, pos[1])
        half = np.asarray(scale) * float(record["size"]) / 2.0
        ET.SubElement(
            world,
            "geom",
            name=f"placement_frame_ext_{'n' if leg_y < 0 else 'p'}_{record['mesh']}",
            type="box" if record["type"] == "Cube" else "cylinder",
            pos=values([pos[0], leg_y, pos[2]]),
            quat=values(quat),
            size=values(half),
            material=record["material"] or "material_black_steel_plate",
            contype="0",
            conaffinity="0",
        )

    add_placement_zone_grid(world)

    pedestal = LAYOUT["world"]["dizuo"]
    ET.SubElement(
        world,
        "geom",
        name="robot_pedestal",
        type="box",
        pos=values(pedestal["xform"]["pos"]),
        quat=values(pedestal["xform"]["quat"]),
        size=values(np.asarray(pedestal["xform"]["scale"]) * pedestal["size"] / 2.0),
        material="material_pedestal",
        friction=".8 .005 .0001",
        condim="4",
        solref=".004 1",
        solimp=".95 .99 .001",
        contype="1",
        conaffinity="3",
    )


def add_robot(xml, asset, world, mesh_dir):
    urdf_path = ROBOT_DIR / "er7_910_robotiq_sim.urdf"
    urdf = ET.parse(urdf_path).getroot()
    links = {link.get("name"): link for link in urdf.findall("link")}
    by_parent = {}
    child_names = set()
    for joint in urdf.findall("joint"):
        by_parent.setdefault(joint.find("parent").get("link"), []).append(joint)
        child_names.add(joint.find("child").get("link"))
    root_name, = set(links) - child_names
    if root_name != "base_link":
        raise ValueError(f"Unexpected robot root: {root_name}")

    equality = ET.SubElement(xml, "equality")
    actuator = ET.SubElement(xml, "actuator")
    mesh_cache = {}
    sites_added = set()

    def mesh_name(filename, scale=(1.0, 1.0, 1.0)):
        path = (urdf_path.parent / filename).resolve()
        key = (str(path), tuple(scale))
        if key not in mesh_cache:
            mesh_cache[key] = add_mesh_asset(asset, PKG, path, scale=scale)
        return mesh_cache[key]

    def add_sites(body, link_name):
        if link_name == "graspgen_base":
            ET.SubElement(body, "site", name="graspgen_base_site", size=".002", rgba="0 0 0 0")
        if link_name == "grasp_tcp":
            ET.SubElement(body, "site", name="grasp_tcp_site", size=".002", rgba="0 0 0 0")
        if link_name == "rq_left_inner_finger_pad":
            ET.SubElement(
                body, "site", name="left_pad_site", size=".003", rgba=".9 .1 .1 .8"
            )
        if link_name == "rq_right_inner_finger_pad":
            ET.SubElement(
                body, "site", name="right_pad_site", size=".003", rgba=".1 .1 .9 .8"
            )
        sites_added.add(link_name)

    def add_link(body, name):
        link = links[name]
        inertial = link.find("inertial")
        if inertial is not None:
            tensor = inertial.find("inertia")
            a = {key: float(value) for key, value in tensor.attrib.items()}
            inertia = np.array(
                [
                    [a["ixx"], a["ixy"], a["ixz"]],
                    [a["ixy"], a["iyy"], a["iyz"]],
                    [a["ixz"], a["iyz"], a["izz"]],
                ]
            )
            origin_node = inertial.find("origin")
            rot = rpy_to_quat(
                np.fromstring(
                    origin_node.get("rpy", "0 0 0") if origin_node is not None else "0 0 0",
                    sep=" ",
                )
            )
            # Rotate the inertia tensor into the link frame.
            from scipy.spatial.transform import Rotation

            rotation = Rotation.from_quat(
                [rot[1], rot[2], rot[3], rot[0]]
            ).as_matrix()
            inertia = rotation @ inertia @ rotation.T
            ET.SubElement(
                body,
                "inertial",
                pos=origin_node.get("xyz", "0 0 0") if origin_node is not None else "0 0 0",
                mass=inertial.find("mass").get("value"),
                fullinertia=values(
                    [
                        inertia[0, 0],
                        inertia[1, 1],
                        inertia[2, 2],
                        inertia[0, 1],
                        inertia[0, 2],
                        inertia[1, 2],
                    ]
                ),
            )

        for kind in ("visual", "collision"):
            for index, geometry in enumerate(link.findall(kind)):
                shape = geometry.find("geometry")
                if shape is None:
                    continue
                attributes = {
                    "name": f"{name}_{kind}_{index}",
                    "pos": geometry.find("origin").get("xyz", "0 0 0")
                    if geometry.find("origin") is not None
                    else "0 0 0",
                }
                origin = geometry.find("origin")
                if origin is not None and origin.get("rpy", "0 0 0") != "0 0 0":
                    attributes["quat"] = values(
                        rpy_to_quat(np.fromstring(origin.get("rpy"), sep=" "))
                    )
                if shape.find("mesh") is not None:
                    mesh = shape.find("mesh")
                    attributes["type"] = "mesh"
                    attributes["mesh"] = mesh_name(
                        mesh.get("filename"),
                        tuple(np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")),
                    )
                elif shape.find("box") is not None:
                    attributes["type"] = "box"
                    attributes["size"] = values(
                        np.fromstring(shape.find("box").get("size"), sep=" ") / 2.0
                    )
                elif shape.find("cylinder") is not None:
                    cylinder = shape.find("cylinder")
                    attributes["type"] = "cylinder"
                    attributes["size"] = values(
                        [float(cylinder.get("radius")), float(cylinder.get("length")) / 2.0]
                    )
                elif shape.find("sphere") is not None:
                    attributes["type"] = "sphere"
                    attributes["size"] = shape.find("sphere").get("radius")
                else:
                    raise ValueError(f"Unsupported URDF shape in {name}:{kind}")
                if kind == "visual":
                    color = geometry.find("material/color")
                    attributes.update(
                        group="2",
                        contype="0",
                        conaffinity="0",
                        material="material_arm"
                        if name.startswith("link") or name == "base_link"
                        else "material_hand",
                    )
                    if color is not None:
                        rgba = np.fromstring(color.get("rgba", ".8 .82 .85 1"), sep=" ")
                        if rgba.size >= 3:
                            # Per-link material so the URDF colours survive.
                            mat_name = f"robot_{name}_{kind}_{index}"
                            ET.SubElement(
                                asset, "material", name=mat_name, rgba=values(rgba)
                                if rgba.size == 4 else values([*rgba[:3], 1.0])
                            )
                            attributes["material"] = mat_name
                else:
                    attributes.update(
                        group="3",
                        rgba="0 0 0 0",
                        contype="2",
                        conaffinity="5",
                        condim="4",
                        solref=".004 1",
                        solimp=".95 .99 .001",
                        friction="1.05 .005 .0001"
                        if "inner_finger" in name
                        else ".6 .005 .0001",
                    )
                ET.SubElement(body, "geom", **attributes)
        add_sites(body, name)

        for joint in by_parent.get(name, []):
            child_name = joint.find("child").get("link")
            child_origin = joint.find("origin")
            pos = child_origin.get("xyz", "0 0 0") if child_origin is not None else "0 0 0"
            quat = values(
                rpy_to_quat(
                    np.fromstring(
                        child_origin.get("rpy", "0 0 0") if child_origin is not None else "0 0 0",
                        sep=" ",
                    )
                )
            )
            child = ET.SubElement(body, "body", name=child_name, pos=pos, quat=quat)
            if joint.get("type") in ("revolute", "continuous"):
                joint_name = joint.get("name")
                limit = joint.find("limit")
                arm_index = ARM_JOINTS.index(joint_name) if joint_name in ARM_JOINTS else None
                attributes = dict(
                    name=joint_name,
                    type="hinge",
                    axis=joint.find("axis").get("xyz"),
                    damping="0",
                    armature=".005" if arm_index is not None else ".0001",
                )
                if joint.get("type") == "revolute" and limit is not None:
                    lower = float(limit.get("lower"))
                    upper = float(limit.get("upper"))
                    if joint_name == "joint_2":
                        lower, upper = -1.3962634016, 2.3561944902   # P1 scene limits
                    if joint_name == "joint_3":
                        lower, upper = -3.3161255788, 1.1344640138   # P1 scene limits
                    attributes.update(limited="true", range=values([lower, upper]))
                if arm_index is not None:
                    attributes["frictionloss"] = ".3"
                else:
                    attributes.update(solreflimit=".002 1", solimplimit=".9999 .9999 .001")
                ET.SubElement(child, "joint", **attributes)
                mimic = joint.find("mimic")
                if mimic is not None:
                    ET.SubElement(
                        equality,
                        "joint",
                        name="mimic_" + joint_name,
                        joint1=joint_name,
                        joint2=mimic.get("joint"),
                        polycoef=f"0 {mimic.get('multiplier', '1')} 0 0 0",
                        solref=".002 1",
                        solimp=".99 .999 .001",
                    )
                if arm_index is not None or joint_name == FINGER_GAINS["joint"]:
                    if arm_index is not None:
                        kp = ARM_GAINS["kp"][arm_index]
                        kd = ARM_GAINS["kd"][arm_index]
                        force = ARM_GAINS["force"][arm_index]
                        ctrl_range = attributes["range"]
                    else:
                        kp = FINGER_GAINS["kp"]
                        kd = FINGER_GAINS["kd"]
                        force = FINGER_GAINS["force"]
                        ctrl_range = values(FINGER_RANGE)
                    ET.SubElement(
                        actuator,
                        "general",
                        name=joint_name + "_drive",
                        joint=joint_name,
                        gaintype="fixed",
                        biastype="affine",
                        gainprm=str(kp),
                        biasprm=f"0 {-kp} {-kd}",
                        forcelimited="true",
                        forcerange=f"-{force} {force}",
                        ctrllimited="true",
                        ctrlrange=ctrl_range,
                    )
            add_link(child, child_name)

    robot_root = ET.SubElement(
        world, "body", name=root_name, pos=values(ROBOT_BASE), quat="1 0 0 0"
    )
    add_link(robot_root, root_name)
    missing_sites = {"graspgen_base", "grasp_tcp", "rq_left_inner_finger_pad",
                     "rq_right_inner_finger_pad"} - sites_added
    if missing_sites:
        raise ValueError(f"Missing site bodies: {sorted(missing_sites)}")


# Front staging: all eight parcels are placed on the outlet plate at the
# conveyor head, where the ER7 can reach them.  Rows are staggered along the
# plate y direction to keep a comfortable IK margin for every parcel.
FRONT_STAGING_ROWS = (
    (-0.09, (-0.16, 0.00, 0.16, 0.32)),
    (0.09, (-0.12, 0.04, 0.20, 0.36)),
)


def outlet_plate_frame():
    record = next(
        v for v in LAYOUT["visuals"]
        if v["group"] == "outlet_plate" and v["mesh"] == "mesh_0"
    )
    return group_geom_world("outlet_plate", record)


def front_staging_slots():
    plate_pos, plate_quat, plate_scale = outlet_plate_frame()
    normal = qrot(plate_quat, [0.0, 0.0, 1.0])
    slots = []
    for index, asset_id in enumerate(FEED_PARCEL_IDS):
        row, column = divmod(index, 4)
        u, columns = FRONT_STAGING_ROWS[row]
        v = columns[column]
        extents = np.asarray(PARCEL_META[asset_id]["extents"])
        local = qrot(plate_quat, [u, v, 0.0])
        offset = 0.5 * plate_scale[2] + 0.5 * extents[2] + 0.001
        position = [
            plate_pos[i] + normal[i] * offset + local[i] for i in range(3)
        ]
        slots.append(dict(index=index, asset_id=asset_id, u=u, v=v,
                          position=position, quat=plate_quat))
    return slots


def add_payload_welds(xml):
    equality = xml.find("equality")
    if equality is None:
        equality = ET.SubElement(xml, "equality")
    for index in range(len(FEED_PARCEL_IDS)):
        ET.SubElement(
            equality,
            "weld",
            name=f"payload_latch_{index:02d}",
            body1="graspgen_base",
            body2=f"feed_parcel_{index:02d}",
            active="false",
            solref=".002 1",
            solimp=".99 .999 .001",
            torquescale=".1",
        )


def add_parcels(xml, asset, world, mesh_dir):
    for slot in front_staging_slots():
        index = slot["index"]
        asset_id = slot["asset_id"]
        meta = PARCEL_META[asset_id]
        extents = np.asarray(meta["extents"])
        position = slot["position"]
        plate_q = np.asarray(slot["quat"])
        obj_path = PARCEL_DIR / asset_id / "object.obj"
        tex_path = PARCEL_DIR / asset_id / "material_0.png"
        mesh_key = add_mesh_asset(asset, PKG, obj_path, scale=(0.001, 0.001, 0.001))
        texture_key = "parcel_texture_" + asset_id
        if not any(t.get("name") == texture_key for t in asset.findall("texture")):
            ET.SubElement(
                asset,
                "texture",
                name=texture_key,
                type="2d",
                file=str(tex_path.relative_to(PKG)),
            )
        mat_key = "parcel_material_" + asset_id
        if not any(m.get("name") == mat_key for m in asset.findall("material")):
            ET.SubElement(
                asset,
                "material",
                name=mat_key,
                texture=texture_key,
                specular=".12",
                shininess=".2",
            )
        body = ET.SubElement(
            world,
            "body",
            name=f"feed_parcel_{index:02d}",
            pos=values(position),
            quat=values(plate_q),
        )
        ET.SubElement(body, "freejoint", name=f"feed_parcel_{index:02d}_free")
        mass = float(meta["mass"])
        inertia = mass * np.array(
            [
                extents[1] ** 2 + extents[2] ** 2,
                extents[0] ** 2 + extents[2] ** 2,
                extents[0] ** 2 + extents[1] ** 2,
            ]
        ) / 12.0
        ET.SubElement(
            body,
            "inertial",
            pos="0 0 0",
            mass=str(mass),
            diaginertia=values(inertia),
        )
        center = np.asarray(meta["center"])
        ET.SubElement(
            body,
            "geom",
            name=f"feed_parcel_{index:02d}_visual",
            type="mesh",
            mesh=mesh_key,
            pos=values(-center),
            material=mat_key,
            group="2",
            contype="0",
            conaffinity="0",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"feed_parcel_{index:02d}_collision",
            type="box",
            size=values(extents / 2.0),
            group="3",
            rgba="0 0 0 0",
            contype="4",
            conaffinity="7",
            condim="4",
            solref=".004 1",
            solimp=".95 .99 .001",
            friction="1.0 .005 .0001",
            priority="1",
        )


def build():
    stage_assets()
    xml = ET.Element("mujoco", model="er7_p1_parcel_sorting")
    ET.SubElement(
        xml,
        "compiler",
        angle="radian",
        autolimits="true",
        inertiafromgeom="false",
        discardvisual="false",
        fusestatic="false",
    )
    option = ET.SubElement(
        xml,
        "option",
        timestep=".002",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        solver="Newton",
        iterations="80",
        tolerance="1e-9",
        cone="elliptic",
    )
    ET.SubElement(option, "flag", multiccd="enable")
    size_element = ET.SubElement(xml, "size", memory="256M", nkey="0")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(
        visual,
        "global",
        offwidth="1920",
        offheight="1080",
        azimuth="130",
        elevation="-22",
    )
    ET.SubElement(visual, "map", znear=".01", zfar="12")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(
        visual,
        "headlight",
        ambient=".42 .42 .42",
        diffuse=".65 .65 .65",
        specular=".12 .12 .12",
    )
    ET.SubElement(xml, "statistic", center=".9 0 1.4", extent="4.2")
    default = ET.SubElement(xml, "default")
    ET.SubElement(
        default,
        "geom",
        friction=".8 .005 .0001",
        condim="4",
        solref=".004 1",
        solimp=".95 .99 .001",
        margin="0",
    )
    asset = ET.SubElement(xml, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="skybox",
        type="skybox",
        builtin="gradient",
        rgb1=".60 .68 .76",
        rgb2=".09 .11 .14",
        width="512",
        height="3072",
    )
    ET.SubElement(
        asset,
        "texture",
        name="ground_grid",
        type="2d",
        builtin="checker",
        rgb1=".42 .45 .48",
        rgb2=".36 .39 .42",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="ground_material",
        texture="ground_grid",
        texrepeat="12 12",
        reflectance=".04",
    )
    world = ET.SubElement(xml, "worldbody")
    ET.SubElement(
        world,
        "light",
        pos="0 -1 6",
        dir="0 .2 -1",
        directional="true",
        castshadow="false",
        diffuse=".70 .70 .70",
        ambient=".35 .36 .38",
    )
    ET.SubElement(
        world,
        "light",
        name="fill",
        pos="-3 3 5",
        dir=".5 -.5 -1",
        directional="true",
        castshadow="false",
        diffuse=".35 .37 .40",
        ambient=".20 .20 .22",
    )
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="9 9 .05",
        material="ground_material",
        contype="1",
        conaffinity="3",
    )
    add_static_scene(xml, asset, world)
    add_robot(xml, asset, world, PKG)
    add_parcels(xml, asset, world, PKG)
    add_payload_welds(xml)

    ET.SubElement(
        world,
        "camera",
        name="rgbd",
        pos=values(FEED_CAMERA_EYE),
        xyaxes=camera_xyaxes(FEED_CAMERA_EYE, FEED_CAMERA_TARGET),
        fovy=str(FEED_FOVY),
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos=values(OVERVIEW_EYE),
        xyaxes=camera_xyaxes(OVERVIEW_EYE, OVERVIEW_TARGET),
        fovy=str(OVERVIEW_FOVY),
    )
    ET.SubElement(
        world,
        "camera",
        name="overview_isaac",
        pos=values(ISAAC_OVERVIEW_EYE),
        xyaxes=camera_xyaxes(ISAAC_OVERVIEW_EYE, ISAAC_OVERVIEW_TARGET),
        fovy=str(OVERVIEW_FOVY),
    )
    ET.SubElement(
        world,
        "camera",
        name="feed",
        pos=values(FEED_CAMERA_HIGH),
        xyaxes=camera_xyaxes(FEED_CAMERA_HIGH, FEED_TARGET_HIGH),
        fovy="50",
    )
    ET.SubElement(
        world,
        "camera",
        name="pick_closeup",
        pos="1.35 -1.25 2.85",
        xyaxes=camera_xyaxes((1.35, -1.25, 2.85), (0.70, 0.20, 2.15)),
        fovy="45",
    )
    ET.SubElement(
        world,
        "camera",
        name="video",
        pos=values(VIDEO_CAMERA_EYE),
        xyaxes=camera_xyaxes(VIDEO_CAMERA_EYE, VIDEO_CAMERA_TARGET),
        fovy=str(VIDEO_CAMERA_FOVY),
    )

    # First compile without keyframes to resolve qpos addresses.
    raw_path = PKG / "scene.raw.xml"
    ET.indent(xml)
    ET.ElementTree(xml).write(raw_path, encoding="utf-8", xml_declaration=True)
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(raw_path))
    qadr = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i): int(
            model.jnt_qposadr[i]
        )
        for i in range(model.njnt)
    }
    missing = set(ARM_JOINTS) - set(qadr)
    if missing:
        raise ValueError(f"Missing arm joints: {sorted(missing)}")
    if tuple(n for n in qadr if n in ARM_JOINTS) != ARM_JOINTS:
        # Body order determines qpos order; keep it explicit in the manifest.
        print("[warn] arm joint qpos order:", list(qadr))

    qpos_zero = [0.0] * model.nq
    qpos_ready = [0.0] * model.nq
    for index in range(len(FEED_PARCEL_IDS)):
        joint_name = f"feed_parcel_{index:02d}_free"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Missing parcel joint {joint_name}")
        address = int(model.jnt_qposadr[joint_id])
        body_id = int(model.jnt_bodyid[joint_id])
        for target in (qpos_zero, qpos_ready):
            target[address : address + 3] = model.body_pos[body_id]
            target[address + 3 : address + 7] = model.body_quat[body_id]
    for name, value in zip(ARM_JOINTS, READY_JOINTS):
        qpos_ready[qadr[name]] = value
    ctrl_ready = [0.0] * model.nu
    for index, name in enumerate(ARM_JOINTS):
        actuator_name = name + "_drive"
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
        if actuator_id < 0:
            raise ValueError(f"Missing actuator {actuator_name}")
        ctrl_ready[actuator_id] = READY_JOINTS[index]
    finger_act = FINGER_GAINS["joint"] + "_drive"
    finger_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, finger_act)
    if finger_id < 0:
        raise ValueError(f"Missing actuator {finger_act}")
    ctrl_ready[finger_id] = 0.0

    ctrl_zero = [0.0] * model.nu
    ctrl_zero[finger_id] = 0.0
    size_element.set("nkey", "2")
    keyframe = ET.SubElement(xml, "keyframe")
    ET.SubElement(keyframe, "key", name="ready", qpos=values(qpos_ready), ctrl=values(ctrl_ready))
    ET.SubElement(keyframe, "key", name="authored_zero", qpos=values(qpos_zero), ctrl=values(ctrl_zero))

    scene_path = PKG / "scene.xml"
    ET.indent(xml)
    ET.ElementTree(xml).write(scene_path, encoding="utf-8", xml_declaration=True)
    raw_path.unlink()

    model = mujoco.MjModel.from_xml_path(str(scene_path))
    expected_nq = 12 + 7 * len(FEED_PARCEL_IDS)
    expected_neq = 5 + len(FEED_PARCEL_IDS)  # finger mimics + inactive payload welds
    if (model.nq, model.nu, model.neq) != (expected_nq, 7, expected_neq):
        raise ValueError(
            f"Unexpected model dimensions nq={model.nq} (expected {expected_nq}) "
            f"nu={model.nu} neq={model.neq} (expected {expected_neq})"
        )
    np.savez(
        PKG / "initial_state.npz",
        qpos=np.asarray(qpos_ready),
        ctrl=np.asarray(ctrl_ready),
    )
    manifest = dict(
        model="scene.xml",
        provenance=dict(
            static_geometry="Collected_all USD box/cylinder prims (62 visual/collider pairs)",
            source_scene="new_scene/source/Collected_all.zip",
            robot_kinematics="source/p1.zip ER7 geometric URDF",
            robot_visual_meshes="Estun reference visual OBJ mapped into P1 link frames",
            robot_collision_meshes="source/p1.zip ER7 collision STL",
            parcels="source/data_new/merged_assets/OBJ + cache/test_parcel_cache",
        ),
        source_scene="new_scene/source/Collected_all.zip",
        source_robot_urdf=str((ROBOT_DIR / "er7_910_robotiq_sim.urdf").relative_to(PKG)),
        robot_base_position_world_m=list(ROBOT_BASE),
        robot_joint_names=list(ARM_JOINTS),
        gripper_joint_names=["rq_finger_joint"],
        gripper_mimic=["rq_left_inner_knuckle_joint", "rq_left_inner_finger_joint",
                       "rq_right_outer_knuckle_joint", "rq_right_inner_knuckle_joint",
                       "rq_right_inner_finger_joint"],
        ready_joints_rad=list(READY_JOINTS),
        keyframes=["ready", "authored_zero"],
        cameras=["rgbd", "overview", "overview_isaac", "feed", "pick_closeup", "video"],
        physics_dt_s=0.002,
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        neq=int(model.neq),
        contact_masks=dict(static="contype=1 conaffinity=3", robot="contype=2 conaffinity=5",
                           parcel="contype=4 conaffinity=7", visual="contype=0 conaffinity=0"),
        parcel_source="OBJ visual mesh + AABB box collision proxy; masses from USD conversion cache",
        feed_layout="front staging on the outlet plate, 2x4 staggered",
        placement_belt=dict(
            release_pose="fixed top-down at world (2.2322, 0, 2.31), lifted for the frame drop",
            behavior="continuous +world-y conveyor at belt speed; parcels and frames ride together",
            belt_length_m=PLACEMENT_BELT_LENGTH_M,
            zone_frames=dict(count=PLACEMENT_ZONE_COUNT,
                             pitch_m=PLACEMENT_ZONE_PITCH_M,
                             length_m=PLACEMENT_ZONE_LENGTH_M,
                             markers="visual-only"),
            cleared_demo_props=["parcel_1", "parcel_2"],
        ),
        payload_welds=[
            f"payload_latch_{i:02d}: graspgen_base <-> feed_parcel_{i:02d} (inactive)"
            for i in range(len(FEED_PARCEL_IDS))
        ],
        feed_parcels=[
            dict(
                index=slot["index"],
                asset_id=slot["asset_id"],
                body=f"feed_parcel_{slot['index']:02d}",
                outlet_plate_u=slot["u"],
                outlet_plate_v=slot["v"],
                initial_position_world_m=[round(float(v), 6) for v in slot["position"]],
            )
            for slot in front_staging_slots()
        ],
    )
    (PKG / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"[scene] wrote {scene_path} nq={model.nq} nu={model.nu} neq={model.neq} "
        f"nbody={model.nbody} ngeom={model.ngeom}"
    )
    return scene_path


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:  # noqa: BLE001
        print(f"build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
