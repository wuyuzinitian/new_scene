"""Build the Scene 2 Piper arm and suction tool from the supplied URDF."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


REPO_DIR = Path(__file__).resolve().parents[1]
PIPER_DIR = REPO_DIR / "piper_urdf"
PIPER_SOURCE_URDF = PIPER_DIR / "source" / "piper_girpper_D435.urdf"
PIPER_MESH_DIR = PIPER_DIR / "source" / "meshes"
PIPER_MESH_MANIFEST = PIPER_DIR / "source" / "mesh_manifest.json"
PIPER_SCENE2_URDF = PIPER_DIR / "generated" / "piper_scene2_suction.urdf"
PIPER_TOOL_DIR = PIPER_DIR / "tool"
PIPER_ASSET_GENERATOR_VERSION = "scene2-suction-v16-hpe4-130mm-16nm"

PIPER_ARM_JOINT_NAMES = tuple(f"joint{index}" for index in range(1, 7))
PIPER_JOINT_LIMITS = {
    "joint1": (-2.6179938, 2.6179938),
    "joint2": (0.0, 3.1415926),
    "joint3": (-2.9670597, 0.0),
    "joint4": (-1.7453292, 1.7453292),
    "joint5": (-1.2217304, 1.2217304),
    "joint6": (-2.0943951, 2.0943951),
}
from .grasp_demo_limits import demo_enabled, DEMO_POSITION_BOUND_RAD
if demo_enabled():
    PIPER_JOINT_LIMITS = dict.fromkeys(PIPER_ARM_JOINT_NAMES,
        (-DEMO_POSITION_BOUND_RAD, DEMO_POSITION_BOUND_RAD))
PIPER_JOINT_SPEED_LIMITS_RAD_S = (5.0,) * 6
PIPER_JOINT_COMMAND_MARGIN_RAD = 0.035

# Low platform beside the conveyor, not an elevated cantilever. The planner
# frame remains on the floor; the fixed mount joint carries this offset.
PIPER_TABLETOP_MOUNT_HEIGHT_M = 0.220
PIPER_ACTUATOR_EFFORT_LIMIT_NM = 16.0
PIPER_ACTUATOR_VELOCITY_LIMIT_RAD_S = 5.0
PIPER_ACTUATOR_STIFFNESS = 2400.0
PIPER_ACTUATOR_DAMPING = 60.0
PIPER_ACTUATOR_ARMATURE = 0.005
PIPER_ACTUATOR_FRICTION = 0.3
# Supplied HPE4 CAD on the supplied L bracket. The tool-frame origin is at
# the hole axis, 25 mm along the wrist flange normal from the mounting face.
PIPER_SUCTION_ADAPTER_TILT_RAD = math.pi / 2
PIPER_EE_MOUNT_TRANSLATION_M = (0.0, 0.0, 0.025)
PIPER_EE_TO_SUCTION_TCP_M = 0.155
PIPER_EE_TO_SURFACE_GRIPPER_M = PIPER_EE_TO_SUCTION_TCP_M - 0.003209
PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M = 0.020
PIPER_SURFACE_GRIPPER_STIFFNESS_N_M = 1000.0
PIPER_SURFACE_GRIPPER_DAMPING_N_S_M = 100.0
# Park over the downstream side of the conveyor instead of above the feed
# slope. This is the Piper equivalent of UR10 v4's camera-clear home branch.
PIPER_HOME_JOINTS = (-1.5707963, 1.57, -1.3485, 0.0, 0.0, 0.0)


def _element(tag, **attributes):
    return ET.Element(tag, {name: str(value) for name, value in attributes.items()})


def _add_inertial(link, mass, diagonal):
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(
        inertial,
        "inertia",
        ixx=str(diagonal),
        ixy="0",
        ixz="0",
        iyy=str(diagonal),
        iyz="0",
        izz=str(diagonal),
    )


def _fixed_joint(name, parent, child, xyz, rpy="0 0 0"):
    joint = _element("joint", name=name, type="fixed")
    ET.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    return joint


def _add_cylinder(link, *, radius, length, xyz, material=None):
    node = ET.SubElement(link, "visual" if material else "collision")
    ET.SubElement(node, "origin", xyz=xyz, rpy="0 1.5707963 0")
    geometry = ET.SubElement(node, "geometry")
    ET.SubElement(geometry, "cylinder", radius=str(radius), length=str(length))
    if material:
        ET.SubElement(node, "material", name=material)


def _add_tool_mesh(link, filename, material=None):
    node = ET.SubElement(link, "visual" if material else "collision")
    geometry = ET.SubElement(node, "geometry")
    ET.SubElement(geometry, "mesh", filename=(PIPER_TOOL_DIR / filename).resolve().as_uri())
    if material:
        ET.SubElement(node, "material", name=material)


def _source_hash():
    digest = hashlib.sha256(PIPER_SOURCE_URDF.read_bytes())
    manifest = json.loads(PIPER_MESH_MANIFEST.read_text(encoding="utf-8"))
    for name in ("base_link", "link1", "link2", "link3", "link4", "link5", "link6"):
        filename = f"{name}.stl"
        contents = (PIPER_MESH_DIR / filename).read_bytes()
        if hashlib.sha256(contents).hexdigest() != manifest["sha256"][filename]:
            raise ValueError(f"Piper mesh does not match its URDF asset revision: {filename}")
        digest.update(contents)
    tool_manifest = json.loads((PIPER_TOOL_DIR / "manifest.json").read_text())
    for filename, expected in tool_manifest["sha256"].items():
        contents = (PIPER_TOOL_DIR / filename).read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError(f"Converted tool mesh checksum mismatch: {filename}")
        digest.update(contents)
    for filename, expected in tool_manifest["sources"].items():
        if hashlib.sha256((REPO_DIR / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Tool CAD changed; rerun convert_piper_tool_cad.py")
    if tool_manifest["tcp_ee_m"] != [PIPER_EE_TO_SUCTION_TCP_M, 0.0, 0.0]:
        raise ValueError("CAD contact plane does not match configured TCP")
    digest.update(
        repr((PIPER_TABLETOP_MOUNT_HEIGHT_M, PIPER_EE_TO_SUCTION_TCP_M,
              PIPER_SUCTION_ADAPTER_TILT_RAD, PIPER_EE_MOUNT_TRANSLATION_M)).encode("ascii")
    )
    return digest.hexdigest()


def build_piper_scene2_urdf(output_path=PIPER_SCENE2_URDF):
    """Generate a six-axis Piper arm with the Scene 2 suction interface."""
    source = ET.parse(PIPER_SOURCE_URDF).getroot()
    output = _element("robot", name="piper_scene2_suction")

    base_footprint = _element("link", name="base_footprint")
    _add_inertial(base_footprint, 0.01, 1.0e-6)
    output.append(base_footprint)

    allowed_links = {"base_link", *(f"link{index}" for index in range(1, 7))}
    allowed_joints = set(PIPER_ARM_JOINT_NAMES)
    for child in source:
        name = child.get("name")
        if child.tag == "link" and name in allowed_links:
            copied = deepcopy(child)
            mesh_path = (PIPER_MESH_DIR / f"{name}.stl").resolve().as_uri()
            for mesh in copied.iter("mesh"):
                mesh.set("filename", mesh_path)
                mesh.attrib.pop("scale", None)
            for visual in copied.findall("visual"):
                for material in visual.findall("material"):
                    visual.remove(material)
                ET.SubElement(visual, "material", name="piper_gray")
            output.append(copied)
        elif child.tag == "joint" and name in allowed_joints:
            copied = deepcopy(child)
            limit = copied.find("limit")
            if limit is not None:
                limit.set("effort", str(PIPER_ACTUATOR_EFFORT_LIMIT_NM))
            output.append(copied)

    output.append(
        _fixed_joint(
            "piper_mount_joint",
            "base_footprint",
            "base_link",
            f"0 0 {PIPER_TABLETOP_MOUNT_HEIGHT_M:.4f}",
        )
    )

    # Rotate the flange frame so the shared pipeline convention remains:
    # ee_link +X points from the wrist toward the suction contact.
    ee_link = _element("link", name="ee_link")
    _add_inertial(ee_link, 0.12, 8.0e-5)
    _add_tool_mesh(ee_link, "hpe4_rubber.stl", "suction_rubber")
    _add_tool_mesh(ee_link, "hpe4_fitting.stl", "suction_metal")
    _add_tool_mesh(ee_link, "adapter_visual.stl", "suction_metal")
    _add_tool_mesh(ee_link, "extension_rod.stl", "suction_metal")
    _add_tool_mesh(ee_link, "extension_rod.stl")
    _add_tool_mesh(ee_link, "hpe4_collision.stl")
    manifest = json.loads((PIPER_TOOL_DIR / "manifest.json").read_text())
    for center, size in manifest["adapter_collision_boxes_ee"]:
        collision = ET.SubElement(ee_link, "collision")
        ET.SubElement(collision, "origin", xyz=" ".join(map(str, center)), rpy="0 0 0")
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "box", size=" ".join(map(str, size)))
    output.append(ee_link)
    output.append(
        _fixed_joint(
            "piper_ee_fixed_joint",
            "link6",
            "ee_link",
            " ".join(map(str, PIPER_EE_MOUNT_TRANSLATION_M)),
            f"0 {-1.5707963 + PIPER_SUCTION_ADAPTER_TILT_RAD:.12f} 0",
        )
    )

    suction_link = _element("link", name="ee_suction_link")
    _add_inertial(suction_link, 0.01, 1.0e-6)
    output.append(suction_link)
    output.append(
        _fixed_joint(
            "piper_ee_suction_joint",
            "ee_link",
            "ee_suction_link",
            f"{PIPER_EE_TO_SUCTION_TCP_M:.6f} 0 0",
        )
    )

    for name, rgba in (
        ("piper_gray", "0.55 0.58 0.62 1"),
        ("suction_metal", "0.52 0.56 0.60 1"),
        ("suction_rubber", "0.08 0.09 0.10 1"),
    ):
        material = _element("material", name=name)
        ET.SubElement(material, "color", rgba=rgba)
        output.append(material)

    ET.indent(output, space="  ")
    source_hash = _source_hash()
    document = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f"<!-- generator: {PIPER_ASSET_GENERATOR_VERSION}; source: {source_hash} -->\n"
        f"{ET.tostring(output, encoding='unicode')}\n"
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path.resolve()


def ensure_piper_scene2_urdf():
    source_hash = _source_hash()
    if PIPER_SCENE2_URDF.is_file():
        header = PIPER_SCENE2_URDF.read_text(encoding="utf-8")[:256]
        if source_hash in header and PIPER_ASSET_GENERATOR_VERSION in header:
            return PIPER_SCENE2_URDF.resolve()
    return build_piper_scene2_urdf()


def create_piper_surface_gripper(
    parent_path, offset_m=PIPER_EE_TO_SURFACE_GRIPPER_M
):
    """Attach the proven Scene 2 SurfaceGripper joint to Piper's flange."""
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.robot.surface_gripper")
    import omni.kit.commands
    import omni.usd
    from pxr import Gf, Sdf, UsdPhysics
    from usd.schema.isaac import robot_schema

    stage = omni.usd.get_context().get_stage()
    gripper_path = f"{parent_path}/SurfaceGripper"
    prim = stage.GetPrimAtPath(gripper_path)
    if not prim.IsValid():
        omni.kit.commands.execute("CreateSurfaceGripper", prim_path=parent_path)
        prim = stage.GetPrimAtPath(gripper_path)
    if not prim.IsValid():
        raise RuntimeError(f"failed to create Piper SurfaceGripper at {gripper_path}")
    joint_path = f"{parent_path}/suction_cup/Suction_Joint"
    joint = UsdPhysics.Joint.Define(stage, joint_path)
    joint_prim = joint.GetPrim()
    robot_schema.ApplyAttachmentPointAPI(joint_prim)
    joint_prim.GetAttribute(robot_schema.Attributes.FORWARD_AXIS.name).Set(
        UsdPhysics.Tokens.z
    )
    joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_path)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(float(offset_m), 0.0, 0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.70710678, 0.0, 0.70710678, 0.0))
    joint.CreateCollisionEnabledAttr().Set(False)
    joint.CreateExcludeFromArticulationAttr().Set(True)

    for axis, low, high in (
        ("rotX", -5.0, 5.0),
        ("rotY", -5.0, 5.0),
        ("rotZ", -3.0, 3.0),
        ("transX", 0.0, 0.0),
        ("transY", 0.0, 0.0),
        ("transZ", 0.0, PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M),
    ):
        limit = UsdPhysics.LimitAPI.Apply(joint_prim, axis)
        limit.CreateLowAttr().Set(float(low))
        limit.CreateHighAttr().Set(float(high))
    for axis in ("rotX", "rotY", "rotZ", "transZ"):
        drive = UsdPhysics.DriveAPI.Apply(joint_prim, axis)
        drive.CreateTypeAttr().Set(UsdPhysics.Tokens.force)
        drive.CreateStiffnessAttr().Set(PIPER_SURFACE_GRIPPER_STIFFNESS_N_M)
        drive.CreateDampingAttr().Set(PIPER_SURFACE_GRIPPER_DAMPING_N_S_M)
        drive.CreateMaxForceAttr().Set(float("inf"))

    prim.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets(
        [Sdf.Path(joint_path)]
    )
    return gripper_path


if __name__ == "__main__":
    print(ensure_piper_scene2_urdf())
