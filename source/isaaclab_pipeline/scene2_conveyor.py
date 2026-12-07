"""Static IsaacLab layout for Scene 2: slope-fed conveyor sorting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
import os
import json

import numpy as np

from isaaclab_pipeline.geometry import matrix_to_quat_wxyz, quat_wxyz_to_matrix
from isaaclab_pipeline.piper_asset import (
    PIPER_ACTUATOR_ARMATURE,
    PIPER_ACTUATOR_DAMPING,
    PIPER_ACTUATOR_EFFORT_LIMIT_NM,
    PIPER_ACTUATOR_FRICTION,
    PIPER_ACTUATOR_STIFFNESS,
    PIPER_ACTUATOR_VELOCITY_LIMIT_RAD_S,
    PIPER_ARM_JOINT_NAMES,
    PIPER_HOME_JOINTS,
    PIPER_TABLETOP_MOUNT_HEIGHT_M,
    ensure_piper_scene2_urdf,
)
from isaaclab_pipeline.scene import (
    D435_INTRINSICS,
    MONITOR_INTRINSICS,
    ParcelAsset,
    ros_camera_look_at_quaternion,
)
from isaaclab_pipeline.grasp_asset import ROOT as GRASP_ROOT,ensure_piper_grasp_urdf,grasp_force_profile
from isaaclab_pipeline.grasp_motor_control import GRIPPER_CONTROLLERS


# Match Scene 1's effective support height. This leaves the robot lower links
# clear of the work surface without forcing every transfer through a high,
# folded-arm transit pose.
SCENE2_BELT_TOP_Z_M = 0.22
SCENE2_BELT_WIDTH_M = 0.72
SCENE2_SECTION_LENGTH_M = 1.50
SCENE2_TABLE_THICKNESS_M = 0.10
SCENE2_SLOPE_ANGLE_DEG = 15.0
SCENE2_SLOPE_LENGTH_M = 0.60
SCENE2_SLOPE_THICKNESS_M = 0.06
# Released parcels are parked from the far end of the 3 m belt back toward
# the robot. The final slot still clears the slope/belt seam for an eight-item
# run, while distinct slots prevent a blocked parcel from stalling later ones.
SCENE2_CONVEYOR_PARK_FAR_X_W_M = 2.65
SCENE2_CONVEYOR_PARK_SPACING_M = 0.30
SCENE2_CONVEYOR_PARK_MIN_X_W_M = 0.55
SCENE2_CONVEYOR_ADVANCE_SPEED_M_S = 0.42
# Leave space between the side-mounted platform and the articulated fingers.
# Recorded learned-pose/contact/lift preflight supports this gripper layout.
def scene2_robot_base_position(offset_world):
    offset=np.asarray(offset_world,dtype=float)
    if offset.shape!=(3,) or not np.isfinite(offset).all():
        raise ValueError('Robot base offset must be three finite world-frame values')
    position=np.asarray([-.05,-.55,.30])+offset
    if position[2]+PIPER_TABLETOP_MOUNT_HEIGHT_M<=.06:
        raise ValueError('Robot platform must have positive pedestal height above the ground')
    return position


SCENE2_ROBOT_BASE_OFFSET_W=np.asarray(json.loads(os.environ.get('GRASP_ROBOT_BASE_OFFSET_W','[0,0,0]')),dtype=float)
SCENE2_ROBOT_BASE_W=scene2_robot_base_position(SCENE2_ROBOT_BASE_OFFSET_W)
def grasp_platform_width(value):
    width=float(value)
    if not math.isfinite(width) or not .16<=width<=.50:
        raise ValueError('Experimental platform width must stay within160..500mm')
    return width


SCENE2_ROBOT_PLATFORM_WIDTH_M=grasp_platform_width(os.environ.get('GRASP_PLATFORM_WIDTH_M','.50'))
SCENE2_ROBOT_PLATFORM_SIZE_M = np.asarray(
    [SCENE2_ROBOT_PLATFORM_WIDTH_M, 0.30, 0.04], dtype=np.float64
)
SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M=float(os.environ.get('GRASP_PLATFORM_BACK_OFFSET_M','0.03'))
if not math.isfinite(SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M) or not 0.<=SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M<=.105:
    raise ValueError('Platform offset must retain at least5mm of support beyond the40mm front base footprint')
def grasp_pedestal_depth(value):
    depth=float(value)
    if not math.isfinite(depth) or not .16<=depth<=.24:
        raise ValueError('Experimental pedestal depth must stay within160..240mm below the unchanged300mm tabletop')
    return depth


SCENE2_ROBOT_PEDESTAL_DEPTH_M=grasp_pedestal_depth(os.environ.get('GRASP_PEDESTAL_DEPTH_M','.24'))
SCENE2_ROBOT_PLATFORM_CENTER_W = np.asarray(
    [
        SCENE2_ROBOT_BASE_W[0],
        SCENE2_ROBOT_BASE_W[1] - SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M,
        PIPER_TABLETOP_MOUNT_HEIGHT_M+SCENE2_ROBOT_BASE_W[2]
        - SCENE2_ROBOT_PLATFORM_SIZE_M[2] * 0.5,
    ],
    dtype=np.float64,
)
SCENE2_ROBOT_PEDESTAL_SIZE_M = np.asarray(
    [min(.42,SCENE2_ROBOT_PLATFORM_WIDTH_M), SCENE2_ROBOT_PEDESTAL_DEPTH_M,
        PIPER_TABLETOP_MOUNT_HEIGHT_M+SCENE2_ROBOT_BASE_W[2] - SCENE2_ROBOT_PLATFORM_SIZE_M[2]],
    dtype=np.float64,
)
SCENE2_ROBOT_PEDESTAL_CENTER_W = np.asarray(
    [
        SCENE2_ROBOT_BASE_W[0],
        SCENE2_ROBOT_PLATFORM_CENTER_W[1],
        SCENE2_ROBOT_PEDESTAL_SIZE_M[2] * 0.5,
    ],
    dtype=np.float64,
)
SCENE2_ROBOT_YAW_RAD = math.pi * 0.5
from .grasp_base_mount import base_mount_mode,wall_support,initial_arm_joints
if base_mount_mode()=='wall-toward-belt':
    _wall=wall_support(SCENE2_ROBOT_BASE_W,SCENE2_ROBOT_YAW_RAD,
        PIPER_TABLETOP_MOUNT_HEIGHT_M,SCENE2_ROBOT_PLATFORM_WIDTH_M)
    SCENE2_ROBOT_PLATFORM_CENTER_W=_wall['plate_center']
    SCENE2_ROBOT_PLATFORM_SIZE_M=_wall['plate_size']
    SCENE2_ROBOT_PEDESTAL_CENTER_W=_wall['pedestal_center']
    SCENE2_ROBOT_PEDESTAL_SIZE_M=_wall['pedestal_size']
SCENE2_TRANSFER_ZONE_W = np.asarray(
    [0.36, -0.04, SCENE2_BELT_TOP_Z_M], dtype=np.float64
)
# The perception camera is intentionally scoped to the feed slope.  Conveyor
# placement is validated by PhysX/collision state and does not belong in the
# RGB-D frame used by SAM3 and Diffusion-Suction.
SCENE2_RGBD_CAMERA_W = np.asarray([-0.26, 0.0, 1.62], dtype=np.float64)
# The oblique camera approaches from the feed side so the slope, side-mounted
# robot, and first transfer section remain visible in one approval image.
SCENE2_MONITOR_EYE_W = np.asarray([-1.55, -1.75, 1.45], dtype=np.float64)
SCENE2_MONITOR_TARGET_W = np.asarray([0.55, 0.0, 0.27], dtype=np.float64)
SCENE2_TOP_EYE_W = np.asarray([0.72, 0.02, 3.00], dtype=np.float64)
SCENE2_TOP_TARGET_W = np.asarray([0.72, 0.0, 0.25], dtype=np.float64)
SCENE2_HOME_JOINTS = list(initial_arm_joints(PIPER_HOME_JOINTS))


def scene2_transfer_zone_marker():
    """Fit the visual marker around the release point, entirely on the belt."""
    x, y, _ = SCENE2_TRANSFER_ZONE_W
    margin = .02
    half_x = min(.36, x - margin, 2 * SCENE2_SECTION_LENGTH_M - x - margin)
    half_y = min((SCENE2_BELT_WIDTH_M - .06) / 2,
                 SCENE2_BELT_WIDTH_M / 2 - abs(y) - margin)
    if min(half_x, half_y) <= 0.:
        raise ValueError("Transfer marker center must lie inside the conveyor")
    return ((float(x), float(y), SCENE2_BELT_TOP_Z_M + .010),
            (2 * float(half_x), 2 * float(half_y), .006))


def scene2_conveyor_parking_x(completed_count):
    """Return the downstream parking X for the next released parcel."""
    completed_count = max(0, int(completed_count))
    return float(
        max(
            SCENE2_CONVEYOR_PARK_MIN_X_W_M,
            SCENE2_CONVEYOR_PARK_FAR_X_W_M
            - completed_count * SCENE2_CONVEYOR_PARK_SPACING_M,
        )
    )


def _rotation_y(angle_rad):
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float64,
    )


def _rotation_z(angle_rad):
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


# Planner and Diffusion-Suction predictions use the robot base frame. These
# bounds are the transformed slope and first-belt transfer regions, expanded
# slightly to tolerate RGB-D quantization without admitting the robot base.
SCENE2_ROBOT_ROTATION_W = _rotation_z(SCENE2_ROBOT_YAW_RAD)
_ROBOT_OFFSET_B=SCENE2_ROBOT_ROTATION_W.T@SCENE2_ROBOT_BASE_OFFSET_W
# A failed close can physically settle a parcel onto the first 0.6 m of the
# transfer belt. Keep that near-side strip in the same RGB-D recovery
# workspace; downstream parcels remain outside the robot's active task area.
SCENE2_PICKUP_MIN_B = np.asarray(
    [0.110, -0.34, SCENE2_BELT_TOP_Z_M - 0.17], dtype=np.float64
)-_ROBOT_OFFSET_B
SCENE2_PICKUP_MAX_B = np.asarray(
    [0.910, 0.66, SCENE2_BELT_TOP_Z_M + 0.70], dtype=np.float64
)-_ROBOT_OFFSET_B
# Cover both edges of the slope, not just its stack centers. The previous
# 260 mm near bound removed half of the near-lane parcel surfaces. Robot
# occlusion is handled by the capture guard, not by cropping parcels away.
SCENE2_PERCEPTION_MIN_B = np.asarray(
    [-SCENE2_BELT_WIDTH_M / 2 + .55, -0.28,
     SCENE2_BELT_TOP_Z_M - 0.17], dtype=np.float64
)-_ROBOT_OFFSET_B
SCENE2_PERCEPTION_MAX_B = np.asarray(
    [0.860, 0.54, 0.60], dtype=np.float64
)-_ROBOT_OFFSET_B
SCENE2_TRANSFER_MIN_B = np.asarray(
    [0.200, -0.52, SCENE2_BELT_TOP_Z_M + 0.10], dtype=np.float64
)-_ROBOT_OFFSET_B
# Keep the release center on the main belt while respecting Piper's shorter
# vertical-down workspace. The fixed-drop margin resolves to base
# (0.280, -0.39), or world (0.29, -0.22), before the asynchronous conveyor
# move begins.
SCENE2_TRANSFER_MAX_B = np.asarray(
    [0.580, -0.12, SCENE2_BELT_TOP_Z_M + 0.47], dtype=np.float64
)-_ROBOT_OFFSET_B

# Motion heights are derived from the support plane so a geometry adjustment
# cannot silently preserve the old high-transit behavior.
SCENE2_MIN_CAMERA_CLEAR_TCP_Z_M = SCENE2_BELT_TOP_Z_M + 0.33-_ROBOT_OFFSET_B[2]
SCENE2_TRANSPORT_CLEARANCE_TCP_Z_M = SCENE2_BELT_TOP_Z_M + 0.34-_ROBOT_OFFSET_B[2]
SCENE2_RELEASE_RETREAT_TCP_Z_M = SCENE2_BELT_TOP_Z_M + 0.34-_ROBOT_OFFSET_B[2]
SCENE2_ESCAPE_TCP_Z_M = SCENE2_BELT_TOP_Z_M + 0.49-_ROBOT_OFFSET_B[2]
# The RGB-D camera is scoped to the feed slope, while PICKUP_MIN/MAX_B also
# include the near conveyor recovery strip. In the side-mounted robot frame,
# decreasing Y moves downstream onto the main belt. Once the TCP crosses this
# boundary at a safe height, neither the cup nor its payload is over the slope
# image region and the next frame can be captured.
SCENE2_CAMERA_CLEAR_MAX_Y_B_M = 0.10-_ROBOT_OFFSET_B[1]
# Moving-link projection guard for the overhead slope camera. The fixed base
# is outside this footprint; any moving segment crossing it can occlude a
# parcel even when the suction TCP itself has already moved downstream.
SCENE2_CAMERA_ROI_MIN_XY_B_M = np.asarray([SCENE2_PERCEPTION_MIN_B[0], -0.16-_ROBOT_OFFSET_B[1]], dtype=np.float64)
SCENE2_CAMERA_ROI_MAX_XY_B_M = np.asarray([SCENE2_PERCEPTION_MAX_B[0], 0.54-_ROBOT_OFFSET_B[1]], dtype=np.float64)
SCENE2_CAMERA_EGRESS_TCP_B_M = np.asarray(
    [0.280, -0.34, SCENE2_BELT_TOP_Z_M + 0.34], dtype=np.float64
)-_ROBOT_OFFSET_B


def scene2_tcp_clear_of_slope_camera(tcp_position_b, *, minimum_tcp_z_m=None):
    """Return whether the TCP is downstream and above the slope camera ROI."""
    tcp = np.asarray(tcp_position_b, dtype=np.float64)
    if tcp.shape != (3,) or not np.all(np.isfinite(tcp)):
        return False
    return bool(
        tcp[1] < SCENE2_CAMERA_CLEAR_MAX_Y_B_M
        and tcp[2] >= (SCENE2_MIN_CAMERA_CLEAR_TCP_Z_M
                       if minimum_tcp_z_m is None else minimum_tcp_z_m)
    )


def scene2_camera_egress_required(tcp_position_b, links_clear, *, next_frame_captured, minimum_tcp_z_m):
    """Keep v4's direct handoff when perception no longer needs an egress."""
    if next_frame_captured:
        return False
    return not bool(
        links_clear and scene2_tcp_clear_of_slope_camera(
            tcp_position_b, minimum_tcp_z_m=minimum_tcp_z_m)
        and float(tcp_position_b[2]) >= float(minimum_tcp_z_m)
    )


def changed_scene2_collision_boxes(actual_boxes, collision_names, planned_boxes, tolerance_m=0.001):
    """Find moved collision proxies, including already released belt parcels."""
    updates = []
    for actual in actual_boxes:
        name = collision_names.get(actual["name"])
        previous = planned_boxes.get(name)
        if previous is None:
            continue
        translation = np.linalg.norm(np.asarray(actual["center"]) - previous["center"])
        current_q = np.asarray(actual["quaternion_wxyz"], dtype=np.float64)
        previous_q = np.asarray(previous["quaternion_wxyz"], dtype=np.float64)
        dot = np.clip(abs(np.dot(current_q, previous_q)) / (
            np.linalg.norm(current_q) * np.linalg.norm(previous_q)
        ), 0.0, 1.0)
        corner_motion = np.linalg.norm(actual["dimensions"]) * math.sqrt(1.0 - dot * dot)
        if translation + corner_motion > tolerance_m:
            updates.append({**previous, **actual, "name": name,
                            "actual_sim_target": actual["name"]})
    return updates


def scene2_robot_links_clear_of_slope_camera(link_points_b):
    """Check moving-link segments against the overhead camera footprint."""
    points = np.asarray(link_points_b, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        return False
    if len(points) < 2:
        return False
    samples = np.concatenate(
        [
            (1.0 - alpha[:, None]) * start + alpha[:, None] * end
            for start, end in zip(points[:-1], points[1:])
            for alpha in [np.linspace(0.0, 1.0, 9, dtype=np.float64)]
        ],
        axis=0,
    )
    inside = np.all(
        (samples[:, :2] >= SCENE2_CAMERA_ROI_MIN_XY_B_M)
        & (samples[:, :2] <= SCENE2_CAMERA_ROI_MAX_XY_B_M),
        axis=1,
    )
    return not bool(np.any(inside))


SCENE2_SLOPE_ANGLE_RAD = math.radians(SCENE2_SLOPE_ANGLE_DEG)
SCENE2_SLOPE_HORIZONTAL_RUN_M = SCENE2_SLOPE_LENGTH_M * math.cos(
    SCENE2_SLOPE_ANGLE_RAD
)
SCENE2_SLOPE_RISE_M = SCENE2_SLOPE_LENGTH_M * math.sin(SCENE2_SLOPE_ANGLE_RAD)
# Feed parcels descend from the remote high end onto the conveyor at x=0.
# This keeps the accumulated pile in the arm's work envelope at the junction.
SCENE2_SLOPE_LOW_X_M = 0.0
SCENE2_SLOPE_HIGH_X_M = SCENE2_SLOPE_LOW_X_M - SCENE2_SLOPE_HORIZONTAL_RUN_M
SCENE2_SLOPE_ROTATION = _rotation_y(SCENE2_SLOPE_ANGLE_RAD)
SCENE2_SLOPE_NORMAL_W = SCENE2_SLOPE_ROTATION[:, 2]


def scene2_released_parcel_on_main_belt(position_w):
    """Validate a released parcel center against the physical belt surface."""
    position = np.asarray(position_w, dtype=np.float64)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        return False
    return bool(
        SCENE2_SLOPE_LOW_X_M + 0.02 <= position[0] <= 0.60
        and abs(position[1]) <= SCENE2_BELT_WIDTH_M * 0.5 - 0.02
        and SCENE2_BELT_TOP_Z_M - 0.02
        <= position[2]
        <= SCENE2_BELT_TOP_Z_M + 0.55
    )


@dataclass(frozen=True)
class Scene2Layout:
    belt_top_z_m: float
    belt_width_m: float
    section_length_m: float
    slope_angle_deg: float
    slope_length_m: float
    slope_low_x_m: float
    slope_high_x_m: float
    slope_low_surface_z_m: float
    slope_high_surface_z_m: float
    robot_base_w: tuple[float, float, float]
    transfer_zone_w: tuple[float, float, float]
    maximum_task_distance_to_robot_m: float


def slope_surface_z(x_m):
    """Return the top-surface height of the 30 degree slope at world X."""
    x_m = float(x_m)
    if not SCENE2_SLOPE_HIGH_X_M - 1e-9 <= x_m <= SCENE2_SLOPE_LOW_X_M + 1e-9:
        raise ValueError("x is outside the Scene 2 slope")
    return SCENE2_BELT_TOP_Z_M + (SCENE2_SLOPE_LOW_X_M - x_m) * math.tan(
        SCENE2_SLOPE_ANGLE_RAD
    )


def scene2_layout():
    """Return the approval-time dimensional contract for Scene 2."""
    task_points = np.asarray(
        [
            [SCENE2_SLOPE_HIGH_X_M, -0.22, slope_surface_z(SCENE2_SLOPE_HIGH_X_M)],
            [SCENE2_SLOPE_LOW_X_M, 0.22, SCENE2_BELT_TOP_Z_M],
            SCENE2_TRANSFER_ZONE_W,
        ],
        dtype=np.float64,
    )
    distances = np.linalg.norm(task_points - SCENE2_ROBOT_BASE_W, axis=1)
    return Scene2Layout(
        belt_top_z_m=SCENE2_BELT_TOP_Z_M,
        belt_width_m=SCENE2_BELT_WIDTH_M,
        section_length_m=SCENE2_SECTION_LENGTH_M,
        slope_angle_deg=SCENE2_SLOPE_ANGLE_DEG,
        slope_length_m=SCENE2_SLOPE_LENGTH_M,
        slope_low_x_m=SCENE2_SLOPE_LOW_X_M,
        slope_high_x_m=SCENE2_SLOPE_HIGH_X_M,
        slope_low_surface_z_m=slope_surface_z(SCENE2_SLOPE_LOW_X_M),
        slope_high_surface_z_m=slope_surface_z(SCENE2_SLOPE_HIGH_X_M),
        robot_base_w=tuple(float(value) for value in SCENE2_ROBOT_BASE_W),
        transfer_zone_w=tuple(float(value) for value in SCENE2_TRANSFER_ZONE_W),
        maximum_task_distance_to_robot_m=float(np.max(distances)),
    )


def _stable_asset_rotation(asset):
    dimensions = np.asarray(asset.dimensions_m, dtype=np.float64)
    vertical_axis = int(np.argmin(dimensions))
    horizontal_axes = [axis for axis in range(3) if axis != vertical_axis]
    rotation = np.zeros((3, 3), dtype=np.float64)
    rotation[0, horizontal_axes[0]] = 1.0
    rotation[1, horizontal_axes[1]] = 1.0
    rotation[2, vertical_axis] = 1.0
    if np.linalg.det(rotation) < 0:
        rotation[1] *= -1.0
    return rotation, float(dimensions[vertical_axis])


def spread_slope_parcel_poses(assets,gap_m=.04):
    """Two rows by four lanes, single layer with tangent-plane edge clearance."""
    if len(assets)!=8 or not np.isfinite(gap_m) or gap_m<=0.:
        raise ValueError('Spread layout requires eight parcels and a positive edge gap')
    rotations=[];sizes=[]
    for asset in assets:
        rotation,_=_stable_asset_rotation(asset)
        size=np.abs(rotation)@np.asarray(asset.dimensions_m)
        if size[1]>size[0]:
            rotation=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])@rotation
            size=np.abs(rotation)@np.asarray(asset.dimensions_m)
        rotations.append(rotation);sizes.append(size)
    sizes=np.asarray(sizes)
    # Pair similar lane widths so all eight parcels fit without scaling them.
    order=np.argsort(sizes[:,1],kind='stable').reshape(4,2)
    # Highest-first selection should not start with the tallest carton at the
    # far edge: place taller lanes nearer the side-mounted arm and taller
    # members nearer the slope/conveyor junction.
    order=order[np.argsort(-np.max(sizes[order,2],axis=1),kind='stable')]
    order=np.asarray([pair[np.argsort(sizes[pair,2],kind='stable')] for pair in order])
    lane_widths=np.max(sizes[order,1],axis=1)
    row_lengths=np.max(sizes[order,0],axis=0)
    total=np.asarray([sum(row_lengths)+gap_m,sum(lane_widths)+3*gap_m])
    available=np.asarray([SCENE2_SLOPE_LENGTH_M,SCENE2_BELT_WIDTH_M])-.04
    if np.any(total>available):
        raise ValueError('Spread parcels plus edge gaps do not fit the existing slope')
    x_centres=-total[0]/2+np.cumsum(row_lengths)-row_lengths/2+np.arange(2)*gap_m
    y_centres=-total[1]/2+np.cumsum(lane_widths)-lane_widths/2+np.arange(4)*gap_m
    cosine=math.cos(math.radians(SCENE2_SLOPE_ANGLE_DEG))
    center_x=(SCENE2_SLOPE_HIGH_X_M+SCENE2_SLOPE_LOW_X_M)/2
    poses=[None]*8
    for lane in range(4):
        for row in range(2):
            index=int(order[lane,row]);x=center_x+x_centres[row]*cosine;y=y_centres[lane]
            point=np.asarray([x,y,slope_surface_z(x)])
            center=point+SCENE2_SLOPE_NORMAL_W*(sizes[index,2]/2+.006)
            poses[index]=(tuple(center),tuple(matrix_to_quat_wxyz(
                SCENE2_SLOPE_ROTATION@rotations[index])))
    return poses


def initial_slope_parcel_poses(assets, seed):
    """Place four two-high columns without initial inter-column penetration."""
    # A single-parcel size ablation must not reorder stacks or move neighbours.
    assets=[replace(asset,dimensions_m=asset.layout_dimensions_m)
        if getattr(asset,'layout_dimensions_m',None) is not None else asset for asset in assets]
    mode=os.environ.get('GRASP_PARCEL_LAYOUT','stacked')
    if mode not in ('stacked','spaced','spread'):raise ValueError('Unknown parcel layout')
    if mode=='spread':return spread_slope_parcel_poses(assets)
    if len(assets)==1:
        rotation,height=_stable_asset_rotation(assets[0])
        x,y=-.18,-.20
        point=np.asarray([x,y,slope_surface_z(x)])
        center=point+SCENE2_SLOPE_NORMAL_W*(height/2+.006)
        return [(tuple(center),tuple(matrix_to_quat_wxyz(SCENE2_SLOPE_ROTATION@rotation)))]
    if len(assets) != 8:
        raise ValueError("Gripper Scene 2 supports one diagnostic parcel or eight stacked parcels")
    rng = np.random.default_rng(seed)
    support_rotation = SCENE2_SLOPE_ROTATION
    anchors = [
        # Keep the four stacks clear of the open conveyor side edge. The rows
        # retain 255 mm separation along the chute; the two lanes remain close
        # enough for Piper while leaving physical support on both sides.
        np.asarray([-0.355, -0.20], dtype=np.float64),
        np.asarray([-0.100, -0.20], dtype=np.float64),
        np.asarray([-0.355, -0.06], dtype=np.float64),
        np.asarray([-0.100, -0.06], dtype=np.float64),
    ]
    footprint_order = sorted(
        range(len(assets)),
        key=lambda index: float(np.prod(np.sort(assets[index].dimensions_m)[1:])),
        reverse=True,
    )
    # The four largest footprints are stable bases. Pair the remaining four
    # cartons to those bases by normal height: the tallest top carton sits on
    # the tallest available base, rather than on a thin but wide box. This
    # preserves the dynamically validated four-stack arrangement.
    base_indices = footprint_order[:4]
    top_indices = footprint_order[4:]
    base_by_height = sorted(
        base_indices,
        key=lambda index: _stable_asset_rotation(assets[index])[1],
        reverse=True,
    )
    top_by_height = sorted(
        top_indices,
        key=lambda index: _stable_asset_rotation(assets[index])[1],
        reverse=True,
    )
    top_for_base = dict(zip(base_by_height, top_by_height))
    # Fixed 140 mm lane spacing intersects wider assets before gravity starts.
    # Size each column using both cartons, in the slope's tangent frame, and
    # reserve the full jitter range plus a 10 mm inter-column gap.
    footprints = []
    for base_index in base_indices:
        sizes = [np.abs(_stable_asset_rotation(assets[index])[0])
                 @ np.asarray(assets[index].dimensions_m)
                 for index in (base_index, top_for_base[base_index])]
        footprints.append(np.max(sizes, axis=0)[:2])
    footprints = np.asarray(footprints)
    cosine = math.cos(math.radians(SCENE2_SLOPE_ANGLE_DEG))
    x_spacing = max(.255, cosine * (
        np.max(footprints[[0, 2], 0]) / 2
        + np.max(footprints[[1, 3], 0]) / 2 + .010) + .010)
    y_spacing = max(.140, np.max(footprints[:2, 1]) / 2
                    + np.max(footprints[2:, 1]) / 2 + .034)
    if mode=='spaced':
        x_spacing+=.04
        y_spacing+=.04
    center = np.mean(anchors, axis=0)
    anchors = np.asarray([[center[0] + sx * x_spacing / 2,
                           center[1] + sy * y_spacing / 2]
                          for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1))])
    extents = footprints / 2 * [cosine, 1.]
    lower = np.asarray([SCENE2_SLOPE_HIGH_X_M, -SCENE2_BELT_WIDTH_M / 2]) + .010
    upper = np.asarray([SCENE2_SLOPE_LOW_X_M, SCENE2_BELT_WIDTH_M / 2]) - .010
    jitter = np.asarray([.005, .012])
    shift_min = np.max(lower + extents + jitter - anchors, axis=0)
    shift_max = np.min(upper - extents - jitter - anchors, axis=0)
    if np.any(shift_min > shift_max):
        raise ValueError("Parcel footprints do not fit four non-overlapping slope columns")
    anchors += np.clip(np.zeros(2), shift_min, shift_max)
    poses = [None] * len(assets)
    for slot, base_index in enumerate(base_indices):
        anchor = anchors[slot]
        x_m = float(anchor[0] + rng.uniform(-0.005, 0.005))
        y_m = float(anchor[1] + rng.uniform(-0.012, 0.012))
        support_point = np.asarray([x_m, y_m, slope_surface_z(x_m)], dtype=np.float64)
        base_rotation, base_height_m = _stable_asset_rotation(assets[base_index])
        # The pair shares one in-plane orientation.  A relative yaw makes the
        # upper mesh settle on an edge instead of a carton face at t=0.
        rotation = support_rotation @ base_rotation
        base_center = support_point + SCENE2_SLOPE_NORMAL_W * (base_height_m * 0.5 + 0.006)
        poses[base_index] = (
            tuple(float(value) for value in base_center),
            tuple(float(value) for value in matrix_to_quat_wxyz(rotation)),
        )
        top_index = top_for_base[base_index]
        top_rotation, top_height_m = _stable_asset_rotation(assets[top_index])
        top_center = support_point + SCENE2_SLOPE_NORMAL_W * (
            base_height_m + top_height_m * 0.5 + 0.012
        )
        poses[top_index] = (
            tuple(float(value) for value in top_center),
            tuple(float(value) for value in matrix_to_quat_wxyz(
                support_rotation @ top_rotation
            )),
        )
    return poses


def scene2_static_cuboids():
    """Return static collision geometry for later cuRobo world updates."""
    slope_center_x = 0.5 * (SCENE2_SLOPE_LOW_X_M + SCENE2_SLOPE_HIGH_X_M) + 0.015
    slope_center_z = SCENE2_BELT_TOP_Z_M + SCENE2_SLOPE_RISE_M * 0.5 - 0.026
    slope_quaternion = matrix_to_quat_wxyz(SCENE2_SLOPE_ROTATION)
    return [
        {
            "name": "conveyor_section_a",
            "center": [0.75, 0.0, SCENE2_BELT_TOP_Z_M - SCENE2_TABLE_THICKNESS_M * 0.5],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": [SCENE2_SECTION_LENGTH_M, SCENE2_BELT_WIDTH_M, SCENE2_TABLE_THICKNESS_M],
        },
        {
            "name": "conveyor_section_b",
            "center": [2.25, 0.0, SCENE2_BELT_TOP_Z_M - SCENE2_TABLE_THICKNESS_M * 0.5],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": [SCENE2_SECTION_LENGTH_M, SCENE2_BELT_WIDTH_M, SCENE2_TABLE_THICKNESS_M],
        },
        {
            "name": "feed_slope",
            "center": [slope_center_x, 0.0, slope_center_z],
            "quaternion_wxyz": [float(value) for value in slope_quaternion],
            "dimensions": [SCENE2_SLOPE_LENGTH_M, SCENE2_BELT_WIDTH_M, SCENE2_SLOPE_THICKNESS_M],
        },
        {
            "name": "slope_stop",
            "center": [
                SCENE2_SLOPE_LOW_X_M + 0.025,
                0.0,
                slope_surface_z(SCENE2_SLOPE_LOW_X_M) + 0.045,
            ],
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": [0.05, SCENE2_BELT_WIDTH_M, 0.12],
        },
        {
            "name": "robot_platform",
            "center": SCENE2_ROBOT_PLATFORM_CENTER_W.tolist(),
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": SCENE2_ROBOT_PLATFORM_SIZE_M.tolist(),
        },
        {
            "name": "robot_platform_pedestal",
            "center": SCENE2_ROBOT_PEDESTAL_CENTER_W.tolist(),
            "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "dimensions": SCENE2_ROBOT_PEDESTAL_SIZE_M.tolist(),
        },
    ]


def scene2_static_cuboids_robot():
    """Return Scene 2 static obstacles in the Piper base frame for cuRobo."""
    robot_from_world = SCENE2_ROBOT_ROTATION_W.T
    result = []
    obstacles = scene2_static_cuboids() + [
        dict(name=f"belt_surface_{index}", center=[center_x, 0., SCENE2_BELT_TOP_Z_M + .004],
             quaternion_wxyz=[1., 0., 0., 0.],
             dimensions=[SCENE2_SECTION_LENGTH_M-.02, SCENE2_BELT_WIDTH_M-.02, .008])
        for index, center_x in enumerate((.75, 2.25))
    ]
    obstacles.append(dict(name="ground", center=[0., 0., -.03],
                          quaternion_wxyz=[1., 0., 0., 0.], dimensions=[6., 6., .05]))
    for item in obstacles:
        center_w = np.asarray(item["center"], dtype=np.float64)
        rotation_w = quat_wxyz_to_matrix(item["quaternion_wxyz"])
        result.append(
            {
                **item,
                "center": (
                    robot_from_world @ (center_w - SCENE2_ROBOT_BASE_W)
                ).tolist(),
                "quaternion_wxyz": matrix_to_quat_wxyz(
                    robot_from_world @ rotation_w
                ).tolist(),
            }
        )
    return result


def scene2_layout_record():
    return asdict(scene2_layout())


def build_scene2_cfg(
    assets,
    seed,
    freeze_parcels=True,
    include_approval_camera=True,
    include_monitor_camera=True,
    track_grasp_wrench=False,
    grasp_motor_controller='position',
    grasp_force_model='legacy-combined',
):
    """Build Scene 2 geometry, with optional dynamic parcel physics."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import (
        ArticulationCfg,
        AssetBaseCfg,
        RigidObjectCfg,
        RigidObjectCollectionCfg,
        SurfaceGripperCfg,
    )
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab.actuators import ImplicitActuatorCfg

    if grasp_motor_controller not in GRIPPER_CONTROLLERS:
        raise ValueError('Unknown gripper motor controller')
    grip_torque_limit=grasp_force_profile(grasp_force_model)['virtual_joint_torque_limit_nm']

    @configclass
    class ConveyorSceneCfg(InteractiveSceneCfg):
        pass

    cfg = ConveyorSceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False)
    cfg.lazy_sensor_update = True
    robot_cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(ensure_piper_grasp_urdf()),
            fix_base=True,
            merge_fixed_joints=True,
            self_collision=False,
            collider_type="convex_hull",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=64,
                solver_velocity_iteration_count=8,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0,
                    damping=0.0,
                )
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(float(value) for value in SCENE2_ROBOT_BASE_W),
            rot=(
                math.cos(math.pi * 0.25),
                0.0,
                0.0,
                math.sin(math.pi * 0.25),
            ),
            joint_pos=dict(zip(PIPER_ARM_JOINT_NAMES, initial_arm_joints(PIPER_HOME_JOINTS))),
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                effort_limit_sim=PIPER_ACTUATOR_EFFORT_LIMIT_NM,
                velocity_limit_sim=PIPER_ACTUATOR_VELOCITY_LIMIT_RAD_S,
                stiffness=PIPER_ACTUATOR_STIFFNESS,
                damping=PIPER_ACTUATOR_DAMPING,
                armature=PIPER_ACTUATOR_ARMATURE,
                friction=PIPER_ACTUATOR_FRICTION,
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=["rq_finger_joint"],
                effort_limit=grip_torque_limit,
                effort_limit_sim=grip_torque_limit,
                velocity_limit_sim=2.0,
                stiffness=40.0,
                damping=1.0,
            ),
            "passive_gears": ImplicitActuatorCfg(
                joint_names_expr=["rq_right_outer_knuckle_joint","rq_left_inner_knuckle_joint",
                    "rq_right_inner_knuckle_joint","rq_left_inner_finger_joint","rq_right_inner_finger_joint"],
                stiffness=0.,damping=0.,effort_limit_sim=0.,
                # Only the motor is velocity controlled. Hard caps on passive
                # axes otherwise clip mimic/contact correction impulses.
                velocity_limit_sim=1000.,
            ),
        },
    )
    platform_top = (
        SCENE2_ROBOT_PLATFORM_CENTER_W[2]
        + SCENE2_ROBOT_PLATFORM_SIZE_M[2] * 0.5
    )
    if base_mount_mode()=='tabletop' and not math.isclose(platform_top, PIPER_TABLETOP_MOUNT_HEIGHT_M+SCENE2_ROBOT_BASE_W[2], abs_tol=0.006):
        raise ValueError("Piper mount height must match the tabletop surface")
    cfg.robot = robot_cfg
    from isaaclab.sensors import ContactSensorCfg
    cfg.finger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/rq_.*_inner_finger",
        update_period=0.0,
        history_length=2,
    )
    for side in ('left','right'):
        setattr(cfg,f'{side}_parcel_contacts',ContactSensorCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Robot/rq_{side}_inner_finger',
            filter_prim_paths_expr=[f'{{ENV_REGEX_NS}}/Parcel_{index:02d}' for index in range(len(assets))],
            track_contact_points=bool(track_grasp_wrench),track_friction_forces=bool(track_grasp_wrench),
            max_contact_data_count_per_prim=256 if track_grasp_wrench else 4,
            update_period=0.,history_length=2))
    cfg.ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.UsdFileCfg(usd_path=str(GRASP_ROOT/'robot_assets/local_ground.usda')),
    )

    frame_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.25, 0.28))
    belt_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.10, 0.12))
    zone_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.45, 0.34))
    slope_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.39, 0.10))
    guard_color = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.48, 0.10))
    for item in scene2_static_cuboids():
        color = (
            slope_color
            if item["name"] == "feed_slope"
            else guard_color
            if item["name"] == "slope_stop"
            else frame_color
        )
        setattr(
            cfg,
            item["name"],
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{item['name']}",
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=tuple(item["center"]), rot=tuple(item["quaternion_wxyz"])
                ),
                spawn=sim_utils.CuboidCfg(
                    size=tuple(item["dimensions"]),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=color,
                ),
            ),
        )
    for index, center_x in enumerate((0.75, 2.25)):
        setattr(
            cfg,
            f"belt_surface_{index}",
            AssetBaseCfg(
                prim_path=f"{{ENV_REGEX_NS}}/BeltSurface{index}",
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=(center_x, 0.0, SCENE2_BELT_TOP_Z_M + 0.004)
                ),
                spawn=sim_utils.CuboidCfg(
                    size=(SCENE2_SECTION_LENGTH_M - 0.02, SCENE2_BELT_WIDTH_M - 0.02, 0.008),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    visual_material=belt_color,
                ),
            ),
        )
    marker_position, marker_size = scene2_transfer_zone_marker()
    cfg.transfer_zone = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TransferZone",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=marker_position
        ),
        spawn=sim_utils.CuboidCfg(
            size=marker_size,
            visual_material=zone_color,
        ),
    )
    rigid_objects = {}
    for index, (asset, (position, quaternion)) in enumerate(
        zip(assets, initial_slope_parcel_poses(assets, seed))
    ):
        rigid_objects[f"parcel_{index:02d}"] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Parcel_{index:02d}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=position, rot=quaternion),
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(asset.usd_path),
                activate_contact_sensors=True,
                semantic_tags=[
                    ("class", "parcel"),
                    ("asset_id", asset.asset_id),
                    ("variant_id", asset.variant_id),
                ],
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=bool(freeze_parcels),
                    # Real cartons dissipate rotational energy quickly through
                    # corrugated contact patches. A modest damping term keeps
                    # a two-high stack from acquiring an artificial rigid-mesh
                    # roll during the initial gravity settle, while preserving
                    # gravity, collision response, and later belt transport.
                    angular_damping=2.0,
                    max_angular_velocity=180.0,
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=2,
                    max_depenetration_velocity=2.0,
                ),
            ),
        )
        setattr(cfg,f'parcel_{index:02d}_belt_contacts',ContactSensorCfg(
            prim_path=f'{{ENV_REGEX_NS}}/Parcel_{index:02d}',
            filter_prim_paths_expr=['{ENV_REGEX_NS}/BeltSurface0/geometry/mesh',
                '{ENV_REGEX_NS}/BeltSurface1/geometry/mesh'],
            # The conveyor samples its own three-step proof. Read these
            # sensors lazily only while a released parcel is landing.
            update_period=0.,history_length=0,max_contact_data_count_per_prim=8))
    cfg.parcels = RigidObjectCollectionCfg(rigid_objects=rigid_objects)
    cfg.rgbd_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/OverheadCamera",
        update_period=0.0,
        height=720,
        width=1280,
        data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
        colorize_semantic_segmentation=False,
        depth_clipping_behavior="zero",
        offset=CameraCfg.OffsetCfg(
            pos=tuple(float(value) for value in SCENE2_RGBD_CAMERA_W),
            rot=(0.0, 1.0, 0.0, 0.0),
            convention="ros",
        ),
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=D435_INTRINSICS,
            width=1280,
            height=720,
            clipping_range=(0.05, 4.5),
        ),
    )
    if include_monitor_camera:
        cfg.monitor_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/MonitorCamera",
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(value) for value in SCENE2_MONITOR_EYE_W),
                rot=tuple(
                    float(value)
                    for value in ros_camera_look_at_quaternion(
                        SCENE2_MONITOR_EYE_W, SCENE2_MONITOR_TARGET_W
                    )
                ),
                convention="ros",
            ),
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=MONITOR_INTRINSICS,
                width=1280,
                height=720,
                clipping_range=(0.05, 6.0),
            ),
        )
    if include_approval_camera:
        cfg.approval_top_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ApprovalTopCamera",
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            offset=CameraCfg.OffsetCfg(
                pos=tuple(float(value) for value in SCENE2_TOP_EYE_W),
                rot=tuple(
                    float(value)
                    for value in ros_camera_look_at_quaternion(
                        SCENE2_TOP_EYE_W, SCENE2_TOP_TARGET_W
                    )
                ),
                convention="ros",
            ),
            spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
                intrinsic_matrix=MONITOR_INTRINSICS,
                width=1280,
                height=720,
                clipping_range=(0.05, 6.0),
            ),
        )
    cfg.dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.88, 0.91, 1.0)),
    )
    cfg.key_light = AssetBaseCfg(
        prim_path="/World/KeyLight",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, -0.4, 2.6)),
        spawn=sim_utils.DistantLightCfg(intensity=2500.0, angle=1.0),
    )
    return cfg
