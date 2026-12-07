#!/usr/bin/env python3
"""Independent articulated-gripper Scene 2; no SurfaceGripper or suction model."""
import argparse
from pathlib import Path
import json
import math
import os
import sys
import time
import hashlib

if 'GRASP_PYTHON_SWITCH_INTERVAL_S' in os.environ:
    interval=float(os.environ['GRASP_PYTHON_SWITCH_INTERVAL_S'])
    if not math.isfinite(interval) or interval<=0.:
        raise ValueError('Positive finite Python thread switch interval required')
    sys.setswitchinterval(interval)

from isaaclab.app import AppLauncher
from isaaclab_pipeline.grasp_limits import MAX_GRASP_WIDTH_M,validate_grasp_width
from isaaclab_pipeline.grasp_materials import MATERIAL_MODELS,PAD_CONTACT_MODELS
from isaaclab_pipeline.grasp_motor_control import GRIPPER_CONTROLLERS
from isaaclab_pipeline.scene import validate_uniform_parcel_scale,parcel_relative_scales,parcel_asset_overrides
from isaaclab_pipeline.grasp_base_mount import base_mount_mode,initial_arm_joints

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--parcel-count', type=int, default=8)
parser.add_argument('--initial-arm-posture',choices=('existing','extended'),
    default='extended' if base_mount_mode()!='tabletop' else 'existing')
parser.add_argument('--parcel-scale',type=validate_uniform_parcel_scale,default=1.,
    help='Uniform physical/render/planning parcel scale; native source files remain unchanged')
parser.add_argument('--parcel-relative-scale',type=float,nargs=2,action='append',default=[],
    metavar=('INDEX','FACTOR'),help='Scale one zero-based parcel relative to parcel-scale; preserve original initial layout')
parser.add_argument('--parcel-asset-override',nargs=2,action='append',default=[],
    metavar=('INDEX','ASSET_ID'),help='Replace one zero-based seeded parcel with a named merged_assets/OBJ mesh')
parser.add_argument('--parcel-layout',choices=('stacked','spaced','spread'),default='stacked',
    help='Original stacks,40mm extra inter-column spacing, or single-layer40mm edge gaps')
parser.add_argument('--max-picks', type=int, default=8)
parser.add_argument('--max-cycles', type=int, default=0,
    help='Piper task-loop cycle limit; zero runs until picks or consecutive failure stop')
parser.add_argument('--max-empty-cycles', type=int, default=3)
parser.add_argument('--check-empty-closing-sweep',action='store_true',
    help='Legacy diagnostic: require target-disabled full empty closure; disabled by default')
parser.add_argument('--skip-first-contact-closing-sweep',action='store_true',
    help='Do not reject grasps whose pads reach a neighbour before the selected parcel')
parser.add_argument('--strict-predicted-grip-preflight',action='store_true',
    help='Legacy diagnostic gates using an estimated closed hand; default plans load after measured closure')
parser.add_argument('--opening-extra-clearance-m',type=float,default=.005,
    help='Extra clearance beyond native collision buffer for hand opening;0 keeps native checks only')
parser.add_argument('--grasp-clearance-profile',choices=('strict','simulation-relaxed','simulation-zero-gap'),default='strict',
    help='Simulation-only clearance experiment; strict preserves previous margins and all collision checks remain enabled')
parser.add_argument('--check-jaw-opening-sweep',action=argparse.BooleanOptionalAction,default=True,
    help='Extra opening geometry checks; disabling is simulation-only and retains arm path checks and open-encoder feedback')
parser.add_argument('--num-grasps',type=int,default=1024)
parser.add_argument('--grasp-input-mode',choices=('budget-batch','official-filtered-batch','official-full','official-full-fast'),default='budget-batch',
    help='Optional official filtering before batch sampling, or original full-cloud inference; default unchanged')
parser.add_argument('--planning-backend',choices=('piper','legacy'),default='piper',
    help='Piper shared complete-route compiler/reuse; legacy retains previous experimental search for comparison')
parser.add_argument('--piper-profile',choices=('source','experiment'),default='source',
    help='Source validates effective shared scheduling; experiment explicitly permits ablations')
parser.add_argument('--check-piper-profile',action='store_true',
    help='Print effective shared profile and exit before starting Isaac or loading models')
parser.add_argument('--jaw-release-search',choices=('fixed','grid'),default='fixed',
    help='Piper single-location placement by default; grid retains the previous diagnostic search')
parser.add_argument('--jaw-pregrasp-mode',choices=('source','finger-envelope'),default='source',
    help='Source15mm or articulated finger envelope plus that same source clearance; raw grasp unchanged')
parser.add_argument('--jaw-release-center-world-xy',type=float,nargs=2,default=(.42,-.16),
    help='Calibrated preferred parcel-center XY on the belt; complete source collision/landing checks still apply')
parser.add_argument('--grasp-capture-policy',choices=('source-speculative','camera-clear'),default='camera-clear',
    help='Default camera-clear waits for normal transfer to expose the view; no extra arm motion')
parser.add_argument('--grasp-ik-batch-size',type=int,default=20,
    help='Ordered analytic IK page size; later candidates remain available if earlier pages fail')
parser.add_argument('--grasp-candidate-policy',choices=('highest-top50','historical-full'),default='highest-top50',
    help='Default highest package top50; historical-full restores broad source search and package fallback')
parser.add_argument('--grasp-surface-mode',choices=('any','top-opposed'),default='top-opposed',
    help='Top approach and opposite-edge candidates only; any explicitly restores legacy side grasps')
parser.add_argument('--defer-pregrasp-trajopt',action=argparse.BooleanOptionalAction,default=True,
    help='In tiered search, try the fast approaches before deferred trajopt branches')
parser.add_argument('--disable-next-pick-planning',action='store_true',
    help='Ablation: keep early perception but plan the next movement after release')
parser.add_argument('--piper-refine-precommit',action='store_true',
    help='Piper experimental background refinement of an already checked route; disabled by default')
parser.add_argument('--piper-precommit-delivery',action='store_true',
    help='Piper experimental complete loaded proof before approach; regular asynchronous hints are default')
parser.add_argument('--piper-loaded-route-hints',action=argparse.BooleanOptionalAction,default=True,
    help='Prepare checked loaded routes during the approach, matching the Piper default')
parser.add_argument('--disable-graph-fallback',action='store_true',
    help='Ablation: use trajopt directly when the interpolated unloaded approach fails')
parser.add_argument('--max-grasp-width',type=validate_grasp_width,default=MAX_GRASP_WIDTH_M)
parser.add_argument('--robot-base-offset-world',type=float,nargs=3,default=(0.,0.,0.),
    help='Experimental base/platform translation in world metres; package and camera poses are unchanged')
parser.add_argument('--camera-eye-world',type=float,nargs=3,
    help='Explicit fixed RGB-D camera mounting experiment; default camera is unchanged')
parser.add_argument('--camera-target-world',type=float,nargs=3,default=(-.26,0.,.34))
parser.add_argument('--grasp-insertion-mode',choices=('original','backoff','bidirectional'),default='original',
    help='Original keeps learned poses unchanged; backoff and bidirectional are explicit legacy experiments')
parser.add_argument('--grasp-ranking',choices=('stability','model','learned','visible-body','contact-patch','observed-antipodal'),default='learned',
    help='Candidate order only; all physical, collision and dynamics checks stay enabled')
parser.add_argument('--closure-probe-force-n',type=float,default=10.,
    help='Initial force in selected force-model units; holding request remains125N')
parser.add_argument('--encoder-close-force-n',type=float,default=125.,
    help='Encoder-only closing request; full holding request remains125N, default unchanged')
parser.add_argument('--gripper-aperture-speed-m-s',type=float,
    help='Opt-in2F-140 aperture-rate experiment, at most0.25m/s; arm limits unchanged')
parser.add_argument('--contact-wrench-audit',action='store_true',
    help='Record contact positions and friction forces without changing grasp acceptance')
parser.add_argument('--contact-policy',choices=('gripper-state','opposed-normal','friction-cone'),default='gripper-state',
    help='Gripper-state uses encoder-only closure; other modes enable legacy force probing')
parser.add_argument('--grip-motion-policy',choices=('rigid-relative','encoder-lift'),default='rigid-relative',
    help='Simulation experiment: passive seating lift then one measured payload rebind; actual lift/release checks remain')
parser.add_argument('--lift-rise-m',type=float,default=.12,
    help='Planned pre-transport lift; actual parcel still must rise at least100mm')
parser.add_argument('--seating-clearance',action='store_true',
    help='Experimental visible-pivot height margin for encoder-lift, without changing learned grasp poses')
parser.add_argument('--gripper-controller',choices=GRIPPER_CONTROLLERS,default='position',
    help='Hybrid: position close then bounded torque hold; opening uses original PD, limits unchanged')
parser.add_argument('--gripper-force-model',choices=('legacy-combined','catalog-per-jaw'),default='legacy-combined',
    help='Catalogue model interprets125N per contact and derives virtual-joint torque from the opening Jacobian')
parser.add_argument('--loaded-pair-search',choices=('exhaustive','tiered'),default='exhaustive',
    help='Experimental tiered mode defers alternate lifts until other grasp branches have been checked')
parser.add_argument('--robot-collision-cover',choices=('aabb','convex-clipped'),default='aabb',
    help='Experimental conservative convex-hull cell clipping; physical assets and native collision buffer unchanged')
parser.add_argument('--target-pad-collision-model',choices=('conservative','source-hull','scene-source-hull'),default='conservative',
    help='Pad/source-hull refinement: target only or all parcels; non-pad/world/self checks retained')
parser.add_argument('--tactile-centering',action='store_true',
    help='Experimental single observed-span correction after stable unilateral preload feedback')
parser.add_argument('--tactile-refinement',choices=('off','span-center','pad-seat'),default='off',
    help='Experimental one-retry contact refinement; pad-seat uses measured contact positions')
parser.add_argument('--parcel-reposition',action='store_true',
    help='Experimental RGB-D-driven physical nudge after direct grasps are exhausted; never moves actor poses')
parser.add_argument('--parcel-edge-access',action='store_true',
    help='Experimental guarded top drag toward a calibrated supported edge, after direct grasps fail; requires parcel-reposition')
parser.add_argument('--parcel-edge-push',action='store_true',
    help='Experimental observed side push toward supported edge; requires parcel-reposition, separate from top drag')
parser.add_argument('--edge-goal-overhang-m',type=float,default=.025,
    help='Observed side-push goal10..25mm; does not change actual support/overhang limits')
parser.add_argument('--edge-contact-mode',choices=('tips','pad-side','loaded-tips'),default='tips')
parser.add_argument('--edge-pad-normal-force-n',type=float,default=8.,
    help='Uncalibrated pad-side contact target, not a hardware force rating')
parser.add_argument('--top-drag-hand-angle-rad',type=float,default=.7,
    help='Experimental measured two-tip angle below .65rad; default closed-tip edge access retained')
parser.add_argument('--top-drag-supported-yaw',action='store_true',
    help='Experimental spread-tip edge access permits supported planar yaw, not extra tilt')
parser.add_argument('--top-drag-normal-force-following',action='store_true',
    help='Experimental bounded normal force feedback; existing force/support/collision limits retained')
parser.add_argument('--top-drag-force-aggregation',choices=('maximum','mean'),default='maximum',
    help='Experimental mean targets total6N across two fingers, not proof of balanced contact; legacy maximum targets3N')
parser.add_argument('--top-drag-force-leveling',action='store_true',
    help='Experimental two-tip force leveling about contact pivot, maximum2deg; native checks retained')
parser.add_argument('--top-drag-normal-target-n',type=float,choices=(3.,4.),default=3.,
    help='Experimental normal load target; mean aggregation targets twice this total, default3N')
parser.add_argument('--top-drag-contact-load-feedforward',action='store_true',
    help='Experimental frozen contact-wrench compensation; PD and feedforward share the unchanged physical effort budget')
parser.add_argument('--top-drag-camera-clearance',action='store_true',
    help='Prefer collision-checked retreats with less observed-region camera occlusion')
parser.add_argument('--pusher-gravity-feedforward',action='store_true',
    help='Experimental model gravity compensation only during guarded repositioning; arm torque caps unchanged')
parser.add_argument('--recovery-gravity-hold',action='store_true',
    help='Experimental gravity-balanced measured hold during failed-contact opening/recovery; torque caps unchanged')
parser.add_argument('--reposition-prepose-distances-m',type=float,nargs='+',default=(.04,),
    help='Experimental observed push approach offsets; extra offsets do not change actual push contact or goal')
parser.add_argument('--reposition-stroke-distances-m',type=float,nargs='+',default=(.05,),
    help='Experimental ordered physical push strokes in metres; workspace/support/collision/force guards unchanged')
parser.add_argument('--contact-material-model',choices=MATERIAL_MODELS,default='legacy',
    help='Uncalibrated grasp-only contact presets; separated uses lower parcel/chute friction')
parser.add_argument('--pad-contact-model',choices=PAD_CONTACT_MODELS,default='rigid',
    help='Uncalibrated passive rubber-pad force spring; other collision materials stay rigid')
parser.add_argument('--grasp-solver-velocity-iterations',type=int,choices=(1,4,8),default=8,
    help='Numerical TGS convergence experiment only; original eight iterations remain default')
parser.add_argument('--parcel-collision-proxy',choices=('obb','convex-boxes','oriented-obb'),default='obb',
    help='Planning only: conservative source-volume covers; oriented-obb preserves one collision identity per parcel')
parser.add_argument('--collision-cover-parts',type=int,choices=(16,32,64),default=16,
    help='Maximum boxes per surrounding parcel in convex-boxes mode')
parser.add_argument('--out-dir', type=Path, required=True)
parser.add_argument('--scene-only', action='store_true')
parser.add_argument('--camera-layout-audit-json',type=Path,
    help='Explicit rendered camera/model/source-preflight diagnostic; no arm task is executed')
parser.add_argument('--material-stability-test',action='store_true',
    help='Scene-only diagnostic: measure passive parcel settling and one-second residual drift')
parser.add_argument('--finger-contact-test',action='store_true',help='Static calibration fixture only, not a parcel grasp')
parser.add_argument('--finger-fixture-width-m',type=float,default=.06,
    help='Diagnostic fixture only; never changes sorting parcels')
parser.add_argument('--closure-probe-fixture',action='store_true',help='Exercise low-force closure on the static finger fixture only')
parser.add_argument('--conveyor-drop-test',action='store_true',help='Scene-only physical drop/contact diagnostic; never a sorting-task pass')
parser.add_argument('--physics-dt', type=float, default=.002)
parser.add_argument('--hold-gui-after-run', action='store_true')
AppLauncher.add_app_launcher_args(parser)
ARGS = parser.parse_args()
from isaaclab_pipeline.grasp_alignment_profile import resolve_alignment_profile,apply_handoff_profile
try:
    PIPER_ALIGNMENT_REPORT=resolve_alignment_profile(ARGS)
    apply_handoff_profile(ARGS,PIPER_ALIGNMENT_REPORT)
except ValueError as error:
    parser.error(str(error))
if ARGS.check_piper_profile:
    print(json.dumps(PIPER_ALIGNMENT_REPORT,indent=2),flush=True)
    raise SystemExit(0)
if ARGS.camera_layout_audit_json:
    from isaaclab_pipeline.grasp_camera_audit import load_layouts
    load_layouts(ARGS.camera_layout_audit_json)
    if ARGS.scene_only:parser.error('Camera audit needs inference initialization, not --scene-only')
if not math.isfinite(ARGS.lift_rise_m) or ARGS.lift_rise_m<=0.:
    parser.error('--lift-rise-m must be finite and positive')
if ARGS.seating_clearance and ARGS.grip_motion_policy!='encoder-lift':
    parser.error('--seating-clearance requires --grip-motion-policy encoder-lift')
if ARGS.target_pad_collision_model=='scene-source-hull' and ARGS.parcel_collision_proxy=='convex-boxes':
    parser.error('Scene pad refinement requires single-identity obb or oriented-obb parcels')
if ARGS.grasp_insertion_mode=='original' and (
        ARGS.grasp_ranking!='learned' or ARGS.tactile_centering or ARGS.tactile_refinement!='off'):
    parser.error('Original prediction mode requires learned ranking and no tactile pose refinement')
if ARGS.parcel_edge_access and not ARGS.parcel_reposition:
    parser.error('--parcel-edge-access requires --parcel-reposition')
if ARGS.parcel_edge_push and (not ARGS.parcel_reposition or ARGS.parcel_edge_access):
    parser.error('--parcel-edge-push requires --parcel-reposition and excludes --parcel-edge-access')
if not math.isfinite(ARGS.top_drag_hand_angle_rad) or not 0.<=ARGS.top_drag_hand_angle_rad<=.725:
    parser.error('--top-drag-hand-angle-rad must be finite and within [0,.725]')
if (ARGS.top_drag_supported_yaw or ARGS.top_drag_normal_force_following) and (
        not ARGS.parcel_edge_access or (ARGS.top_drag_hand_angle_rad>=.65 and
        ARGS.edge_contact_mode!='loaded-tips')):
    parser.error('Supported yaw/normal following require spread-tip --parcel-edge-access')
if ARGS.top_drag_camera_clearance and not ARGS.parcel_edge_access:
    parser.error('--top-drag-camera-clearance requires --parcel-edge-access')
if ARGS.top_drag_force_aggregation!='maximum' and not ARGS.top_drag_normal_force_following:
    parser.error('--top-drag-force-aggregation mean requires normal force following')
if ARGS.top_drag_force_leveling and not ARGS.top_drag_normal_force_following:
    parser.error('--top-drag-force-leveling requires normal force following')
if ARGS.top_drag_normal_target_n!=3. and not ARGS.top_drag_normal_force_following:
    parser.error('Non-default normal target requires normal force following')
if ARGS.top_drag_contact_load_feedforward and not (
        ARGS.top_drag_force_leveling and ARGS.pusher_gravity_feedforward and ARGS.contact_wrench_audit):
    parser.error('Contact-load feedforward requires force leveling, gravity feedforward and contact-wrench audit')
if not all(math.isfinite(value) and .01<=value<=.10 for value in ARGS.reposition_stroke_distances_m):
    parser.error('--reposition-stroke-distances-m must contain values in [0.01,0.10]')
if not all(math.isfinite(value) and .02<=value<=.12 for value in ARGS.reposition_prepose_distances_m):
    parser.error('--reposition-prepose-distances-m must contain values in [0.02,0.12]')
if not math.isfinite(ARGS.edge_goal_overhang_m) or not .01<=ARGS.edge_goal_overhang_m<=.025:
    parser.error('--edge-goal-overhang-m must be within [0.01,0.025]')
if ARGS.grasp_ik_batch_size<1:
    parser.error('--grasp-ik-batch-size must be positive')
if not all(math.isfinite(value) for value in ARGS.robot_base_offset_world):
    parser.error('--robot-base-offset-world must contain finite values')
if not all(math.isfinite(value) for value in ARGS.jaw_release_center_world_xy):
    parser.error('--jaw-release-center-world-xy must contain finite values')
os.environ['GRASP_ROBOT_BASE_OFFSET_W']=json.dumps(ARGS.robot_base_offset_world)
os.environ['GRASP_PARCEL_LAYOUT']=ARGS.parcel_layout
os.environ['GRASP_INITIAL_POSTURE']=ARGS.initial_arm_posture
if not math.isfinite(ARGS.opening_extra_clearance_m) or ARGS.opening_extra_clearance_m<0.:
    parser.error('--opening-extra-clearance-m must be finite and nonnegative')
if not math.isfinite(ARGS.closure_probe_force_n) or not 0.<ARGS.closure_probe_force_n<=125.:
    parser.error('--closure-probe-force-n must be finite and in (0,125]')
if not math.isfinite(ARGS.encoder_close_force_n) or not 10.<=ARGS.encoder_close_force_n<=125.:
    parser.error('--encoder-close-force-n must be finite and in [10,125]')
if ARGS.gripper_aperture_speed_m_s is not None and (
        not math.isfinite(ARGS.gripper_aperture_speed_m_s) or not 0.<ARGS.gripper_aperture_speed_m_s<=.25):
    parser.error('--gripper-aperture-speed-m-s must be finite and in (0,0.25]')
if ARGS.gripper_force_model=='catalog-per-jaw' and ARGS.closure_probe_force_n<10.:
    parser.error('Catalogue per-jaw force requests must be at least10N')
if not math.isfinite(ARGS.finger_fixture_width_m) or not .005<=ARGS.finger_fixture_width_m<=.120:
    parser.error('--finger-fixture-width-m must be in [0.005,0.120]')
if not math.isfinite(ARGS.edge_pad_normal_force_n) or not 0.<ARGS.edge_pad_normal_force_n<=10.:
    parser.error('Pad-side normal target must stay within existing experimental10N bound')
if ARGS.edge_contact_mode!='tips' and (not ARGS.parcel_edge_access or
        not ARGS.pusher_gravity_feedforward or
        ARGS.top_drag_hand_angle_rad<(.5 if ARGS.edge_contact_mode=='loaded-tips' else .65) or
        (ARGS.top_drag_force_leveling and ARGS.edge_contact_mode!='loaded-tips')):
    parser.error('Surface edge access requires closed hand, edge access and gravity feedforward; leveling needs loaded tips')
if ARGS.edge_contact_mode=='loaded-tips' and ARGS.top_drag_force_leveling and ARGS.top_drag_hand_angle_rad>.68:
    parser.error('Loaded-tip leveling requires enough measured tip separation; command angle must not exceed .68rad')
if ARGS.tactile_centering and ARGS.tactile_refinement=='off':
    ARGS.tactile_refinement='span-center'
if ARGS.tactile_refinement!='off':
    ARGS.tactile_centering=True
    ARGS.contact_wrench_audit=True
if ARGS.contact_policy=='friction-cone':
    if ARGS.finger_contact_test:
        parser.error('Friction-cone eligibility requires parcel-filtered contact positions, not the static fixture')
    ARGS.contact_wrench_audit=True
APP = AppLauncher(ARGS).app

import cv2
import numpy as np
import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_pipeline.scene import convert_parcel_assets
from isaaclab_pipeline.scene2_conveyor import (build_scene2_cfg,SCENE2_PICKUP_MIN_B,
    SCENE2_PICKUP_MAX_B,scene2_static_cuboids_robot,SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M,
    initial_slope_parcel_poses)
from isaaclab_pipeline.geometry import camera_to_robot_extrinsic
from isaaclab_pipeline.grasp_asset import (DRIVE_JOINT, GRIPPER_JOINTS, physical_pad_centers,
    configure_mimic_constraints,configure_pad_contacts,grasp_force_profile)
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_HOME_JOINTS
from isaaclab_pipeline.grasp_contact_separation import detailed_contact_tracking_required


def main():
    out = ARGS.out_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    (out/'piper_alignment_profile.json').write_text(json.dumps(PIPER_ALIGNMENT_REPORT,indent=2)+'\n')
    if ARGS.parcel_count not in (1,8):
        raise ValueError('Use one parcel for physical grip isolation or eight for the full task')
    if ARGS.material_stability_test and (not ARGS.scene_only or ARGS.finger_contact_test or ARGS.conveyor_drop_test):
        raise ValueError('Material stability requires scene-only without contact/drop fixtures')
    if ARGS.closure_probe_fixture and not (ARGS.scene_only and ARGS.finger_contact_test):
        raise ValueError('Closure probe fixture requires --scene-only --finger-contact-test')
    if ARGS.conveyor_drop_test and (not ARGS.scene_only or ARGS.finger_contact_test):
        raise ValueError('Conveyor drop diagnostic requires --scene-only without a finger fixture')
    relative_scales=parcel_relative_scales(ARGS.parcel_relative_scale,ARGS.parcel_count)
    assets = convert_parcel_assets(8, ARGS.seed,uniform_scale=ARGS.parcel_scale,
        relative_scales=relative_scales,
        asset_overrides=parcel_asset_overrides(ARGS.parcel_asset_override,8))[:ARGS.parcel_count]
    sim = SimulationContext(SimulationCfg(dt=ARGS.physics_dt, device='cpu', gravity=(0,0,-9.81)))
    scene_cfg=build_scene2_cfg(assets, ARGS.seed, freeze_parcels=False,
        include_monitor_camera=False,track_grasp_wrench=detailed_contact_tracking_required(
            ARGS.contact_wrench_audit,ARGS.pad_contact_model),
        grasp_motor_controller=ARGS.gripper_controller,grasp_force_model=ARGS.gripper_force_model)
    if ARGS.camera_eye_world is not None:
        from isaaclab_pipeline.scene import ros_camera_look_at_quaternion
        scene_cfg.rgbd_camera.offset.pos=tuple(ARGS.camera_eye_world)
        scene_cfg.rgbd_camera.offset.rot=tuple(ros_camera_look_at_quaternion(
            ARGS.camera_eye_world,ARGS.camera_target_world))
    scene_cfg.robot.spawn.articulation_props.solver_velocity_iteration_count=ARGS.grasp_solver_velocity_iterations
    scene = InteractiveScene(scene_cfg)
    if ARGS.finger_contact_test:
        if not ARGS.scene_only:
            raise ValueError('The static finger fixture is diagnostic-only, not a sorting input')
        import xml.etree.ElementTree as ET
        import isaaclab.sim as sim_utils
        from isaaclab_pipeline.grasp_asset import URDF,link_poses
        from isaaclab_pipeline.scene2_conveyor import SCENE2_ROBOT_BASE_W,SCENE2_ROBOT_ROTATION_W
        from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
        tool=link_poses(ET.parse(URDF).getroot(),dict(zip(PIPER_ARM_JOINT_NAMES,PIPER_HOME_JOINTS)))['graspgen_base']
        position=SCENE2_ROBOT_BASE_W+SCENE2_ROBOT_ROTATION_W@(tool[:3,3]+tool[:3,:3]@np.asarray([0.,0.,.195]))
        rotation=SCENE2_ROBOT_ROTATION_W@tool[:3,:3]
        fixture=sim_utils.CuboidCfg(size=(ARGS.finger_fixture_width_m,.04,.04),collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.2,.6,.3)))
        fixture.func('/World/FingerCalibrationFixture',fixture,translation=tuple(position),
            orientation=tuple(matrix_to_quat_wxyz(rotation)))
    import omni.usd
    stage=omni.usd.get_context().get_stage()
    from isaaclab_pipeline.grasp_asset import verify_articulation_solver
    (out/'solver_iterations.json').write_text(json.dumps(verify_articulation_solver(stage,
        scene.env_prim_paths[0]+'/Robot',ARGS.grasp_solver_velocity_iterations),indent=2)+'\n')
    pad_contact=configure_pad_contacts(stage,scene.env_prim_paths[0]+'/Robot')
    (out/'pad_contact_model.json').write_text(json.dumps(pad_contact,indent=2)+'\n')
    mimics=configure_mimic_constraints(stage, scene.env_prim_paths[0]+'/Robot')
    (out/'mimic_authoring.json').write_text(json.dumps(mimics,indent=2)+'\n')
    from isaaclab_pipeline.grasp_materials import configure_contact_materials
    contact,bindings=configure_contact_materials(stage,scene.env_prim_paths[0],len(assets),
        pad_contact,ARGS.contact_material_model,pad_contact_model=ARGS.pad_contact_model)
    (out/'pad_material_bindings.json').write_text(json.dumps(bindings,indent=2)+'\n')
    (out/'contact_material.json').write_text(json.dumps(contact,indent=2)+'\n')
    sim.set_camera_view(eye=(-1.55,-1.75,1.45), target=(.35,0,.27))
    sim.reset(); scene.reset()
    robot = scene['robot']
    arm_ids=robot.find_joints(PIPER_ARM_JOINT_NAMES,preserve_order=True)[0]
    home=torch.tensor([initial_arm_joints(PIPER_HOME_JOINTS)],dtype=torch.float32)
    robot.write_joint_state_to_sim(home,torch.zeros_like(home),joint_ids=arm_ids)
    robot.set_joint_position_target(home,joint_ids=arm_ids)
    robot.set_joint_velocity_target(torch.zeros_like(home),joint_ids=arm_ids)
    robot.write_data_to_sim()
    from isaaclab_pipeline.grasp_demo_limits import demo_metadata, DEMO_POSITION_BOUND_RAD
    position_mode = demo_metadata()
    position_mode['physx_arm_position_limits_rad'] = (
        robot.data.joint_pos_limits[0,arm_ids].detach().cpu().tolist())
    (out/'joint_position_limit_mode.json').write_text(json.dumps(position_mode,indent=2)+'\n')
    if position_mode['enabled']:
        bounds = np.asarray(position_mode['physx_arm_position_limits_rad'])
        if not np.allclose(bounds, [-DEMO_POSITION_BOUND_RAD, DEMO_POSITION_BOUND_RAD], atol=.001, rtol=0.):
            raise RuntimeError('Demo PhysX arm limits do not match the planner/analytic IK model')
    from isaaclab_pipeline.grasp_initialization import initialize_parcels_after_robot_reset,robot_mount_report
    from isaaclab_pipeline.scene2_conveyor import scene2_robot_base_position
    mount=robot_mount_report(scene2_robot_base_position(ARGS.robot_base_offset_world),
        robot.data.root_pos_w[0].detach().cpu().numpy())
    (out/'robot_mount_initialization.json').write_text(json.dumps(mount,indent=2)+'\n')
    if not mount['passed']:
        raise RuntimeError('Actual robot root does not match the requested installation offset')
    initialization=initialize_parcels_after_robot_reset(scene['parcels'],
        initial_slope_parcel_poses(assets,ARGS.seed),sim.current_time_step_index)
    (out/'parcel_initialization.json').write_text(json.dumps(initialization,indent=2)+'\n')
    from isaaclab_pipeline.grasp_asset import URDF
    import xml.etree.ElementTree as ET
    source_mass=sum(float(n.get('value')) for n in ET.parse(URDF).getroot().findall('link/inertial/mass'))
    masses=robot.root_physx_view.get_masses()[0].cpu().numpy()
    physical_mass=float(masses.sum())
    assert abs(physical_mass-source_mass)<.01, 'Imported robot mass differs from its timing URDF'
    finger_id = robot.find_joints(DRIVE_JOINT)[0]
    from isaaclab_pipeline.grasp_motor_control import apply_motor_command
    from isaaclab_pipeline.grasp_runtime_signals import raise_pending_interrupt
    # Mimic joints are PhysX constraints, not independent driven fingers.
    robot.set_joint_position_target(torch.zeros((1,1)), joint_ids=finger_id)
    trace=[];active_target=None
    all_finger_ids=robot.find_joints(GRIPPER_JOINTS,preserve_order=True)[0]
    def step(count,before=None,after=None,grip_force_n=125.):
        for i in range(int(round(count*.01/ARGS.physics_dt))):
            if before is not None:
                before()
            apply_motor_command(robot,finger_id,grip_force_n,ARGS.gripper_controller,ARGS.gripper_force_model)
            scene.write_data_to_sim()
            sim.step(render=(not ARGS.headless and sim.current_time_step_index%max(1,round(.02/ARGS.physics_dt))==0))
            scene.update(ARGS.physics_dt)
            raise_pending_interrupt()
            if after is not None:
                after()
            if active_target is not None:
                q=robot.data.joint_pos[0,all_finger_ids].cpu().numpy().copy()
                v=robot.data.joint_vel[0,all_finger_ids].cpu().numpy().copy()
                force=scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
                trace.append(dict(target=float(robot.data.joint_pos_target[0,finger_id[0]]),q=q.tolist(),v=v.tolist(),forces=force.tolist()))
                if not np.isfinite(q).all() or np.max(np.abs(q))>10.:
                    (out/'finger_instability_trace.json').write_text(json.dumps(trace)+'\n')
                    raise RuntimeError('Numerically unstable finger mechanism; stop the physical test')
    initial_material_positions=scene['parcels'].data.object_link_pos_w[0].cpu().numpy().copy()
    settling_trace=[]
    def record_initial_settling():
        settling_trace.append(dict(
            time_s=float(sim.current_time_step_index*ARGS.physics_dt),
            arm_joints_rad=robot.data.joint_pos[0,arm_ids].cpu().numpy().tolist(),
            parcel_positions_world_m=scene['parcels'].data.object_link_pos_w[0].cpu().numpy().tolist(),
            parcel_velocities_world=scene['parcels'].data.object_link_vel_w[0].cpu().numpy().tolist()))
    record_initial_settling()
    step(150,after=record_initial_settling)
    points=[]
    for name in ('link2','link3','link4'):
        body=robot.find_bodies(name)[0][0]
        points.append(robot.data.body_pos_w[0,body].cpu().numpy().copy())
    upper=np.asarray(points[1])-points[0];lower=np.asarray(points[2])-points[1]
    cosine=float(np.clip(upper@lower/(np.linalg.norm(upper)*np.linalg.norm(lower)),-1.,1.))
    initial_pose=dict(requested=ARGS.initial_arm_posture,
        measured_arm_joints_rad=robot.data.joint_pos[0,arm_ids].cpu().numpy().tolist(),
        upper_forearm_bend_deg=float(np.degrees(np.arccos(cosine))),
        near_straight=cosine>.99,diagnostic_only=True)
    (out/'initial_arm_posture.json').write_text(json.dumps(initial_pose,indent=2)+'\n')
    from isaaclab_pipeline.grasp_base_mount import base_mount_mode
    if base_mount_mode()!='tabletop':
        from isaaclab_pipeline.grasp_asset import link_poses
        from isaaclab_pipeline.geometry import pose_matrix,invert_transform,matrix_to_quat_wxyz
        from isaaclab_pipeline.piper_analytic_ik import forward_suction
        q=robot.data.joint_pos[0,arm_ids].cpu().numpy()
        source_tip=link_poses(ET.parse(URDF).getroot(),dict(zip(PIPER_ARM_JOINT_NAMES,q)))['graspgen_base']
        analytic_tip=forward_suction(q)
        flange=robot.find_bodies('link6')[0][0]
        physical_root=pose_matrix(robot.data.root_pos_w[0].cpu().numpy(),robot.data.root_quat_w[0].cpu().numpy())
        physical_flange=pose_matrix(robot.data.body_pos_w[0,flange].cpu().numpy(),robot.data.body_quat_w[0,flange].cpu().numpy())
        tool_offset=np.asarray(json.loads((URDF.parent/'assembly_manifest.json').read_text())['flange_to_graspgen_base'])
        physical_tip=invert_transform(physical_root)@physical_flange@tool_offset
        errors={name:float(np.max(abs(value-source_tip))) for name,value in
            (('analytic_vs_urdf_matrix_error',analytic_tip),('physx_vs_urdf_matrix_error',physical_tip))}
        audit=dict(base_mount=base_mount_mode(),planning_root_world_up=True,**errors,
            passed=errors['analytic_vs_urdf_matrix_error']<1e-6 and errors['physx_vs_urdf_matrix_error']<.002)
        (out/'mount_fk_consistency.json').write_text(json.dumps(audit,indent=2)+'\n')
        if not audit['passed']:raise RuntimeError('Wall mount PhysX/URDF/analytic FK mismatch')
    (out/'initial_settling_trace.json').write_text(json.dumps(dict(
        diagnostic_only=True,robot_urdf=str(URDF),trace=settling_trace))+'\n')
    settled_positions=scene['parcels'].data.object_link_pos_w[0].cpu().numpy().copy()
    sim.render(); scene['rgbd_camera'].update(0., force_recompute=True)
    camera=scene['rgbd_camera']
    rgb=camera.data.output['rgb'][0].cpu().numpy()[...,:3].astype(np.uint8)
    depth=camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze().astype(np.float32)
    depth[~np.isfinite(depth)]=0
    cv2.imwrite(str(out/'rgb.png'), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));np.save(out/'depth.npy', depth)
    k=camera.data.intrinsic_matrices[0].cpu().numpy()
    params=dict(fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]),depth_encoding='metric',depth_scale=1.)
    extrinsic=camera_to_robot_extrinsic(camera.data.pos_w[0].cpu().numpy(),
        camera.data.quat_w_ros[0].cpu().numpy(),robot.data.root_pos_w[0].cpu().numpy(),
        robot.data.root_quat_w[0].cpu().numpy())
    request=dict(id='scene_smoke',rgb=str(out/'rgb.png'),depth_npy=str(out/'depth.npy'),
        camera_params=params,camera_to_robot=extrinsic,out_dir=str(out/'perception'),seed=ARGS.seed,
        workspace_bounds_robot_m=dict(min=SCENE2_PICKUP_MIN_B.tolist(),max=SCENE2_PICKUP_MAX_B.tolist()),
        static_exclusion_boxes_robot_m=scene2_static_cuboids_robot())
    (out/'perception_request.json').write_text(json.dumps(request,indent=2)+'\n')
    gripper_ids=robot.find_joints(GRIPPER_JOINTS, preserve_order=True)[0]
    records=[]
    for target in ((0., .35, .7, 0.) if ARGS.scene_only else (0.,)):
        active_target=target
        robot.set_joint_position_target(torch.tensor([[target]],dtype=torch.float32), joint_ids=finger_id)
        step(100 if ARGS.scene_only else 20)
        pads=physical_pad_centers(robot)
        records.append(dict(target_rad=target,joints_rad=robot.data.joint_pos[0,gripper_ids].cpu().numpy().tolist(),
                            pad_separation_m=float(np.linalg.norm(pads[0]-pads[1])),pad_positions_world_m=pads.tolist(),
                            finger_forces_w=scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().tolist()))
    (out/'finger_actuation_trace.json').write_text(json.dumps(trace)+'\n')
    if ARGS.material_stability_test:
        from isaaclab_pipeline.grasp_material_stability import passive_stability_report
        positions=[];velocities=[]
        for _ in range(101):
            positions.append(scene['parcels'].data.object_link_pos_w[0].cpu().numpy().copy())
            velocities.append(scene['parcels'].data.object_link_vel_w[0].cpu().numpy().copy())
            step(1)
        stability=passive_stability_report(settled_positions,np.asarray(positions),np.asarray(velocities))
        stability['initial_settling_translation_m']=np.linalg.norm(
            settled_positions-initial_material_positions,axis=1).tolist()
        stability['initial_settling_planar_translation_m']=np.linalg.norm(
            (settled_positions-initial_material_positions)[:,:2],axis=1).tolist()
        (out/'material_stability.json').write_text(json.dumps(stability,indent=2)+'\n')
    forbidden=[str(p.GetPath()) for p in stage.Traverse() if 'SurfaceGripper' in str(p.GetPath())]
    assert not forbidden
    report=dict(status='SCENE_AND_GRIPPER_ACTUATION_ONLY_NOT_TASK_SUCCESS',
        robot_base_mount=base_mount_mode(),
        parcel_layout=ARGS.parcel_layout,
        initial_stack_spacing_increment_m=.04 if ARGS.parcel_layout=='spaced' else 0.,
        initial_spread_edge_gap_m=.04 if ARGS.parcel_layout=='spread' else None,
        parcel_uniform_scale=ARGS.parcel_scale,
        parcel_relative_scales=relative_scales,
        initial_layout_uses_unmodified_dimensions=True,
        parcel_volume_ratio=ARGS.parcel_scale**3,
        native_parcel_geometry_unchanged=ARGS.parcel_scale==1. and not relative_scales,
        static_contact_fixture=ARGS.finger_contact_test,
        diagnostic_fixture_width_m=ARGS.finger_fixture_width_m if ARGS.finger_contact_test else None,
        platform_back_offset_world_y_m=SCENE2_ROBOT_PLATFORM_BACK_OFFSET_M,
        robot_base_offset_world_m=list(ARGS.robot_base_offset_world),
        closure_probe_force_n=ARGS.closure_probe_force_n,
        encoder_close_force_n=ARGS.encoder_close_force_n,
        contact_wrench_audit=ARGS.contact_wrench_audit,
        grip_motion_policy=ARGS.grip_motion_policy,
        planned_lift_rise_m=ARGS.lift_rise_m,
        observed_seating_clearance=ARGS.seating_clearance,
        contact_material_model=ARGS.contact_material_model,contact_material_calibrated=False,
        pad_contact_model=ARGS.pad_contact_model,
        contact_policy=ARGS.contact_policy,
        gripper_controller=ARGS.gripper_controller,
        gripper_force_profile=grasp_force_profile(ARGS.gripper_force_model),
        loaded_pair_search=ARGS.loaded_pair_search,
        defer_pregrasp_trajopt=ARGS.defer_pregrasp_trajopt,
        next_pick_planning_enabled=not ARGS.disable_next_pick_planning and ARGS.max_picks>1,
        unloaded_graph_fallback_enabled=not ARGS.disable_graph_fallback,
        grasp_ranking=ARGS.grasp_ranking,
        grasp_insertion_mode=ARGS.grasp_insertion_mode,
        target_pad_collision_model=ARGS.target_pad_collision_model,
        robot_collision_cover=ARGS.robot_collision_cover,
        max_grasp_width_m=ARGS.max_grasp_width,
        ground_asset=str(scene.cfg.ground.spawn.usd_path),
        ground_asset_sha256=hashlib.sha256(Path(scene.cfg.ground.spawn.usd_path).read_bytes()).hexdigest(),
        tactile_centering=ARGS.tactile_centering,
        tactile_refinement=ARGS.tactile_refinement,
        parcel_reposition=ARGS.parcel_reposition,
        edge_contact_mode=ARGS.edge_contact_mode,edge_pad_normal_force_n=ARGS.edge_pad_normal_force_n,
        top_drag_hand_angle_rad=ARGS.top_drag_hand_angle_rad,
        top_drag_supported_yaw=ARGS.top_drag_supported_yaw,
        top_drag_normal_force_following=ARGS.top_drag_normal_force_following,
        top_drag_force_aggregation=ARGS.top_drag_force_aggregation,
        top_drag_force_leveling=ARGS.top_drag_force_leveling,
        top_drag_normal_target_n=ARGS.top_drag_normal_target_n,
        top_drag_contact_load_feedforward=ARGS.top_drag_contact_load_feedforward,
        top_drag_camera_clearance=ARGS.top_drag_camera_clearance,
        pusher_gravity_feedforward=ARGS.pusher_gravity_feedforward,
        recovery_gravity_hold=ARGS.recovery_gravity_hold,
        reposition_prepose_distances_m=list(ARGS.reposition_prepose_distances_m),
        parcel_collision_proxy=ARGS.parcel_collision_proxy,
        collision_cover_parts=ARGS.collision_cover_parts,
        parcel_count=len(assets),seed=ARGS.seed,surface_gripper_prims=forbidden,
        parcel_sources=[dict(index=i,obj_path=str(asset.obj_path.resolve()),
            source_sha256=hashlib.sha256(asset.obj_path.read_bytes()).hexdigest(),
            dimensions_m=list(asset.dimensions_m),dimension_scale=list(asset.dimension_scale))
            for i,asset in enumerate(assets)],
        initial_parcel_poses_world=initial_slope_parcel_poses(assets,ARGS.seed),
        urdf_mass_kg=source_mass,physx_mass_kg=physical_mass,
        body_masses_kg=dict(zip(robot.body_names,masses.tolist())),
        mimic_constraints=mimics,mimic_actuation=records,task_closed_loop=False)
    if ARGS.closure_probe_fixture:
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        before_alignment=robot.data.joint_pos[0,arm_ids].cpu().numpy().copy()
        fixture_target=home.clone()
        for _ in range(4):
            fixture_target+=home-robot.data.joint_pos[:,arm_ids]
            robot.set_joint_position_target(fixture_target,joint_ids=arm_ids)
            step(40)
        report['fixture_arm_alignment']=dict(
            initial_joint_error_rad=float(np.max(abs(before_alignment-home[0].numpy()))),
            final_joint_error_rad=float(torch.max(abs(robot.data.joint_pos[:,arm_ids]-home))),
            setup_only_not_task_controller=True)
        probe_task=GraspSortingTask.__new__(GraspSortingTask)
        probe_task.args=ARGS
        probe_task.robot=robot;probe_task.scene=scene;probe_task.drive_ids=finger_id
        probe_task.hand_effort_limit=None;probe_task.hand_force_n=125.;probe_task.cycle_dir=out
        probe_task.step=lambda count:step(count,grip_force_n=probe_task.hand_force_n)
        _,control=probe_task.close_on_target(None)
        report['closure_probe_fixture']={key:control[key] for key in (
            'accepted','reason','elapsed_s','probe_force_n','hold_force_n')}
        if not control['accepted']:
            (out/'scene_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
            raise RuntimeError('Static low-force closure fixture did not establish opposing contact')
        steady=probe_task.command_hand(.7,.3)
        report['fixture_steady_contact']=dict(diagnostic_only=True,extra_hold_s=.3,
            per_jaw_normal_force_n=np.linalg.norm(steady[-10:].mean(0),axis=1).tolist(),
            motor_q_rad=float(robot.data.joint_pos[0,finger_id[0]]),
            motor_command_estimate_nm=float(robot.data.applied_torque[0,finger_id[0]]),
            runtime_motor_limit_nm=float(robot.data.joint_effort_limits[0,finger_id[0]]))
        from isaaclab_pipeline.grasp_motor_control import native_motor_observation
        report['fixture_steady_contact'].update(native_motor_observation(robot,finger_id[0]))
    if ARGS.conveyor_drop_test:
        from isaaclab_pipeline.grasp_conveyor import GraspConveyor,main_belt_contact_force
        from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
        from isaaclab_pipeline.scene2_conveyor import SCENE2_BELT_TOP_Z_M
        active_target=None
        index=min(3,len(assets)-1)
        quaternion=scene['parcels'].data.object_link_quat_w[0,index].cpu().numpy().copy()
        half=abs(quat_wxyz_to_matrix(quaternion))@np.asarray(assets[index].dimensions_m)/2
        initial_z=SCENE2_BELT_TOP_Z_M+float(half[2])+.016
        ids=torch.tensor([index],dtype=torch.long)
        scene['parcels'].write_object_pose_to_sim(torch.tensor(
            [[[.75,0.,initial_z,*quaternion]]],dtype=torch.float32),object_ids=ids)
        scene['parcels'].write_object_velocity_to_sim(torch.zeros((1,1,6)),object_ids=ids)
        belt=GraspConveyor(scene['parcels'],assets,ARGS.physics_dt,
            support_force=lambda i:main_belt_contact_force(scene,i))
        belt.queue(index,out,0);task=belt.tasks[0]
        for _ in range(210):
            step(1,before=belt.before_step,after=belt.after_step)
            if task['phase']=='drive' or belt.failures:
                break
        history=np.asarray(task['support_history'])
        drop=initial_z-float(scene['parcels'].data.object_link_pos_w[0,index,2])
        report['conveyor_drop_fixture']=dict(diagnostic_only=True,index=index,
            legacy_geometric_landing_would_accept=True,
            measured_drop_m=drop,force_samples=len(history),
            initial_support_forces_w=history[:3,1:].tolist(),
            landing_support_samples_time_xyz=task['support_samples'],
            contact_filter_paths=list(scene[f'parcel_{index:02d}_belt_contacts'].cfg.filter_prim_paths_expr),
            unfiltered_parcel_net_force_w=scene[f'parcel_{index:02d}_belt_contacts'].data.net_forces_w[0].tolist(),
            landed_with_physical_support=task['phase']=='drive',failures=belt.failures)
        (out/'conveyor_drop_fixture.json').write_text(json.dumps(report['conveyor_drop_fixture'],indent=2)+'\n')
        assert len(history)>=6 and np.max(abs(history[:3,1:]))<.1, 'Drop did not start with an unsupported interval'
        assert task['phase']=='drive' and not belt.failures and drop>.001, 'No physical gravity/drop/contact proof'
    (out/'scene_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    multipliers=np.asarray([1,-1,-1,-1,1,1])
    for row in records:
        q=np.asarray(row['joints_rad'])
        assert np.max(np.abs(q-q[0]*multipliers)) < .03, 'Mimic joint synchronization failed'
    if ARGS.finger_contact_test:
        if ARGS.closure_probe_fixture:
            fixture_forces=np.asarray(report['fixture_steady_contact']['per_jaw_normal_force_n'])
            pads=physical_pad_centers(robot)
            fixture_separation=float(np.linalg.norm(pads[0]-pads[1]))
        else:
            fixture_forces=np.linalg.norm(records[2]['finger_forces_w'],axis=1)
            fixture_separation=records[2]['pad_separation_m']
        assert np.count_nonzero(fixture_forces>.1)==2
        total_limit=1.16*grasp_force_profile(ARGS.gripper_force_model)['maximum_two_jaw_sum_n']
        assert fixture_forces.sum()<total_limit, 'Steady fixture force exceeds selected force model'
        assert fixture_forces.max()<145., 'Steady individual fixture force exceeds catalogue force tolerance'
        assert abs(fixture_separation-(ARGS.finger_fixture_width_m+.0075))<.003, 'Fixture contact aperture is inconsistent'
    task_error=None
    if not ARGS.scene_only:
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        task=GraspSortingTask(sim,scene,assets,out,ARGS,step)
        from isaaclab_pipeline.grasp_runtime_signals import install_interrupt_handlers
        install_interrupt_handlers()
        try:
            if ARGS.camera_layout_audit_json:
                from isaaclab_pipeline.grasp_camera_audit import run_camera_audit
                run_camera_audit(task,ARGS.camera_layout_audit_json)
            else:
                task.run()
        except Exception as error:
            if ARGS.headless or not ARGS.hold_gui_after_run:
                raise
            import traceback
            traceback.print_exc()
            task_error=error
        finally:
            task.close()
    if ARGS.hold_gui_after_run and not ARGS.headless:
        while APP.is_running():
            APP.update();time.sleep(1/60)
    if task_error is not None:
        raise task_error


if __name__=='__main__':
    from isaaclab_pipeline.grasp_runtime_signals import install_interrupt_handlers,GraspRunInterrupted
    install_interrupt_handlers()
    code=0
    try:
        main()
    except GraspRunInterrupted as error:
        import traceback
        traceback.print_exc();code=128+error.signal_number
    except BaseException:
        import traceback
        traceback.print_exc();code=1
    finally:
        # Kit may hang in Replicator shutdown after camera tests; all reports
        # are synchronous and flushed before terminating this isolated process.
        from isaaclab_pipeline.grasp_runtime_signals import received_interrupt_signal
        interrupted_by=received_interrupt_signal()
        if interrupted_by is not None:code=128+interrupted_by
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
