"""Contact-driven gripper task using the preserved Piper planning/timing APIs."""
from concurrent.futures import ThreadPoolExecutor,CancelledError
import copy
import json
import os
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET
import hashlib

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .curobo_planner import Ur10CuroboPlanner,PlannedTrajectory
from .grasp_kinematics import GraspHandKinematics,world_clearance_reports,check_finger_opening_escape
from .grasp_conveyor import GraspConveyor,main_belt_contact_force
from .grasp_contact import (opposing_contact_report,bilateral_target_contact_report,
    friction_contact_diagnostic,preload_contact_report,pad_contact_location_diagnostic)
from .grasp_materials import sensed_finger_friction_bound
from .grasp_candidates import gravity_stability_utility,observed_pad_contact,contact_visibility_report,same_failed_contact,grasp_ranking_key,insertion_backoffs,visible_body_report,observed_pad_patch,observed_sweep_support,observed_seating_clearance
from .grasp_observation import frame_depth_consistency
from .grasp_self_filter import RobotSelfGeometry,observed_payload_geometry
from .grasp_release import release_centers_world,release_center_is_safe
from .grasp_dynamics import payload_parameters
from .grasp_worker_client import GraspWorker
from .grasp_closure import ClosureProbe
from .grasp_motor_control import apply_motor_command
from .grasp_tactile_centering import contact_centering_proposal
from .grasp_recovery import oriented_recovery_goals
from .grasp_runtime_signals import raise_pending_interrupt
from .grasp_collision_cover import convex_box_cover,cached_oriented_box_cover,parcel_collision_boxes
from .grasp_progress import TaskProgress,report_progress
from .grasp_departure import sync_departure_context,departure_start_report,unloaded_curve_clear
from .lookahead import (payload_outside_camera,speculative_lift_capture_ready,
    stationary_pickup_snapshot,forecast_released_collision_box)
from .dynamics_client import (DynamicsClient,DynamicsRetimingError,source_cubic_collision_samples,
    prepare_dynamics_result,reuse_prepared_dynamics)
from .geometry import (camera_to_robot_extrinsic,pose_matrix,invert_transform,
                       matrix_to_quat_wxyz,quat_wxyz_to_matrix,camera_points_to_robot_m)
from .grasp_asset import (ROOT,URDF,DRIVE_JOINT,GRIPPER_JOINTS,PAD_LINKS,link_poses,
                         physical_pad_centers,physical_pad_collision_boxes,MIMIC_MULTIPLIERS,grasp_force_profile,GRASPGEN_DEPTH_M)
from .piper_asset import PIPER_ARM_JOINT_NAMES
from .scene2_conveyor import (SCENE2_PICKUP_MIN_B,SCENE2_PICKUP_MAX_B,
    SCENE2_BELT_TOP_Z_M,SCENE2_TRANSFER_ZONE_W,SCENE2_BELT_WIDTH_M,
    SCENE2_SLOPE_HIGH_X_M,SCENE2_SLOPE_LOW_X_M,scene2_static_cuboids_robot,
    scene2_robot_links_clear_of_slope_camera)

BILATERAL_SQUEEZE_FORCE_N=5.
BILATERAL_SQUEEZE_SAMPLES=5
RELEASE_PAD_BACKOFF_RAD=.03
RELEASE_OPENING_STALL_S=.1
# Freeing a pose-locked parcel under a real squeeze (~100N) launches it.
RELEASE_STALL_FREE_MAX_PAD_LOAD_N=25.


def one_sided_target_contact(net,left,right,body_names,target_index,threshold_n=.5):
    """Only one inner finger touches, and only the failed target: no squeeze can hold a parcel."""
    if body_names is None or len(body_names)!=len(net):return False
    loads=[]
    for side,matrix in (('left',left),('right',right)):
        rows=[index for index,name in enumerate(body_names) if f'_{side}_' in name]
        if len(rows)!=1 or matrix.shape[-2]<=target_index:return False
        if np.linalg.norm(np.delete(matrix,target_index,axis=-2),axis=-1).max(initial=0.)>threshold_n:
            return False
        target=matrix[...,target_index,:].reshape(-1,3).sum(axis=0)
        if np.linalg.norm(net[rows[0]]-target)>threshold_n:return False
        loads.append(float(np.linalg.norm(target)))
    return min(loads)<=threshold_n


def write_json(path,value):
    def encode(item):
        if isinstance(item,np.ndarray):
            return item.tolist()
        if isinstance(item,np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value,default=encode,indent=2)+'\n')


class PhysicalGraspFailure(RuntimeError):
    """Recoverable failed contact/hold; never permits empty loaded transport."""
    def __init__(self,message,local_probe_retry=False,*,extraction_failed=False):
        super().__init__(message)
        self.local_probe_retry=local_probe_retry
        self.extraction_failed=extraction_failed


class NoCheckedRecoveryError(RuntimeError):
    """No recovery geometry passed; no arm motion was started."""


class AlternateLiftSearchDeferred(RuntimeError):
    """Try other grasp branches before completing this branch's lift search."""


class BackgroundChoiceReady(Exception):
    def __init__(self,choice):self.choice=choice


class GraspSortingTask:
    def __init__(self,sim,scene,assets,out,args,step,*,load_perception=True):
        self.sim,self.scene,self.assets,self.out,self.args,self.step=sim,scene,assets,out,args,step
        from .grasp_clearance_profile import clearance_profile
        clearance=clearance_profile(getattr(args,'grasp_clearance_profile','strict'))
        contact_material=json.loads((out/'contact_material.json').read_text())
        pads=json.loads((out/'pad_material_bindings.json').read_text())
        self.motion_contact_mu=sensed_finger_friction_bound(contact_material,pads)
        self.compliant_contact_audit=(dict(ticks=0,active_contact_ticks=0,maximum_penetration_m=0.,
            maximum_allowed_penetration_m=.00375,passed=True) if
            getattr(args,'pad_contact_model','rigid')!='rigid' else None)
        self.progress=TaskProgress(out,render=None if getattr(args,'headless',True) else sim.render)
        report_progress(self,'initializing_collision_geometry')
        self.robot=scene['robot'];self.parcels=scene['parcels']
        self.robot._grasp_aperture_speed_m_s=getattr(args,'gripper_aperture_speed_m_s',None)
        self.conveyor=GraspConveyor(self.parcels,assets,args.physics_dt,
            support_force=lambda index:main_belt_contact_force(scene,index))
        self.hand_force_n=125.
        self.held_grip_active=False
        self.payload_adsorbed=False
        self.payload_latch=None
        self.adsorbed_aperture_rad=None
        self.step=lambda count:step(count,before=self.before_physics_step,after=self.after_physics_step,
            grip_force_n=self.hand_force_n)
        self.arm_ids=self.robot.find_joints(PIPER_ARM_JOINT_NAMES,preserve_order=True)[0]
        self.hand_ids=self.robot.find_joints(GRIPPER_JOINTS,preserve_order=True)[0]
        self.self_geometry=RobotSelfGeometry(URDF)
        self.drive_ids=self.robot.find_joints(DRIVE_JOINT)[0]
        self.collision_target_index=None;self.parcel_collision_covers=None
        proxy=getattr(args,'parcel_collision_proxy','obb')
        if proxy in ('convex-boxes','oriented-obb'):
            import trimesh
            self.parcel_collision_covers={}
            for index,asset in enumerate(assets):
                report_progress(self,'parcel_collision_cover',parcel_index=index,total=len(assets))
                vertices=np.asarray(trimesh.load_mesh(asset.obj_path).vertices)*.001*np.asarray(asset.dimension_scale)
                vertices-=asset.mesh_center_m
                if not np.allclose(np.ptp(vertices,axis=0),asset.dimensions_m,atol=1e-6):
                    raise ValueError('Collision source mesh differs from physical asset dimensions')
                cover=(cached_oriented_box_cover(vertices,ROOT/'robot_assets/cache/parcel_covers') if proxy=='oriented-obb' else
                    convex_box_cover(vertices,max_parts=getattr(args,'collision_cover_parts',16),padding_m=.003))
                self.parcel_collision_covers[index]=dict(source_obj=str(asset.obj_path),
                    source_sha256=hashlib.sha256(asset.obj_path.read_bytes()).hexdigest(),**cover)
            write_json(out/'parcel_collision_covers.json',dict(planning_only=True,
                gripper_native_buffer_m=clearance.sphere_buffer_m,collision_proxy=proxy,
                target_keeps_original_obb=proxy=='convex-boxes',single_target_identity_preserved=True,
                covers=self.parcel_collision_covers))
        report_progress(self,'loading_perception_models')
        self.worker=GraspWorker(out) if load_perception else None
        if self.worker is not None:write_json(out/'perception_worker_ready.json',self.worker.ready)
        report_progress(self,'initializing_curobo')
        if (clearance.name!='strict' or getattr(args,'robot_collision_cover','aabb')=='convex-clipped' or
                URDF.parent!=ROOT/'robot_assets'):
            from .grasp_config import build
            robot_config=build(cover_mode=getattr(args,'robot_collision_cover','aabb'),clearance=clearance.name)
            self.planner=Ur10CuroboPlanner(robot_config=robot_config,warmup=False)
        else:
            self.planner=Ur10CuroboPlanner(warmup=False)
        self.hand=GraspHandKinematics(self.planner)
        self.configure_pad_refiner()
        report_progress(self,'initializing_dynamics')
        self.dynamics=DynamicsClient()
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='grasp-lookahead')
        self.parameters=json.loads((ROOT/'isaaclab_pipeline/config/piper_grasp_dynamics_simulation.json').read_text())
        from .grasp_base_mount import base_mount_mode
        write_json(out/'run_configuration.json',dict(
            clearance_profile=clearance.report(),
            jaw_opening_policy=dict(collision_sweep_checked=getattr(args,'check_jaw_opening_sweep',True),
                simulation_only=True,hardware_validated=False,arm_path_checks_unchanged=True,
                open_encoder_feedback_required=True),
            robot_base_mount=base_mount_mode(),
            robot_mount_planning_convention='world-up root; physical tilt in URDF fixed joint',
            gravity_base_m_s2=self.parameters['gravity_base_m_s2'],
            arguments={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},
            arm_control_limits={key:self.parameters[key] for key in (
                'effort_limits_nm','joint_acceleration_limits_rad_s2','armature_kg_m2')},
            cpu_math_threads=dict(requested={name:os.environ.get(name) for name in
                ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')},
                actual_torch_intraop=torch.get_num_threads()),
            original_eight_acceptance_requires_eight_deliveries=True,
            native_parcel_geometry_unchanged=all(np.allclose(asset.dimension_scale,1.,rtol=0.,atol=0.)
                for asset in assets)))
        from .grasp_piper_planning import configure_planner
        configure_planner(self.planner)
        self.finished=set();self.events=[];self.cycle_dir=out;self.attached=None
        from .execution_failures import FailedExtractionRegistry
        self.source_failed_extractions=FailedExtractionRegistry()
        self.released_departure_target=None
        self.released_departure_cycle=None
        self.failed_poses=[]
        self.local_probe_retries={}
        self.contact_refinements={}
        self.reposition_observations={};self.reposition_counts={};self.reposition_events=[]
        self.reposition_workspace=None
        self.reposition_workspace_nominal=None
        self.deferred=set()
        self.deferred_retried=set()
        self.previous_arm_velocity=np.zeros(6)
        self.held_relative_reference=None
        self.last_hold_force_history=None
        self.perception_waits=[]
        self.perception_refreshes=[]
        self.pending_perception=None
        self.active_cycle=None
        self.prefetch_revision=10
        self.observed_held_geometry=None
        self.flange_id=self.robot.find_bodies('link6')[0][0]
        self.flange_to_tool=np.asarray(json.loads((URDF.parent/'assembly_manifest.json').read_text())['flange_to_graspgen_base'])
        root=ET.parse(URDF).getroot();self.jaw_angles=np.linspace(0.,.7,64)
        self.jaw_gaps=[];self.pad_z_centers=[]
        for angle in self.jaw_angles:
            links=link_poses(root,{DRIVE_JOINT:angle})
            self.jaw_gaps.append(np.linalg.norm(links[PAD_LINKS[0]][:3,3]-links[PAD_LINKS[1]][:3,3])-.0075)
            local=invert_transform(links['graspgen_base'])@links[PAD_LINKS[0]]
            self.pad_z_centers.append(float(local[2,3]))
            size=np.fromstring(root.find(f'link[@name="{PAD_LINKS[0]}"]/collision/geometry/box').get('size'),sep=' ')
            self.pad_half_extents=abs(local[:3,:3])@(size/2)
        self.jaw_gap_derivative=np.gradient(self.jaw_gaps,self.jaw_angles)
        self.hand_effort_limit=None
        self.contact_links=('graspgen_base','rq_left_inner_finger','rq_right_inner_finger',
                            'rq_left_inner_finger_pad','rq_right_inner_finger_pad')
        self.next_release_context=None
        self.ready_next_planning=None
        self.lookahead_requests=[]
        self.loaded_hint_requests=[]
        self.source_loaded_hint=None
        self.planning_executor=None
        self.planning_resources_future=None
        self.loaded_hint_executor=None
        self.loaded_hint_resources_future=None
        self.foreground_executor=(ThreadPoolExecutor(max_workers=1,thread_name_prefix='grasp-foreground')
            if load_perception and getattr(args,'planning_backend','legacy')=='piper' else None)
        self.active_foreground_cancel=None
        if (load_perception and (getattr(args,'piper_loaded_route_hints',True) or
                (getattr(args,'max_picks',1)>1 and not getattr(args,'disable_next_pick_planning',False)))):
            from .grasp_lookahead import planning_resources
            self.planning_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='grasp-next-plan')
            self.planning_resources_future=self.planning_executor.submit(planning_resources,
                self.planner.model_provenance['robot_config'])
            if getattr(args,'piper_loaded_route_hints',True):
                self.loaded_hint_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='grasp-loaded-plan')
                self.loaded_hint_resources_future=self.loaded_hint_executor.submit(planning_resources,
                    self.planner.model_provenance['robot_config'])

    def configure_pad_refiner(self):
        mode=getattr(self.args,'target_pad_collision_model','conservative')
        if mode not in ('conservative','source-hull','scene-source-hull'):
            raise ValueError('Unknown pad/target collision model')
        self.pad_refiner=None
        if mode in ('source-hull','scene-source-hull'):
            from .grasp_pad_narrowphase import SourceHullPadRefiner
            if mode=='scene-source-hull' and getattr(self.args,'parcel_collision_proxy','obb')=='convex-boxes':
                raise ValueError('Scene pad refinement requires one collision identity per parcel')
            self.pad_refiner=SourceHullPadRefiner(self.planner,self.hand,self.assets,
                refine_neighbors=mode=='scene-source-hull',
                clearance=getattr(self.args,'grasp_clearance_profile','strict'))
        self.planner.grasp_pad_refiner=self.pad_refiner

    def q(self):
        return self.robot.data.joint_pos[0,self.arm_ids].cpu().numpy().copy()

    def frame(self):
        return pose_matrix(self.robot.data.root_pos_w[0].cpu().numpy(),self.robot.data.root_quat_w[0].cpu().numpy())

    def boxes(self):
        inverse=invert_transform(self.frame());result=[]
        for i,name in enumerate(self.parcels.object_names):
            pose=inverse@pose_matrix(self.parcels.data.object_link_pos_w[0,i].cpu().numpy(),
                                    self.parcels.data.object_link_quat_w[0,i].cpu().numpy())
            result.append(dict(name=name,index=i,center=pose[:3,3].tolist(),
                quaternion_wxyz=matrix_to_quat_wxyz(pose[:3,:3]).tolist(),
                dimensions=list(self.assets[i].dimensions_m),mass_kg=self.assets[i].mass_kg))
        return result

    def sync_world(self):
        boxes=self.boxes()
        self._planner_parcel_boxes=self.collision_boxes(boxes)
        self.planner.update_world(scene2_static_cuboids_robot()+self._planner_parcel_boxes)
        sync_departure_context(self,boxes)
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        self.hand.set_angle(angle)
        refiner=getattr(self,'pad_refiner',None)
        if refiner is not None:refiner.refresh(boxes)
        return boxes

    def collision_boxes(self,boxes):
        return parcel_collision_boxes(boxes,self.parcel_collision_covers,self.collision_target_index)

    def capture(self,index,attempt=0,revision=0,cycle_dir=None):
        self.reposition_observations.clear()
        label=f'cycle_{index:03d}'+(f'_attempt_{attempt:02d}' if attempt else '')
        path=Path(cycle_dir) if cycle_dir is not None else self.out/label
        path.mkdir(parents=True,exist_ok=True)
        suffix=f'_capture_{revision:02d}' if revision else ''
        self.sim.render();camera=self.scene['rgbd_camera'];camera.update(0.,force_recompute=True)
        rgb=camera.data.output['rgb'][0].cpu().numpy()[...,:3].astype(np.uint8)
        depth=camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze().astype(np.float32)
        depth[~np.isfinite(depth)]=0
        rgb_path=path/f'rgb{suffix}.png';depth_path=path/f'depth{suffix}.npy'
        cv2.imwrite(str(rgb_path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));np.save(depth_path,depth)
        k=camera.data.intrinsic_matrices[0].cpu().numpy()
        # Only the feed chute is a pick region. A delivered parcel or the
        # open hand above the belt must not become the next highest instance.
        corners=np.asarray([[x,y,z] for x in (SCENE2_SLOPE_HIGH_X_M-.02,SCENE2_SLOPE_LOW_X_M-.025)
            for y in (-SCENE2_BELT_WIDTH_M/2,SCENE2_BELT_WIDTH_M/2)
            for z in (SCENE2_BELT_TOP_Z_M-.05,SCENE2_BELT_TOP_Z_M+.70)])
        inverse=invert_transform(self.frame())
        corners=corners@inverse[:3,:3].T+inverse[:3,3]
        request=dict(id=label+suffix,rgb=str(rgb_path),depth_npy=str(depth_path),
            simulation_time_s=float(self.sim.current_time),camera_frame=int(camera.frame[0]),
            capture_wall_monotonic_s=time.perf_counter(),
            out_dir=str(path/f'perception{suffix}'),seed=self.args.seed+index+1000*attempt,num_grasps=self.args.num_grasps,max_candidates=512,
            grasp_input_mode=getattr(self.args,'grasp_input_mode','budget-batch'),
            max_grasp_width_m=self.args.max_grasp_width,
            preserve_original_grasps=getattr(self.args,'grasp_insertion_mode','backoff')=='original',
            predict_all_instances=(getattr(self.args,'planning_backend','piper')=='piper' and
                getattr(self.args,'grasp_insertion_mode','backoff')=='original' and
                os.environ.get('GRASP_LAZY_INSTANCE_INFERENCE','1')!='1'),
            camera_params=dict(fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2]),
                               depth_encoding='metric',depth_scale=1.),
            camera_to_robot=camera_to_robot_extrinsic(camera.data.pos_w[0].cpu().numpy(),
                camera.data.quat_w_ros[0].cpu().numpy(),self.robot.data.root_pos_w[0].cpu().numpy(),
                self.robot.data.root_quat_w[0].cpu().numpy()),
            workspace_bounds_robot_m=dict(min=corners.min(0).tolist(),max=corners.max(0).tolist()),
            static_exclusion_boxes_robot_m=scene2_static_cuboids_robot())
        if getattr(self.args,'parcel_edge_access',False) or getattr(self.args,'parcel_edge_push',False):
            from .grasp_edge_access import edge_workspace_bounds
            support=next(box for box in request['static_exclusion_boxes_robot_m'] if box['name']=='feed_slope')
            up=self.frame()[:3,:3].T@np.array([0.,0.,1.])
            request['nominal_workspace_bounds_robot_m']=request['workspace_bounds_robot_m']
            request['workspace_bounds_robot_m']=edge_workspace_bounds(request['workspace_bounds_robot_m'],support,up)
            request['workspace_extension_source']='Calibrated robot-side edge; bounded35mm for observed exposed parcel geometry'
        measured=dict(zip(PIPER_ARM_JOINT_NAMES,self.q()))
        measured.update(zip(GRIPPER_JOINTS,self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy().tolist()))
        request.update(robot_exclusion_boxes_robot_m=self.self_geometry.boxes(measured),
            robot_self_filter_urdf_sha256=self.self_geometry.urdf_sha256,
            robot_self_filter_source='URDF visual/collision bounds and measured encoder joints; no simulator masks')
        observed=getattr(self,'observed_held_geometry',None)
        if self.attached is not None and observed is not None:
            tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,self.q()))
            request['robot_exclusion_boxes_robot_m'].append(dict(name='observed_held_payload',
                center=(tool[:3,3]+tool[:3,:3]@np.asarray(observed['center_ee'])).tolist(),
                dimensions=observed['dimensions'],quaternion_wxyz=matrix_to_quat_wxyz(tool[:3,:3]).tolist()))
            request.update(held_payload_observation=observed,
                robot_self_filter_source='URDF self geometry plus visible RGB-D payload envelope transformed by measured encoder FK; no simulator masks or object poses')
        self.reposition_workspace=request['workspace_bounds_robot_m']
        self.reposition_workspace_nominal=request.get('nominal_workspace_bounds_robot_m',self.reposition_workspace)
        self.reposition_capture_id=request['id']
        write_json(path/'request.json',request)
        write_json(path/f'request_capture_{revision:02d}.json',request)
        return request

    def maybe_prefetch_perception(self):
        """Use Piper's camera-clear gate while carrying, not after release."""
        if hasattr(self,'maybe_start_next_planning'):
            self.maybe_start_next_planning()
        from .grasp_loaded_hint import maybe_prestart_loaded_hint
        maybe_prestart_loaded_hint(self)
        index=getattr(self,'active_cycle',None)
        if (index is None or self.attached is None or self.worker is None or
                len(self.finished)+1>=min(self.args.max_picks,len(self.assets))):
            return
        pending=self.pending_perception
        if pending is not None:
            from .grasp_lookahead import discard_empty_lookahead_frame
            if pending.get('perception_empty') or discard_empty_lookahead_frame(pending):
                return
            if pending['valid'] or not pending['future'].done():
                return
            # Surface worker errors instead of hiding a failed early request.
            pending['future'].result()
            self.pending_perception=None
        corners=np.asarray([[x,y,z] for x in (-.5,.5)
            for y in (-.5,.5) for z in (-.5,.5)])
        observed=getattr(self,'observed_held_geometry',None)
        speculative=False
        if observed is not None:
            tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,self.q()))
            # Contact was physically accepted before this context was created.
            speculative=(getattr(self.args,'grasp_capture_policy','camera-clear')=='source-speculative' and
                (getattr(self,'_transport_ready_capture',False) or
                    speculative_lift_capture_ready(observed,tool[:3,3],1.)))
        if not speculative:
            from .grasp_capture_visibility import clear_of_pickup_view
            from .scene2_conveyor import SCENE2_SLOPE_ANGLE_RAD
            base_world=self.frame()
            camera_world=self.scene['rgbd_camera'].data.pos_w[0].cpu().numpy()
            def outside_pickup(points):
                world=np.asarray(points)@base_world[:3,:3].T+base_world[:3,3]
                return clear_of_pickup_view(world,camera_world,
                    (SCENE2_SLOPE_HIGH_X_M-.02,SCENE2_SLOPE_LOW_X_M-.025),
                    SCENE2_BELT_WIDTH_M/2,SCENE2_BELT_TOP_Z_M,SCENE2_SLOPE_ANGLE_RAD,
                    observed_bounds=getattr(self,'observed_pickup_view_bounds',None))
            observed_corners=None if observed is None else observed.get('corners_ee')
            clear_payload=(outside_pickup(np.asarray(observed_corners)@tool[:3,:3].T+tool[:3,3])
                if observed_corners is not None else False)
            if not clear_payload:
                return
            measured=dict(zip(PIPER_ARM_JOINT_NAMES,self.q()))
            measured.update(zip(GRIPPER_JOINTS,
                self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy().tolist()))
            robot_boxes=self.self_geometry.boxes(measured)
            hand_boxes=[box for box in robot_boxes if box['name'].startswith((
                'robot_self_rq_','robot_self_adapter','robot_self_coupling'))]
            if (not hand_boxes or not all(outside_pickup(
                    (corners*np.asarray(box['dimensions']))@quat_wxyz_to_matrix(box['quaternion_wxyz']).T+
                    np.asarray(box['center'])) for box in hand_boxes)):
                return
        request=self.capture(index+1,revision=self.prefetch_revision)
        self.prefetch_revision+=1
        self.pending_perception=dict(cycle=index+1,request=request,valid=True,
            capture_collision_snapshot=self.boxes(),perception_submitted_monotonic=time.perf_counter(),
            future=self.executor.submit(self.worker.request,request))
        timeline=self.pending_perception
        timeline['future'].add_done_callback(
            lambda _:timeline.setdefault('perception_done_monotonic',time.perf_counter()))
        write_json(Path(request['out_dir']).parent/'early_perception.json',dict(
            source_cycle=index,target_cycle=index+1,captured_while_carrying=True,
            carried_target=self.attached,camera_clear=not speculative,
            observed_pickup_view_bounds=getattr(self,'observed_pickup_view_bounds',None),
            pickup_view_includes_held_occluder=True,
            speculative_measured_lift=bool(speculative and not getattr(self,'_transport_ready_capture',False)),
            speculative_contact_latched=bool(speculative and getattr(self,'_transport_ready_capture',False)),
            capture_stage=('transport_ready_before_lift' if getattr(self,'_transport_ready_capture',False)
                else 'during_loaded_motion'),
            robot_and_observed_payload_filtered=speculative,request_id=request['id'],
            simulation_time_s=float(self.sim.current_time)))
        report_progress(self,'early_next_perception_started',target_cycle=index+1)
        if hasattr(self,'maybe_start_next_planning'):
            self.maybe_start_next_planning()

    def prefetch_transport_ready_frame(self):
        """Camera lead; grasp and loaded-route checks already passed."""
        if (os.environ.get('GRASP_CONTACT_LOOKAHEAD','1')!='1' or
                getattr(self,'attached',None) is None or
                not getattr(self,'payload_adsorbed',False) or
                getattr(self,'next_release_context',None) is None or
                getattr(self.args,'grasp_capture_policy','camera-clear')!='source-speculative'):
            return
        self._transport_ready_capture=True
        try:self.maybe_prefetch_perception()
        finally:self._transport_ready_capture=False

    def maybe_start_next_planning(self):
        from .grasp_lookahead import SourceLookaheadDispatch
        if (getattr(self,'attached',None) is None or
                getattr(self,'planning_executor',None) is None or
                getattr(self.args,'disable_next_pick_planning',False)):
            return
        dispatch=SourceLookaheadDispatch(self)
        if not dispatch.submit_sensor_pending_snapshot(self.active_cycle):
            dispatch._submit_next_pick_if_ready(self.active_cycle)

    def submit_next_planning_snapshot(self,context,prefetched,current):
        pending=getattr(self,'pending_perception',None)
        from .grasp_lookahead import detached_snapshot,plan_next_snapshot
        boxes=copy.deepcopy(current)
        frame=self.frame()
        forecast=None
        belt_top=max(box['center'][2]+float(abs(quat_wxyz_to_matrix(box['quaternion_wxyz'])[2])@
            (np.asarray(box['dimensions'])/2)) for box in scene2_static_cuboids_robot()
            if box['name'].startswith('belt_surface_'))
        for box in boxes:
            if box['index']==self.attached:
                box.update(center=context['object_pose'][:3,3].tolist(),
                    quaternion_wxyz=matrix_to_quat_wxyz(context['object_pose'][:3,:3]).tolist())
                if os.environ.get('GRASP_SETTLED_RELEASE_PROPOSAL','1')=='1':
                    from .grasp_release import settled_release_proposal
                    predicted,forecast=settled_release_proposal(box,frame,SCENE2_BELT_TOP_Z_M)
                else:
                    predicted,forecast=forecast_released_collision_box(box,0.,
                        belt_top,np.zeros(3),0.)
                box.update(predicted)
        directory=Path(pending['request']['out_dir']).parent/f"next_plan_{pending['request']['id']}"
        cancel=threading.Event()
        snapshot=detached_snapshot(self,context['joints'],boxes,frame,directory,cancel)
        from .grasp_lookahead import after_release_retry_snapshot
        after_release_retry_snapshot(snapshot)
        snapshot.finished.add(self.attached)
        snapshot.released_departure_target=self.parcels.object_names[self.attached]
        snapshot.active_cycle=pending['cycle']
        snapshot.released_departure_cycle=pending['cycle']
        pending.update(planning_cancel=cancel,planning_directory=str(directory),
            planning_submitted_monotonic=time.perf_counter())
        from concurrent.futures import Future
        pending['initial_plan_future']=Future()
        from .grasp_lookahead import profiled_call
        pending['planning_future']=self.planning_executor.submit(profiled_call,'GRASP_PROFILE_LOOKAHEAD',
            directory/'cpu_profile.json',plan_next_snapshot,
            self.planning_resources_future,snapshot,pending,self.executor,self.worker)
        for future in (pending['initial_plan_future'],pending['planning_future']):
            future.add_done_callback(
                lambda _:pending.setdefault('planning_ready_monotonic',time.perf_counter()))
        self.lookahead_requests.append(pending)
        write_json(directory/'submission.json',dict(cycle=pending['cycle'],
            submitted_while_carrying=self.attached is not None,release_joints=context['joints'],
            released_object_forecast=forecast,
            belt_support_top_robot_m=belt_top,
            immutable_state=True,private_planner=True,private_dynamics=True))

    def refresh_confirmed_lift_perception(self):
        pending=getattr(self,'pending_perception',None)
        if pending is None or not pending['valid']:
            return
        future=pending.get('planning_future')
        initial=pending.get('initial_plan_future')
        ready=initial if initial is not None and initial.done() else future
        if ready is not None and ready.done() and ready.exception() is None and ready.result()['choice'] is not None:
            return
        pending['valid']=False
        if 'planning_cancel' in pending:
            pending['planning_cancel'].set()
        request=self.capture(pending['cycle'],revision=self.prefetch_revision)
        self.prefetch_revision+=1
        self.pending_perception=dict(cycle=pending['cycle'],request=request,valid=True,
            capture_collision_snapshot=self.boxes(),
            future=self.executor.submit(self.worker.request,request))
        write_json(Path(request['out_dir']).parent/'confirmed_lift_perception_refresh.json',dict(
            superseded_request=pending['request']['id'],replacement_request=request['id'],
            reason='Confirmed physical lift exposes a newer view before transport',
            simulation_time_s=float(self.sim.current_time),old_search_cancel_requested='planning_cancel' in pending))

    def adopt_next_planning(self,index,attempt):
        pending=getattr(self,'ready_next_planning',None)
        if pending is None or pending['cycle']!=index or attempt:
            return None
        future=pending['planning_future'];began=time.perf_counter();steps=0
        report=dict(adopted=False,cycle=index)
        try:
            # Unfinished speculative work races actual-state selection;
            # adoption only consumes completed, checked results.
            if not future.done():
                initial=pending.get('initial_plan_future')
                if initial is not None and initial.done():
                    future=initial
                    report['initial_checked_hint_used']=True
                else:
                    from .grasp_piper_planning import enabled
                    if enabled(self):
                        report['reason']='background_pending_foreground_selection'
                        return None
                    pending['planning_cancel'].set();future.cancel()
                    self.ready_next_planning=None
                    report['reason']='background_not_ready_nonblocking'
                    return None
            self.ready_next_planning=None
            try:
                result=future.result()
            except Exception as error:
                report.update(reason='background_planner_error',error=str(error));return None
            report.update(background_wall_s=result['wall_s'],records=result['records'])
            report.update(predicted_release_joints=result['release_joints'],
                actual_release_joints=self.q(),actual_collision_boxes=self.boxes(),
                actual_hand_angle_rad=float(self.robot.data.joint_pos[0,self.drive_ids[0]]))
            choice=result['choice']
            if choice is None:
                report['reason']='no_background_choice';return None
            if 'planning_cancel' in pending:pending['planning_cancel'].set()
            if choice.get('planning_implementation')=='PiperSelectionRuntime':
                from .grasp_source_planning import source_contact_blacklisted
                if source_contact_blacklisted(choice['pose'],self.failed_poses):
                    report['reason']='failed_contact_area';return None
            released={box['name'] for box in self.boxes() if box['index'] in self.finished}
            if not stationary_pickup_snapshot(result['boxes'],self.boxes(),released):
                report['reason']='pickup_geometry_changed';return None
            if not np.allclose(result['frame'],self.frame(),atol=1e-6,rtol=0.):
                report['reason']='robot_frame_changed';return None
            bound_response=result['response']
            if 'target_mask_indices' in choice:
                bound_response=dict(bound_response,target_mask_indices=choice['target_mask_indices'])
            from .grasp_handoff_observation import observation_handoff
            if not observation_handoff(self,result,bound_response,report):
                report['reason']='selected_observation_stale';return None
            from .grasp_loaded_hint import prestart_loaded_hint
            prestart_loaded_hint(self,result)
            from .grasp_open_overlap import start_open_overlap,finish_open_overlap
            from .grasp_parallel_opening import may_defer_opening
            parallel_opening=may_defer_opening(self,choice)
            opening_choice=None
            if parallel_opening:
                self.sync_world()
                self.hand.set_angle(0.)
                start_ready=True
            else:
                opening_pending=start_open_overlap(self,choice,result['response'])
                try:
                    start_ready=self.prepare_pick_start()
                finally:
                    opening_choice=finish_open_overlap(self,opening_pending)
            if not start_ready:
                report['reason']='actual_start_recovered';return None
            if opening_choice is not None:
                opening_response=dict(result['response'])
                if 'target_mask_indices' in opening_choice:
                    opening_response['target_mask_indices']=opening_choice['target_mask_indices']
                if self.observation_current(opening_response,result['request']):
                    choice=opening_choice
                    report['opening_overlap_replacement']=True
            target=next(box for box in self.boxes() if box['index']==choice['target']['index'])
            refiner=getattr(self,'pad_refiner',None)
            if refiner is not None:refiner.set_target(target)
            # A forecast is never authority to execute. Reanchor the unloaded
            # approach and validate its actual world before adopting the hint.
            positions=np.asarray(choice['pregrasp'].positions,dtype=float).copy()
            source_handoff=choice.get('planning_implementation')=='PiperSelectionRuntime'
            if source_handoff:
                import copy
                approach=copy.copy(choice['pregrasp'])
                release_error=float(np.max(abs(self.q()-result['release_joints'])))
                report['measured_start_joint_error_rad']=release_error
                if release_error>.04:
                    report['reason']='source_release_reference_changed';return None
                from .grasp_batch_approach import actual_departure_shortcut
                shortcut_report={}
                shortcut=actual_departure_shortcut(self,approach,choice['contact'],shortcut_report)
                report['actual_direct_departure']=shortcut_report
                if shortcut is not None:
                    approach,contact=shortcut
                    choice=dict(choice,contact=contact)
                    positions=np.asarray(approach.positions).copy()
                reference=None
                if release_error>.005:
                    from .command_continuity import continuous_reference_snapshot
                    reference=continuous_reference_snapshot(PIPER_ARM_JOINT_NAMES,positions,self.q(),
                        self.robot.data.joint_pos_target[0,self.arm_ids].cpu().numpy(),
                        self.robot.data.joint_vel_target[0,self.arm_ids].cpu().numpy())
                if release_error>.005 and reference is None:
                    positions[0]=self.q();approach.positions=positions
                report['actual_curve_precheck_skipped']='shared_complete_approach_is_authoritative'
                checked,proof=self.planner.checked_complete_approach(approach,choice['contact'],
                    getattr(self.planner,'release_departure_obstacle',None),(),'natural',
                    measured_start=self.q(),speed=5.)
                report['source_complete_approach_handoff']=proof
                if checked is None:
                    report['reason']='source_complete_approach_rejected';return None
                if reference is not None:
                    from .command_continuity import bind_checked_reference
                    checked.command_start_reference=bind_checked_reference(reference,np.vstack(
                        [checked.positions,choice['contact'].positions[1:]]),proof)
                adopted_approach=checked;positions=np.asarray(checked.positions)
            else:
                positions[0]=self.q()
                contact_curve=source_cubic_collision_samples(choice['contact'].positions,interpolation='natural')
                if not all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,contact_curve)):
                    report['reason']='actual_contact_invalid';return None
                approach_curve=source_cubic_collision_samples(positions,interpolation='natural')
                if (not unloaded_curve_clear(self,approach_curve) or
                        not self.planner.check_source_joint_limits(PIPER_ARM_JOINT_NAMES,positions)['passed']):
                    began_repair=time.perf_counter()
                    repair=self.joint_path(self.q(),positions[-1])
                    report.update(actual_departure_repair_status=str(repair.status),
                        actual_departure_repair_wall_s=time.perf_counter()-began_repair)
                    if not repair.success:
                        report['reason']='actual_departure_repair_failed';return None
                    positions=np.asarray(repair.positions,dtype=float).copy()
                    if (not unloaded_curve_clear(self,
                            source_cubic_collision_samples(positions,interpolation='natural')) or
                            not self.planner.check_source_joint_limits(PIPER_ARM_JOINT_NAMES,positions)['passed']):
                        report['reason']='repaired_actual_departure_invalid';return None
                adopted_approach=PlannedTrajectory(True,'ACTUAL_START_REANCHORED_LOOKAHEAD',tuple(PIPER_ARM_JOINT_NAMES),
                    positions=positions,selected_goal=positions[-1])
            safe,_=self.closing_sweep_clear(choice['contact'].positions[-1],target['name'])
            if not safe:
                report['reason']='actual_closing_sweep_invalid';return None
            from .grasp_piper_planning import enabled,revalidate_preflight
            deferred_loaded=bool(choice.get('planning_implementation')=='PiperSelectionRuntime' and
                not choice.get('loaded_transfer_preflight'))
            if enabled(self) and deferred_loaded:
                passed,status=True,'source_async_loaded_hint_during_approach'
            elif enabled(self):
                passed,status=revalidate_preflight(self,choice,target)
                report['loaded_search_reused_without_replanning']=True
            else:
                passed,status=self.preflight_loaded_transfer(choice['contact'].positions[-1],target,choice['width'])
            report['actual_loaded_preflight']=status
            if not passed:
                report['reason']='actual_loaded_preflight_invalid';return None
            choice=dict(choice,target=target,
                pregrasp=adopted_approach,
                loaded_transfer_preflight=(None if deferred_loaded else
                    str(self.cycle_dir/'loaded_transfer_preflight.json')))
            if parallel_opening:
                from .grasp_parallel_opening import prove_opening_departure
                certificate=prove_opening_departure(self,choice)
                report['parallel_opening']=certificate
                if certificate['passed']:
                    choice['parallel_opening_certificate']=certificate
                else:
                    self.open_empty_hand('parallel_opening_fallback')
                    if not self.observation_current(bound_response,result['request']):
                        report['reason']='opening_fallback_observation_changed';return None
                    checked,proof=self.planner.checked_complete_approach(choice['pregrasp'],choice['contact'],
                        getattr(self.planner,'release_departure_obstacle',None),(),'natural',
                        measured_start=self.q(),speed=5.)
                    report['opening_fallback_actual_curve']=proof
                    if checked is None:
                        report['reason']='opening_fallback_curve_rejected';return None
                    choice['pregrasp']=checked
            report.update(adopted=True,reason='actual_world_revalidated',
                source_directory=result['directory'],actual_start_joints=self.q())
            return choice
        finally:
            report.update(wait_and_validation_wall_s=time.perf_counter()-began,wait_physics_steps=steps)
            cache=getattr(getattr(self,'planner',None),'jaw_closing_cache_stats',None)
            if isinstance(cache,dict):report['closing_sweep_cache']=dict(cache)
            write_json(self.cycle_dir/'next_planning_adoption.json',report)

    def receive_perception(self,request,future=None):
        if self.attached is not None:
            raise RuntimeError('Blocking perception receive is only valid after physical release')
        future=future if future is not None else self.executor.submit(self.worker.request,request)
        began=time.perf_counter();steps=0
        if not future.done():
            self.hold_arm_target()
        try:
            while not future.done():
                if time.perf_counter()-began>75.:
                    raise TimeoutError('Perception did not finish while simulation remained active')
                self.step(1);steps+=1
            return future.result()
        finally:
            self.perception_waits.append(dict(request_id=request['id'],out_dir=request['out_dir'],
                wall_s=time.perf_counter()-began,simulation_s=steps*round(.01/self.args.physics_dt)*self.args.physics_dt,
                steps=steps,future_completed=future.done(),physics_continued=True))
            write_json(self.out/'perception_waits.json',self.perception_waits)

    def observation_current(self,response,request):
        from .grasp_scene_candidates import observed_pixel_selection
        with np.load(Path(response['predictions']).parent/'observed_instances.npz',allow_pickle=False) as obs:
            pixels=obs['pixels'][observed_pixel_selection(obs,response.get('target_mask_indices'))]
        reference=np.load(request['depth_npy'],allow_pickle=False)
        self.sim.render();camera=self.scene['rgbd_camera'];camera.update(0.,force_recompute=True)
        current=camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze()
        report=frame_depth_consistency(reference,current,pixels)
        report.update(captured_camera_frame=request.get('camera_frame'),checked_camera_frame=int(camera.frame[0]),
            captured_simulation_s=request.get('simulation_time_s'),checked_simulation_s=float(self.sim.current_time))
        rank=response['metadata']['selected_instance_rank']
        write_json(self.cycle_dir/f'perception_freshness_rank_{rank}.json',report)
        return report['passed']

    def acquire_choice(self,index,attempt,prefetch=None):
        from .grasp_foreground import ForegroundSnapshotStale
        from .grasp_piper_planning import await_existing_next_plan
        await_existing_next_plan(self,index,attempt)
        choice=GraspSortingTask.adopt_next_planning(self,index,attempt)
        if choice is not None:
            return choice
        for revision in range(3):
            request=(json.loads((self.cycle_dir/'request.json').read_text()) if prefetch is not None
                else self.capture(index,attempt,revision))
            response=self.receive_perception(request,prefetch);prefetch=None
            stale=False;base_request=request
            from .grasp_piper_planning import enabled,PlanningPassBudget
            pass_budget=PlanningPassBudget() if enabled(self) else None
            self.planning_pass_budget=pass_budget
            instance_passes=1 if response['metadata'].get('all_instances_predicted',False) else response['metadata']['distinct_instance_count']
            for rank in range(instance_passes):
                budget_records=[]
                if pass_budget is not None and pass_budget.exhausted(budget_records):
                    write_json(self.cycle_dir/'planning_pass_budget.json',budget_records)
                    break
                if rank:
                    request=dict(base_request,instance_rank=rank,
                        out_dir=base_request['out_dir']+f'_rank_{rank}')
                    model_started=time.perf_counter()
                    response=self.receive_perception(request)
                    if pass_budget is not None:
                        pass_budget.exclude_model_wait(time.perf_counter()-model_started)
                if not self.observation_current(response,request):
                    # One falling/deferred parcel must not prevent checking
                    # the other independently observed, stable instances.
                    stale=True
                    continue
                if not self.prepare_pick_start():
                    stale=True
                    break
                try:
                    if getattr(self,'foreground_executor',None) is not None:
                        from .grasp_foreground import select_foreground
                        choice=select_foreground(self,response,request)
                    else:choice=self.select(response)
                except BackgroundChoiceReady as ready:return ready.choice
                except ForegroundSnapshotStale:
                    stale=True;break
                if choice is not None:
                    from .grasp_piper_planning import cancel_superseded_planning
                    cancel_superseded_planning(self,index)
                    return choice
            if not stale:
                return None
            self.perception_refreshes.append(dict(cycle=index,physical_attempt=attempt,
                capture_revision=revision,reason='Depth changed or checked start recovery moved the hand; recapture without a grasp attempt'))
            write_json(self.out/'perception_refreshes.json',self.perception_refreshes)
        raise RuntimeError('Pick scene kept moving through three fresh RGB-D captures; stop safely')

    def prepare_pick_start(self):
        report_progress(self,'checking_measured_pick_start')
        started=time.perf_counter();timing={}
        try:
            phase=time.perf_counter()
            if abs(float(self.robot.data.joint_pos[0,self.drive_ids[0]]))>.005:
                self.open_empty_hand('pick_start_open')
            timing['hand_open_feedback_wall_s']=time.perf_counter()-phase
            phase=time.perf_counter();self.sync_world()
            timing['world_sync_wall_s']=time.perf_counter()-phase
            phase=time.perf_counter()
            clear,status=self.planner.check_state(PIPER_ARM_JOINT_NAMES,self.q())
            timing['start_state_check_wall_s']=time.perf_counter()-phase
            if clear:return True
            phase=time.perf_counter();context=departure_start_report(self)
            timing['release_departure_check_wall_s']=time.perf_counter()-phase
            if context['search_allowed']:
                write_json(self.cycle_dir/'release_departure_start.json',context)
                return True
            write_json(self.cycle_dir/'start_recovery_request.json',dict(status=str(status),
                reason='Current measured start is invalid after physics advanced'))
            phase=time.perf_counter();self.recover_failed_grasp()
            timing['recovery_wall_s']=time.perf_counter()-phase
            return False
        finally:
            timing['total_wall_s']=time.perf_counter()-started
            rows=self.__dict__.setdefault('pick_start_timing_rows',[])
            rows.append(dict(cycle_dir=str(getattr(self,'cycle_dir','')),**timing))
            if getattr(self,'out',None) is not None:
                write_json(self.out/'pick_start_timings.json',rows)

    def before_physics_step(self):
        self.conveyor.before_step()

    def after_physics_step(self):
        self.conveyor.after_step()
        if self.compliant_contact_audit is None:return
        from .grasp_contact_separation import observe_finger_separation
        audit=self.compliant_contact_audit
        try:
            row=observe_finger_separation(self.scene,self.args.physics_dt)
        except Exception as error:
            audit.update(passed=False,measurement_error=str(error))
            write_json(self.out/'compliant_contact_audit.json',audit)
            self.stop_arm()
            raise
        audit['ticks']+=1
        audit['active_contact_ticks']+=int(row['active_contacts']>0)
        if row['maximum_penetration_m']>audit['maximum_penetration_m']:
            audit.update(maximum_penetration_m=row['maximum_penetration_m'],worst_observation=row,
                worst_physics_tick=int(self.sim.current_time_step_index))
        if row['maximum_penetration_m']>audit['maximum_allowed_penetration_m']:
            audit['passed']=False
            write_json(self.out/'compliant_contact_audit.json',audit)
            self.stop_arm()
            raise RuntimeError('Native finger contact penetration exceeds experimental pad thickness bound')

    def check_held_arm_drift(self,reference_q,stage,tolerance_rad=.05):
        """Before lift the arm only holds; a displaced arm sweeps the carried parcel into neighbours."""
        q=self.q();drift=float(np.max(np.abs(q-np.asarray(reference_q))))
        trace=self.__dict__.setdefault('held_arm_drift_trace',[])
        trace.append(dict(stage=stage,sim_time_s=float(self.sim.current_time),q=q.tolist(),max_drift_rad=drift))
        if drift>tolerance_rad:
            write_json(self.cycle_dir/'held_arm_drift.json',dict(stage=stage,tolerance_rad=tolerance_rad,
                reference_q=np.asarray(reference_q).tolist(),trace=trace))
            raise PhysicalGraspFailure(f'Arm displaced {drift:.3f} rad while holding before lift ({stage})')
        return drift

    def begin_payload_adsorb(self,target_index,*,bilateral_contact):
        """Engage the requested ideal latch only after measured bilateral contact."""
        import omni.usd
        from .grasp_payload_latch import PhysicalPayloadLatch
        if getattr(self,'payload_adsorbed',False):
            raise RuntimeError('A payload is already latched')
        flange_path=self.robot.root_physx_view.link_paths[0][self.flange_id]
        parcel_path=self.parcels.root_physx_view.prim_paths[int(target_index)]
        flange=pose_matrix(self.robot.data.body_pos_w[0,self.flange_id].cpu().numpy(),
            self.robot.data.body_quat_w[0,self.flange_id].cpu().numpy())
        parcel=pose_matrix(self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy(),
            self.parcels.data.object_link_quat_w[0,target_index].cpu().numpy())
        latch=PhysicalPayloadLatch(omni.usd.get_context().get_stage(),
            self.scene.env_prim_paths[0]+'/PayloadLatch')
        report=latch.engage(flange_path,parcel_path,flange,parcel,bilateral_contact)
        self.payload_latch=latch
        self.attached=int(target_index)
        self.held_relative_reference=self.physical_carried_relative()
        self.payload_adsorbed=True
        # Stop force-closing into a locked parcel; hold the measured aperture.
        self.hold_adsorbed_aperture()
        write_json(self.cycle_dir/'payload_latch.json',report)

    def hold_adsorbed_aperture(self):
        """Position-hold the closed aperture after adsorb (no grind into locked payload)."""
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        if not np.isfinite(angle):
            raise RuntimeError('Nonfinite aperture while starting payload adsorb')
        self.adsorbed_aperture_rad=float(np.clip(angle,0.,.7))
        self.held_grip_active=True
        self.hand_force_n=float(getattr(self.args,'encoder_close_force_n',125.))
        self.robot._grasp_motor_mode_override='position'
        self.robot.set_joint_position_target(
            torch.tensor([[self.adsorbed_aperture_rad]],dtype=torch.float32),joint_ids=self.drive_ids)

    def end_payload_adsorb(self):
        latch=getattr(self,'payload_latch',None)
        if latch is not None:
            latch.release()
        self.payload_latch=None
        self.payload_adsorbed=False
        self.adsorbed_aperture_rad=None

    def command_hand(self,target,seconds,contact_target=None):
        self.robot.set_joint_position_target(torch.tensor([[target]],dtype=torch.float32),joint_ids=self.drive_ids)
        forces=[]
        for _ in range(round(seconds/.01)):
            self.update_hand_force_limit()
            self.step(1)
            if contact_target is None:
                value=self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
            else:
                value=np.asarray([self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                    0,0,contact_target].cpu().numpy().copy() for side in ('left','right')])
            if not np.isfinite(value).all():
                raise RuntimeError('Nonfinite physical hand contact forces')
            forces.append(value)
        if target==0.:
            self.hand_force_n=125.
        return np.asarray(forces)

    def position_empty_hand(self,target,label,*,allow_checked_intermediate=False):
        """Event-driven empty-hand positioning, never an object-closing command."""
        intermediate=target not in (0.,.7)
        if (not np.isfinite(target) or not 0.<=target<=.7 or
                (intermediate and not allow_checked_intermediate) or getattr(self,'attached',None) is not None):
            raise RuntimeError('Empty-hand positioning requires an unloaded gripper and an endpoint target')
        clearance=None
        if intermediate:
            clearance=self.empty_closing_sweep_at(self.q())
            if not clearance['passed']:
                raise NoCheckedRecoveryError('Intermediate empty-hand target lacks a checked closing sweep')
        from .grasp_motor_control import empty_hand_actuation_timeout
        start=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        timeout=empty_hand_actuation_timeout(start,target,getattr(self.robot,'_grasp_aperture_speed_m_s',None))
        from .grasp_hand_progress import HandProgressWatchdog
        watchdog=HandProgressWatchdog(start,target,timeout)
        steps=int(np.ceil(watchdog.maximum_s/.01))
        trace=[];passed=False;diagnostics=[]
        def diagnostic(elapsed):
            from .grasp_motor_control import native_motor_observation
            row=dict(time_s=elapsed)
            try:
                row.update(native_motor_observation(self.robot,self.drive_ids[0]))
                row['finger_net_forces_w_n']=self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy()
                row['selected_parcel_contact_forces_w_n']={side:
                    self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[0].cpu().numpy()
                    for side in ('left','right')}
            except (AttributeError,KeyError,TypeError) as error:
                row['unavailable']=str(error)
            diagnostics.append(row)
        try:
            for step in range(steps+1):
                actual=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                trace.append(dict(time_s=step*.01,motor_angle_rad=actual))
                if not np.isfinite(actual):raise RuntimeError('Nonfinite empty-hand encoder')
                if abs(actual-target)<=.005:
                    self.hand.set_angle(actual);passed=True;return actual
                if watchdog.expired(step*.01,actual):
                    diagnostic(step*.01)
                    break
                if step==0 or step==int(np.ceil(timeout/.01)):
                    diagnostic(step*.01)
                if step<steps:self.command_hand(target,.01)
            raise NoCheckedRecoveryError('Empty gripper did not reach its endpoint before actuation timeout')
        finally:
            write_json(self.cycle_dir/f'{label}_hand_position.json',dict(target_rad=target,passed=passed,
                tolerance_rad=.005,actuation_timeout_s=steps*.01,trace=trace,
                nominal_actuation_timeout_s=timeout,maximum_progress_extension_s=.6,
                timeout_source='Motor travel allowance; extend only for measured progress within a hard cap',
                encoder_progress_last_time_s=watchdog.last_progress_s,drive_diagnostics=diagnostics,
                intermediate_closing_sweep=clearance,
                scope='Measured empty-hand completion; joint and force limits unchanged'))

    def released_parcel_opening(self):
        """Finish the release-commanded opening away from the parcel it just let go.

        Only the just-released parcel may be excluded, and only once measured pad
        forces show the fingers already separated; every other obstacle still counts.
        """
        name=getattr(self.planner,'release_departure_obstacle',None)
        if name is None or getattr(self,'attached',None) is not None:return None
        forces=[float(np.linalg.norm(self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
            0,0].cpu().numpy(),axis=-1).max()) for side in ('left','right')]
        if not np.isfinite(forces).all() or max(forces)>.5:return None
        boxes=self.sync_world();joints=self.q()
        if getattr(self.planner,'release_departure_obstacle',None)!=name:return None
        self.planner.set_obstacle_states([(name,False)])
        try:sweep=self.opening_sweep_at(joints)
        finally:self.planner.set_obstacle_states([(name,True)])
        return dict(sweep,arm_q=joints,boxes=boxes,released_obstacle_excluded=name,
            start_angle_rad=float(self.robot.data.joint_pos[0,self.drive_ids[0]]),maximum_pad_force_n=max(forces),
            scope='Release opening continues away from the just-released parcel only')

    def open_empty_hand(self,label):
        sweep=self.check_full_opening()
        if not sweep['passed']:
            released=self.released_parcel_opening()
            if released is not None:
                write_json(self.cycle_dir/f'{label}_released_parcel_opening.json',released)
                if released['passed']:sweep=released
        if not sweep['passed']:
            self.recover_failed_grasp(open_after=True)
            sweep=self.check_full_opening()
        if not sweep['passed']:raise NoCheckedRecoveryError('No checked opening at actual empty-hand pose')
        self.position_empty_hand(0.,label)
        self.sync_world()

    def contact_wrench_observation(self,target,normal):
        sensors=[self.scene[f'{side}_parcel_contacts'].data for side in ('left','right')]
        points=np.asarray([data.contact_pos_w[0,0,target].cpu().numpy().copy() for data in sensors])
        friction=np.asarray([data.friction_forces_w[0,0,target].cpu().numpy().copy() for data in sensors])
        frames,half=physical_pad_collision_boxes(self.robot)
        return dict(contact_positions_world_m=[row.tolist() if np.isfinite(row).all() else None for row in points],
            friction_forces_world_n=[row.tolist() if np.isfinite(row).all() else None for row in friction],
            pad_contact_location=pad_contact_location_diagnostic(points,frames,half),
            friction_diagnostic={**friction_contact_diagnostic(normal,friction,points,self.motion_contact_mu),
                'coefficient_basis':'whole_finger_sensor_minimum_of_actual_pad_and_metal_pairs'})

    def close_on_target(self,contact_target,seconds=.65):
        if getattr(self.args,'contact_policy','opposed-normal')=='gripper-state':
            return self.close_from_encoder(contact_target)
        probe=ClosureProbe(probe_force_n=float(getattr(self.args,'closure_probe_force_n',10.)),
            maximum_duration_s=seconds);forces=[];trace=[]
        initial=(self.parcels.data.object_link_pos_w[0,contact_target].cpu().numpy().copy()
            if contact_target is not None else None)
        if contact_target is not None:
            write_json(self.cycle_dir/'closure_start_world.json',dict(
                arm_q=self.q(),hand_joints_rad=self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy(),
                boxes=self.boxes(),robot_frame_world_m=self.frame(),contact_target_index=contact_target,
                used_for_diagnostics_only=True,runtime_actor_override=False))
        self.robot.set_joint_position_target(torch.tensor([[.7]],dtype=torch.float32),joint_ids=self.drive_ids)
        for i in range(int(np.ceil(probe.maximum_elapsed_s/probe.control_period_s))):
            self.hand_force_n=probe.force_n
            self.update_hand_force_limit();self.step(1)
            if contact_target is None:
                value=self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
            else:
                value=np.asarray([self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                    0,0,contact_target].cpu().numpy().copy() for side in ('left','right')])
            if not np.isfinite(value).all():
                raise RuntimeError('Nonfinite physical contact forces during closure')
            forces.append(value)
            pads=physical_pad_centers(self.robot)
            report=opposing_contact_report(np.asarray(forces[-3:]),pads)
            measurement=(self.contact_wrench_observation(contact_target,value)
                if contact_target is not None and getattr(self.args,'contact_wrench_audit',False) else {})
            selected_report=preload_contact_report(np.asarray(forces[-3:]),pads,
                getattr(self.args,'contact_policy','opposed-normal'),measurement.get('friction_diagnostic'))
            norms=np.linalg.norm(value,axis=1)
            probe.observe((i+1)*.01,bool(np.any(norms>.1)),bool(np.all(norms>.1)),selected_report['passed'])
            trace.append(dict(time_s=(i+1)*.01,phase=probe.phase,requested_force_n=self.hand_force_n,
                next_force_n=probe.force_n,opposing_contact=report,preload_contact=selected_report,
                motor_q=float(self.robot.data.joint_pos[0,self.drive_ids[0]]),
                motor_effort_nm=float(self.robot.data.applied_torque[0,self.drive_ids[0]]),forces_w=value))
            trace[-1]['motor_effort_limit_nm']=float(self.robot.data.joint_effort_limits[0,self.drive_ids[0]])
            if getattr(self.args,'contact_wrench_audit',False):
                from .grasp_motor_control import native_motor_observation
                trace[-1].update(native_motor_observation(self.robot,self.drive_ids[0]))
            if contact_target is not None:
                trace[-1]['target_position_world_m']=self.parcels.data.object_link_pos_w[0,contact_target].cpu().numpy().copy()
                trace[-1].update(measurement)
            if probe.done:
                break
        self.hand_force_n=probe.force_n
        result=dict(accepted=probe.accepted,reason=probe.reason,elapsed_s=len(forces)*.01,
            contact_policy=getattr(self.args,'contact_policy','opposed-normal'),
            gripper_controller=getattr(self.args,'gripper_controller','position'),
            gripper_force_profile=grasp_force_profile(getattr(self.args,'gripper_force_model','legacy-combined')),
            motor_torque_source='Actuator-model command/estimate, not a measured joint torque sensor',
            probe_force_n=probe.probe_force_n,hold_force_n=probe.hold_force_n,trace=trace,
            contact_acquisition_deadline_s=probe.maximum_duration_s,
            final_phase_deadline_s=probe.active_deadline_s,maximum_elapsed_s=probe.maximum_elapsed_s,
            source='Simulation per-finger contact sensing; stock real gripper sensing not validated')
        if initial is not None:
            result.update(initial_target_position_world_m=initial,
                final_target_position_world_m=trace[-1]['target_position_world_m'],
                target_displacement_during_close_m=float(np.linalg.norm(
                    np.asarray(trace[-1]['target_position_world_m'])-initial)))
        write_json(self.cycle_dir/'closure_control.json',result)
        return np.asarray(forces),result

    def close_from_encoder(self,contact_target):
        from .grasp_encoder_closure import EncoderClosure
        initial_angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        monitor=EncoderClosure(initial_angle)
        hybrid=getattr(self.args,'gripper_controller','position')=='hybrid'
        previous=getattr(self.robot,'_grasp_motor_mode_override',None)
        self.hand_force_n=float(getattr(self.args,'encoder_close_force_n',125.))
        self.robot.set_joint_position_target(torch.tensor([[.7]],dtype=torch.float32),joint_ids=self.drive_ids)
        forces=[];trace=[];phases=[]
        def observe_phase(monitor,name):
            began=len(trace)
            for i in range(round(monitor.deadline_s/.01)):
                self.update_hand_force_limit();self.step(1)
                angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                velocity=float(self.robot.data.joint_vel[0,self.drive_ids[0]])
                monitor.observe((i+1)*.01,angle,velocity)
                value=(self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
                    if contact_target is None else np.asarray([self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                        0,0,contact_target].cpu().numpy().copy() for side in ('left','right')]))
                forces.append(value)
                trace.append(dict(time_s=len(trace)*.01+.01,motor_q=angle,motor_dq_rad_s=velocity,
                    phase=name,requested_force_n=self.hand_force_n,forces_w=value,forces_used_for_control=False))
                if monitor.done:break
            phases.append(dict(name=name,accepted=monitor.accepted,reason=monitor.reason,
                elapsed_s=(len(trace)-began)*.01))
        try:
            if hybrid:self.robot._grasp_motor_mode_override='position'
            observe_phase(monitor,'position_close' if hybrid else 'close')
            if hybrid and monitor.accepted:
                # Encoder stop alone is not a squeeze. Force-close until both jaws
                # report sustained selected-parcel contact (SurfaceGripper closed state).
                self.hand_force_n=125.
                self.robot._grasp_motor_mode_override='force'
                began=len(trace);bilateral_samples=0
                for i in range(40):
                    self.update_hand_force_limit();self.step(1)
                    angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                    velocity=float(self.robot.data.joint_vel[0,self.drive_ids[0]])
                    value=(self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
                        if contact_target is None else np.asarray([
                            self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                                0,0,contact_target].cpu().numpy().copy() for side in ('left','right')]))
                    forces.append(value)
                    trace.append(dict(time_s=len(trace)*.01+.01,motor_q=angle,motor_dq_rad_s=velocity,
                        phase='bounded_force_hold',requested_force_n=self.hand_force_n,forces_w=value,
                        forces_used_for_control=contact_target is not None))
                    if contact_target is not None:
                        squeezed=np.min(np.linalg.norm(value,axis=-1))>=BILATERAL_SQUEEZE_FORCE_N
                        bilateral_samples=bilateral_samples+1 if squeezed else 0
                        if bilateral_samples>=BILATERAL_SQUEEZE_SAMPLES:break
                phases.append(dict(name='bounded_force_hold',accepted=True,
                    reason='Force squeeze until sustained bilateral selected-parcel contact (0.4 s cap)',
                    elapsed_s=(len(trace)-began)*.01,bilateral_samples=bilateral_samples))
                monitor.accepted=True
                monitor.reason='Encoder obstruction plus force squeeze to bilateral contact'
                monitor.done=True
        finally:
            self.hand_force_n=125.
            if previous is None:
                if hasattr(self.robot,'_grasp_motor_mode_override'):del self.robot._grasp_motor_mode_override
            else:self.robot._grasp_motor_mode_override=previous
        report=dict(accepted=monitor.accepted,reason=monitor.reason,elapsed_s=len(trace)*.01,
            initial_angle_rad=initial_angle,phases=phases,
            contact_policy='gripper-state',gripper_controller=getattr(self.args,'gripper_controller','position'),
            trace=trace,external_force_sensor_required=False,contact_forces_used_for_acceptance=False,
            source='Simulator encoder-only obstruction proxy, not validated hardware gOBJ or stable grasp proof')
        if contact_target is not None and getattr(self.args,'contact_wrench_audit',False):
            report['contact_wrench_diagnostic']=self.contact_wrench_observation(contact_target,forces[-1])
            report['contact_wrench_used_for_acceptance']=False
        write_json(self.cycle_dir/'closure_control.json',report)
        return np.asarray(forces),report

    def begin_held_grip(self):
        """Keep active jaw compression until intentional release or abort."""
        self.held_grip_active=True
        self.hand_force_n=float(getattr(self.args,'encoder_close_force_n',125.))
        self.robot._grasp_motor_mode_override='force'
        self.robot.set_joint_position_target(
            torch.tensor([[.7]],dtype=torch.float32),joint_ids=self.drive_ids)

    def end_held_grip(self):
        self.held_grip_active=False
        if getattr(self.robot,'_grasp_motor_mode_override',None)=='force':
            del self.robot._grasp_motor_mode_override

    def maintain_held_grip(self):
        if not getattr(self,'held_grip_active',False) or self.attached is None:
            return
        if getattr(getattr(self,'_piper_runtime',None),'releasing',False):
            return
        # After kinematic adsorb, keep fingers at the latched aperture. Force-closing
        # into a pose-locked parcel fights PhysX and jerks the arm.
        if getattr(self,'payload_adsorbed',False):
            angle=getattr(self,'adsorbed_aperture_rad',None)
            if angle is None or not np.isfinite(angle):
                angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                self.adsorbed_aperture_rad=float(np.clip(angle,0.,.7))
            self.robot._grasp_motor_mode_override='position'
            target=float(self.robot.data.joint_pos_target[0,self.drive_ids[0]])
            if not np.isfinite(target) or abs(target-self.adsorbed_aperture_rad)>.002:
                self.robot.set_joint_position_target(
                    torch.tensor([[self.adsorbed_aperture_rad]],dtype=torch.float32),
                    joint_ids=self.drive_ids)
            return
        self.hand_force_n=float(getattr(self.args,'encoder_close_force_n',125.))
        self.robot._grasp_motor_mode_override='force'
        target=float(self.robot.data.joint_pos_target[0,self.drive_ids[0]])
        if not np.isfinite(target) or target<.699:
            self.robot.set_joint_position_target(
                torch.tensor([[.7]],dtype=torch.float32),joint_ids=self.drive_ids)

    def held_grip_transport_ready(self,report):
        """Suction-style attach gate: both jaws must keep selected-parcel contact."""
        norms=np.asarray(report.get('target_force_norm_n',[0.,0.]),dtype=float)
        required=float(report.get('required_force_norm_n',.1))
        if norms.shape!=(2,) or not np.isfinite(norms).all() or not np.isfinite(required) or required<=0.:
            return dict(passed=False,reason='invalid_held_grip_report',
                minimum_force_norm_n=float('nan'),required_force_norm_n=required,
                criterion='bilateral_selected_parcel_contact')
        minimum_norm=float(np.min(norms))
        passed=bool(report.get('passed',False) and minimum_norm>=required)
        return dict(passed=passed,
            reason=None if passed else 'missing_bilateral_selected_parcel_contact',
            minimum_force_norm_n=minimum_norm,required_force_norm_n=required,
            criterion='bilateral_selected_parcel_contact')

    def update_hand_force_limit(self):
        self.maintain_held_grip()
        command=apply_motor_command(self.robot,self.drive_ids,self.hand_force_n,
            getattr(self.args,'gripper_controller','position'),
            getattr(self.args,'gripper_force_model','legacy-combined'))
        self.hand_effort_limit=command['torque_limit_nm']

    def stop_arm(self):
        self.robot.set_joint_position_target(torch.tensor(self.q()[None],dtype=torch.float32),joint_ids=self.arm_ids)
        self.robot.set_joint_velocity_target(torch.zeros((1,6)),joint_ids=self.arm_ids)

    def hold_arm_target(self):
        # Keep the last commanded position; re-zeroing to measured q on each
        # inference wait accumulates the gravity-induced PD tracking offset.
        self.robot.set_joint_velocity_target(torch.zeros((1,6)),joint_ids=self.arm_ids)

    def physical_carried_relative(self):
        tool=pose_matrix(self.robot.data.body_pos_w[0,self.flange_id].cpu().numpy(),
            self.robot.data.body_quat_w[0,self.flange_id].cpu().numpy())@self.flange_to_tool
        obj=pose_matrix(self.parcels.data.object_link_pos_w[0,self.attached].cpu().numpy(),
            self.parcels.data.object_link_quat_w[0,self.attached].cpu().numpy())
        return invert_transform(tool)@obj

    def timing_parameters(self):
        result=dict(self.parameters)
        result['locked_gripper_joint_positions']=dict(zip(GRIPPER_JOINTS,
            self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy().tolist()))
        if self.attached is not None:
            index=self.attached;box=self.boxes()[index]
            tool_pose=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,self.q()))
            local=invert_transform(tool_pose)@pose_matrix(box['center'],box['quaternion_wxyz'])
            result=payload_parameters(result,self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy(),
                local,self.assets[index].mass_kg,self.assets[index].dimensions_m)
        return result

    def predicted_grasp_timing(self,joints,target,width):
        index=target['index']
        tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,joints))
        local=invert_transform(tool)@pose_matrix(target['center'],target['quaternion_wxyz'])
        angle=float(np.interp(width,self.jaw_gaps[::-1],self.jaw_angles[::-1]))
        return payload_parameters(self.parameters,angle*MIMIC_MULTIPLIERS,local,
            self.assets[index].mass_kg,self.assets[index].dimensions_m)

    def execute(self,plan,name,hook=None,recovery=False):
        return self.piper_runtime().playback(plan,name,hook=hook,recovery=recovery)

    def piper_runtime(self):
        if getattr(self,'_piper_runtime',None) is None:
            from .grasp_piper_runtime import GraspPiperRuntime
            self._piper_runtime=GraspPiperRuntime(self)
        return self._piper_runtime


    def prepare_plan_timing(self,plan,label,parameters=None):
        parameters=self.timing_parameters() if parameters is None else parameters
        started=time.perf_counter()
        try:
            curve,report=self.dynamics.compute(plan.positions,plan.joint_names,parameters)
        except DynamicsRetimingError as error:
            source=self.cycle_dir/f'{label}_rejected_plan.npz'
            np.savez(source,source=plan.positions,joint_names=np.asarray(plan.joint_names))
            write_json(self.cycle_dir/f'{label}_timing_rejection.json',dict(error=str(error),
                source_curve_executed=False,limits_relaxed=False,parameters=parameters,
                source_plan=str(source),joint_names=plan.joint_names,
                model_signature=self.dynamics.model_signature))
            return False
        plan.prepared_dynamics=prepare_dynamics_result(plan.positions,plan.joint_names,parameters,
            curve,report,time.perf_counter()-started,self.dynamics.model_signature)
        return True

    def joint_path(self,start,goal,*,allow_trajopt=True,allow_graph=True):
        position,quat=self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,goal)
        plan=self.planner.plan_pose_interpolated(PIPER_ARM_JOINT_NAMES,start,position,quat,
            selected_goal_positions=goal,minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,collision_sample_count=64)
        from .grasp_piper_planning import enabled
        if enabled(self):
            if not plan.success and allow_trajopt:
                return self.planner.plan_joint_positions(PIPER_ARM_JOINT_NAMES,start,goal,
                    max_attempts=1,timeout=.2,enable_graph=False)
            return plan
        if not plan.success and allow_graph and not getattr(self.args,'disable_graph_fallback',False):
            from .grasp_graph_path import graph_joint_path
            graph=graph_joint_path(self.planner,PIPER_ARM_JOINT_NAMES,start,goal)
            if graph.success and self.prepare_plan_timing(graph,'graph_unloaded_approach'):
                plan=graph
            refiner=getattr(self,'pad_refiner',None)
            if (not plan.success and refiner is not None and refiner.target is not None
                    and getattr(self,'attached',None) is None):
                name=refiner.target['name']
                with self.planner._motion_gen_lock:
                    self.planner.enable_obstacle(name,False)
                    try:
                        graph=graph_joint_path(self.planner,PIPER_ARM_JOINT_NAMES,start,goal)
                    finally:
                        self.planner.enable_obstacle(name,True)
                # The target is excluded ONLY to propose a graph. Full native
                # non-pad checks and strict source-hull pad clearance revalidate
                # its actual source curve before it can become executable.
                if graph.success and all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,
                        source_cubic_collision_samples(graph.positions,maximum_joint_step_rad=.005,
                            interpolation='natural'))) and self.prepare_plan_timing(
                                graph,'graph_narrow_unloaded_approach'):
                    graph.status='SOURCE_HULL_RECHECKED_GRAPH_APPROACH'
                    plan=graph
        if not plan.success and allow_trajopt:
            refiner=getattr(self,'pad_refiner',None)
            if refiner is not None and refiner.target is not None and getattr(self,'attached',None) is None:
                from .grasp_approach import coarse_clear_states
                if not np.all(coarse_clear_states(self.planner,PIPER_ARM_JOINT_NAMES,[start,goal])):
                    plan.status+=':RAW_MOTIONGEN_ENDPOINT_COLLISION'
                    return plan
            plan=self.planner.plan_joint_positions(PIPER_ARM_JOINT_NAMES,start,goal,max_attempts=2,timeout=2.)
        return plan

    def opening_sweep_at(self,joints):
        from .grasp_parallel_opening import opening_sweep_enabled,disabled_opening_report
        if not opening_sweep_enabled(self):return disabled_opening_report(joints)
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        return GraspSortingTask.empty_hand_sweep_at(self,joints,
            np.linspace(original,0.,max(2,int(np.ceil(abs(original)/.05))+1)))

    def empty_closing_sweep_at(self,joints):
        return GraspSortingTask.empty_hand_sweep_at(self,joints,np.linspace(0.,.7,15))

    def empty_hand_sweep_at(self,joints,angles):
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]]);checks=[]
        extra=float(getattr(getattr(self,'args',None),'opening_extra_clearance_m',.005))
        if not np.isfinite(extra) or extra<0.:raise ValueError('Nonnegative finite opening clearance required')
        try:
            for angle in angles:
                self.hand.set_angle(float(angle))
                clear=all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,[joints]))
                gap=(world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,[joints],minimum_gap_m=extra)[0]
                    if extra>0. else dict(passed=True,skipped=True,required_extra_gap_m=0.,
                        reason='Native collision check is authoritative; no extra opening gap'))
                checks.append(dict(angle_rad=float(angle),clear=clear,world_gap=gap))
                if not clear or not gap['passed']:
                    return dict(passed=False,checks=checks)
            return dict(passed=True,checks=checks)
        finally:
            self.hand.set_angle(original)

    def check_partial_opening(self,opening):
        from .grasp_parallel_opening import opening_sweep_enabled,disabled_opening_report
        if not opening_sweep_enabled(self):
            if not np.isfinite(opening) or not 0.<=opening<=.7:
                raise ValueError('Finite physical opening target required')
            return dict(disabled_opening_report(self.q()),requested_angle_rad=float(opening))
        boxes=self.sync_world();start=self.q()
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        report=check_finger_opening_escape(self.planner,self.hand,PIPER_ARM_JOINT_NAMES,
            start,angle,opening,self.contact_links)
        return {**report,'arm_q':start,'start_angle_rad':angle,'requested_angle_rad':opening,
            'boxes':boxes,'static_boxes':scene2_static_cuboids_robot(),
            'robot_frame_world_m':self.frame()}

    def check_full_opening(self):
        boxes=self.sync_world();joints=self.q()
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        return {**self.opening_sweep_at(joints),'measured_arm_q':joints,'arm_q':joints,
            'start_angle_rad':angle,'boxes':boxes,'static_boxes':scene2_static_cuboids_robot(),
            'robot_frame_world_m':self.frame()}

    def recover_failed_contact(self,target_index):
        if not getattr(getattr(self,'args',None),'recovery_gravity_hold',False):
            return GraspSortingTask._recover_failed_contact_impl(self,target_index)
        from .grasp_arm_feedforward import measured_recovery_gravity_hold
        report={}
        try:
            with measured_recovery_gravity_hold(self,report):
                return GraspSortingTask._recover_failed_contact_impl(self,target_index)
        finally:
            write_json(self.cycle_dir/'recovery_gravity_hold.json',report)

    def recover_closed_empty_contact(self,target_index,*,noncontact_partial=False):
        """Retreat a closed-empty or measured noncontact hand before opening."""
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        gap=float(np.interp(angle,self.jaw_angles,self.jaw_gaps))
        if (not np.isfinite([angle,gap]).all() or not -.02<=angle<=.725 or
                getattr(self,'attached',0) is not None or (gap>.001 and not noncontact_partial)):
            raise NoCheckedRecoveryError('Closed-empty retreat cannot assume a partially closed hand is unladen')
        def noncontact_evidence():
            try:
                sensor=self.scene['finger_contacts']
                arrays=[sensor.data.net_forces_w[0].cpu().numpy()]
                arrays.extend(self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[0].cpu().numpy()
                    for side in ('left','right'))
            except (AttributeError,KeyError,TypeError) as error:
                raise NoCheckedRecoveryError('Partial-hand retreat requires all measured contact buffers') from error
            if any(not value.size or value.shape[-1]!=3 or not np.isfinite(value).all() for value in arrays):
                raise NoCheckedRecoveryError('Partial-hand retreat has invalid contact evidence')
            maxima=[float(np.linalg.norm(value,axis=-1).max()) for value in arrays]
            return dict(passed=max(maxima)<=.5,maximum_force_per_buffer_n=maxima,
                one_sided_target_only=one_sided_target_contact(*arrays,
                    getattr(sensor,'body_names',None),target_index),
                includes_all_parcels=True,includes_unfiltered_finger_contacts=True,
                simulation_contact_evidence=True,
                physical_attachment_assumed=False)
        initial=None
        if noncontact_partial:
            initial=noncontact_evidence()
            if not initial['passed'] and not initial['one_sided_target_only']:
                raise NoCheckedRecoveryError('Partial-hand retreat still has physical contact; no empty-hand assumption')
        report=dict(passed=False,initial_angle_rad=angle,initial_gap_m=gap,
            target_index=target_index,physical_attachment_used=False,
            initial_noncontact_evidence=initial,
            scope='Fixed measured hand angle; checked distal-contact escape, then measured endpoint opening')
        sentinel=object();previous=getattr(self.robot,'_grasp_motor_mode_override',sentinel)
        try:
            self.robot._grasp_motor_mode_override='position'
            self.robot.set_joint_position_target(torch.tensor([[angle]],dtype=torch.float32),joint_ids=self.drive_ids)
            options=(dict(minimum_directional_distance_m=float(2.*np.max(self.pad_half_extents)))
                if noncontact_partial else {})
            self.recover_failed_grasp(open_after=True,**options)
            proof=self.check_full_opening();report['measured_endpoint_full_opening']=proof
            if not proof['passed']:
                raise NoCheckedRecoveryError('Closed-hand retreat endpoint does not permit full opening')
            forces=self.command_hand(0.,.4,contact_target=target_index)
            report['final_target_force_n']=float(np.max(np.linalg.norm(forces[-3:],axis=-1)))
            if not np.isfinite(report['final_target_force_n']) or report['final_target_force_n']>.5:
                raise NoCheckedRecoveryError('Closed-hand retreat did not physically clear the failed target')
            if noncontact_partial:
                actual=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                actual_gap=float(np.interp(actual,self.jaw_angles,self.jaw_gaps))
                report.update(final_noncontact_evidence=noncontact_evidence(),final_angle_rad=actual,
                    final_gap_m=actual_gap,measured_final_opening=self.check_full_opening())
                if (not report['final_noncontact_evidence']['passed'] or not np.isfinite(actual) or
                        actual_gap<float(self.jaw_gaps[0])-.001 or not report['measured_final_opening']['passed']):
                    raise NoCheckedRecoveryError('Partial-hand retreat did not prove actual full opening and contact clearance')
            report['passed']=True
            return report
        except BaseException as error:
            report.update(error=str(error),error_type=type(error).__name__);raise
        finally:
            if previous is sentinel:del self.robot._grasp_motor_mode_override
            else:self.robot._grasp_motor_mode_override=previous
            write_json(self.cycle_dir/'closed_hand_before_opening_recovery.json',report)

    def _recover_failed_contact_impl(self,target_index):
        # Do not sweep a fully open hand through the neighboring cartons.
        # Use normal opening actuation. A reduced closing-force request can
        # stall the motor against the mechanism's own load during recovery.
        opening_force_n=125.
        self.hand_force_n=opening_force_n;attempts=[];released=False;retreated=False;fully_opened=False
        # The travel, not an arbitrary three retries, bounds this recovery.
        maximum_stages=int(np.ceil(float(self.jaw_gaps[0])/.006))+1
        failure='Failed grasp remains in contact after bounded physical opening'
        initial_angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        initial_gap=float(np.interp(initial_angle,self.jaw_angles,self.jaw_gaps))
        if initial_gap<=.001:
            full=self.check_full_opening()
            if not full['passed']:
                blocked=dict(stage='closed_empty_before_opening',sweep_proof=full,contact_clear=False)
                attempts.append(blocked)
                try:
                    blocked['closed_hand_retreat']=GraspSortingTask.recover_closed_empty_contact(self,target_index)
                except NoCheckedRecoveryError as error:
                    blocked['retreat_error']=str(error)
                else:
                    blocked['contact_clear']=True
                    write_json(self.cycle_dir/'failed_contact_release.json',dict(released=True,
                        retreat_completed=True,attempts=attempts,opening_force_request_n=opening_force_n,failure=None))
                    return
        for _ in range(maximum_stages):
            angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
            gap=float(np.interp(angle,self.jaw_angles,self.jaw_gaps))
            desired_gap=min(float(self.jaw_gaps[0]),gap+.006)
            opening=float(np.interp(desired_gap,self.jaw_gaps[::-1],self.jaw_angles[::-1]))
            proof=self.check_partial_opening(opening)
            if not proof['passed']:
                blocked=dict(opening_angle_rad=opening,sweep_proof=proof,contact_clear=False)
                attempts.append(blocked)
                failure='Failed-contact opening sweep is not collision-safe'
                if (gap<=.001 and proof.get('reason')=='contact_penetration_increased' and
                        proof.get('obstacle')==self.parcels.object_names[target_index]):
                    try:
                        blocked['closed_hand_retreat']=GraspSortingTask.recover_closed_empty_contact(self,target_index)
                    except NoCheckedRecoveryError as error:
                        failure=str(error)
                    else:
                        released=True;retreated=True;fully_opened=True;blocked['contact_clear']=True
                elif gap>.001:
                    try:
                        blocked['measured_noncontact_retreat']=GraspSortingTask.recover_closed_empty_contact(
                            self,target_index,noncontact_partial=True)
                    except NoCheckedRecoveryError as error:
                        blocked['noncontact_retreat_error']=str(error)
                    else:
                        released=True;retreated=True;fully_opened=True;blocked['contact_clear']=True
                break
            forces=self.command_hand(opening,.12,contact_target=target_index)
            self.hand_force_n=opening_force_n
            # A newly dropped parcel may briefly brush a fingertip. Keep the
            # same opening while observing a bounded, continuous clear window.
            for _ in range(12):
                if np.max(np.linalg.norm(forces[-3:],axis=-1))<=.5:
                    break
                extra=self.command_hand(opening,.01,contact_target=target_index)
                self.hand_force_n=opening_force_n
                forces=np.concatenate((forces,extra),axis=0)
            released=bool(np.max(np.linalg.norm(forces[-3:],axis=-1))<=.5)
            if not released:
                failure='Failed grasp remains in contact after bounded physical opening'
            attempts.append(dict(start_angle_rad=angle,start_gap_m=gap,requested_gap_m=desired_gap,
                opening_angle_rad=opening,actual_opening_angle_rad=float(
                    self.robot.data.joint_pos[0,self.drive_ids[0]]),
                target_forces_w=forces,observation_s=len(forces)*.01,contact_clear=released,sweep_proof=proof))
            if released:
                try:
                    self.recover_failed_grasp(open_after=True)
                    measured=self.check_full_opening()
                    attempts[-1]['measured_endpoint_full_opening']=measured
                    if not measured['passed']:
                        actual=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                        actual_gap=float(np.interp(actual,self.jaw_angles,self.jaw_gaps))
                        if np.isfinite(actual) and actual_gap>=float(self.jaw_gaps[0])-.001:
                            attempts[-1]['open_hand_contact_escape']=GraspSortingTask.recover_open_hand_contact(
                                self,target_index)
                            fully_opened=True
                        else:
                            raise NoCheckedRecoveryError('Measured retreat endpoint lacks checked full-opening clearance')
                except NoCheckedRecoveryError as error:
                    failure=str(error);attempts[-1]['retreat_error']=failure
                    for key,name in (('retreat_world','recovery_world.json'),('retreat_proposals','recovery_proposals.json')):
                        path=self.cycle_dir/name
                        if path.is_file():
                            attempts[-1][key]=json.loads(path.read_text())
                except Exception as error:
                    write_json(self.cycle_dir/'failed_contact_release.json',dict(released=released,
                        retreat_completed=False,attempts=attempts,failure=str(error)))
                    raise
                else:
                    retreated=True;break
            actual_gap=float(np.interp(attempts[-1]['actual_opening_angle_rad'],self.jaw_angles,self.jaw_gaps))
            if not released and opening<=0. and actual_gap>=float(self.jaw_gaps[0])-.001:
                # A fully open finger can still support/brush a failed parcel.
                # Opening farther cannot clear it. Use the existing checked
                # contact-escape planner, never an assumed empty-hand move.
                try:
                    attempts[-1]['open_hand_contact_escape']=GraspSortingTask.recover_open_hand_contact(self,target_index)
                except NoCheckedRecoveryError as error:
                    failure=str(error)
                else:
                    released=True;retreated=True;fully_opened=True
                    attempts[-1]['contact_clear']=True
                break
            if actual_gap<gap+.0005 or opening<=0.:
                break
        write_json(self.cycle_dir/'failed_contact_release.json',dict(released=released,retreat_completed=retreated,
            attempts=attempts,opening_force_request_n=opening_force_n,failure=None if retreated else failure))
        if not retreated:
            raise RuntimeError(failure)
        if not fully_opened:self.command_hand(0.,.4,contact_target=target_index)

    def recover_open_hand_contact(self,target_index):
        """Clear residual contact at full opening using proved local escape."""
        angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        gap=float(np.interp(angle,self.jaw_angles,self.jaw_gaps))
        if (not np.isfinite([angle,gap]).all() or self.attached is not None or
                gap<float(self.jaw_gaps[0])-.001):
            raise NoCheckedRecoveryError('Open-hand escape requires measured full opening and no attached model')
        report=dict(passed=False,initial_angle_rad=angle,initial_gap_m=gap,target_index=target_index,
            physical_attachment_used=False,empty_hand_assumed=False,
            scope='Existing checked distal-contact escape; actual endpoint and residual contact rechecked')
        withdrawal=float(2.*np.max(self.pad_half_extents))
        report['minimum_directional_distance_m']=withdrawal
        report['withdrawal_basis']='Longest physical pad dimension; clear the complete residual support patch'
        previous=getattr(self.robot,'_grasp_motor_mode_override',None)
        try:
            self.robot._grasp_motor_mode_override='position'
            self.robot.set_joint_position_target(torch.tensor([[angle]],dtype=torch.float32),joint_ids=self.drive_ids)
            self.recover_failed_grasp(open_after=True,minimum_directional_distance_m=withdrawal)
            sweep=self.check_partial_opening(0.);report['measured_final_opening_sweep']=sweep
            if not sweep['passed']:
                raise NoCheckedRecoveryError('Open-hand escape endpoint has no checked remaining opening sweep')
            forces=self.command_hand(0.,.4,contact_target=target_index)
            report['final_target_force_n']=float(np.max(np.linalg.norm(forces[-3:],axis=-1)))
            proof=self.check_full_opening();report['measured_endpoint_full_opening']=proof
            if not np.isfinite(report['final_target_force_n']) or report['final_target_force_n']>.5:
                raise NoCheckedRecoveryError('Open-hand escape did not physically clear failed parcel contact')
            if not proof['passed']:
                raise NoCheckedRecoveryError('Open-hand escape endpoint lacks full-opening clearance')
            report['passed']=True
            return report
        except BaseException as error:
            report.update(error=str(error),error_type=type(error).__name__);raise
        finally:
            if previous is None:del self.robot._grasp_motor_mode_override
            else:self.robot._grasp_motor_mode_override=previous
            write_json(self.cycle_dir/'open_hand_contact_escape.json',report)

    def recover_failed_grasp(self,open_after=False,minimum_directional_distance_m=.005,
                             require_closing_clearance=False,endpoint_guard=None,endpoint_preference=None):
        """Back out locally without increasing any initial finger penetration."""
        if not np.isfinite(minimum_directional_distance_m) or not .005<=minimum_directional_distance_m<=.15:
            raise ValueError('Recovery distance must remain within checked local search')
        boxes=self.sync_world()
        start=self.q();position,quat=self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,start)
        write_json(self.cycle_dir/'recovery_world.json',dict(arm_q=start,boxes=boxes,
            robot_frame_world_m=self.frame(),static_boxes=scene2_static_cuboids_robot(),
            tcp_position_robot_m=position,tcp_quaternion_wxyz=quat,full_open_after_retreat=open_after,
            observation_clearance_required=endpoint_guard is not None,
            observation_preference_enabled=endpoint_preference is not None,
            minimum_directional_distance_m=minimum_directional_distance_m))
        rotation=quat_wxyz_to_matrix(quat)
        up=self.frame()[:3,:3].T@np.asarray([0.,0.,1.])
        directions=[-rotation[:,2],up]
        combined=directions[0]+up
        if np.linalg.norm(combined)>1e-6:
            directions.append(combined/np.linalg.norm(combined))
        # Near the reach boundary, an upward-only exit can be impossible.
        # These are search directions, never collision exemptions.
        directions.extend((rotation[:,1],-rotation[:,1]))
        inward=-np.asarray(position,dtype=float);inward[2]=0.
        if np.linalg.norm(inward)>1e-6:
            inward/=np.linalg.norm(inward)
            directions.extend((inward,(inward+up)/np.linalg.norm(inward+up)))
        attempts=[];preferred=[]
        for direction in directions:
            for distance in (.005,.01,.015,.02,.025,.03,.06,.10,.15):
                if distance<minimum_directional_distance_m-1e-9:continue
                plan=self.planner.plan_contact_escape_interpolated(PIPER_ARM_JOINT_NAMES,start,
                    np.asarray(position)+distance*direction,quat,None,
                    contact_link_names=self.contact_links,minimum_duration_s=.02,
                    maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
                row=dict(direction_robot=direction,distance_m=distance,status=plan.status,
                    initial_contact_check=getattr(self.planner,'last_contact_escape_report',{}))
                attempts.append(row)
                if not plan.success:
                    continue
                proof=self.planner.check_recovery_curve(PIPER_ARM_JOINT_NAMES,
                    source_cubic_collision_samples(plan.positions,interpolation='natural'),self.contact_links)
                row['continuous_contact_escape']=proof
                gap=world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,[plan.positions[-1]])[0]
                row['endpoint_clearance']=gap
                if proof['passed'] and gap['passed']:
                    if open_after:
                        row['opening_sweep']=self.opening_sweep_at(plan.positions[-1])
                        if not row['opening_sweep']['passed']:
                            continue
                    if require_closing_clearance:
                        row['empty_closing_sweep']=self.empty_closing_sweep_at(plan.positions[-1])
                        if not row['empty_closing_sweep']['passed']:continue
                    if endpoint_guard is not None:
                        row['observation_clearance']=endpoint_guard(plan.positions[-1])
                        if not row['observation_clearance']['passed']:continue
                    if endpoint_preference is not None:
                        row['observation_preference']=endpoint_preference(plan.positions[-1])
                        score=float(row['observation_preference']['score'])
                        if not np.isfinite(score) or not 0.<=score<=1.:
                            raise ValueError('Recovery observation preference must be a finite coverage fraction')
                        preferred.append((score,float(np.linalg.norm(plan.positions[-1]-start)),plan))
                        continue
                    write_json(self.cycle_dir/'recovery_proposals.json',attempts)
                    self.execute(plan,'failed_grasp_retreat',recovery=True)
                    return
        if preferred:
            _,_,plan=min(preferred,key=lambda item:item[:2])
            write_json(self.cycle_dir/'recovery_proposals.json',attempts)
            self.execute(plan,'failed_grasp_retreat',recovery=True)
            return
        extra=dict(require_closing_clearance=True) if require_closing_clearance else {}
        if endpoint_guard is not None:extra['endpoint_guard']=endpoint_guard
        if endpoint_preference is not None:extra['endpoint_preference']=endpoint_preference
        plan=self.oriented_recovery_plan(start,position,quat,open_after,attempts,**extra)
        if plan is not None:
            write_json(self.cycle_dir/'recovery_proposals.json',attempts)
            self.execute(plan,'failed_grasp_retreat',recovery=True)
            return
        write_json(self.cycle_dir/'recovery_proposals.json',attempts)
        raise NoCheckedRecoveryError('Failed grasp has no checked local retreat; stop instead of planning from contact')

    def oriented_recovery_plan(self,start,position,quat,open_after,attempts,*,require_closing_clearance=False,
            endpoint_guard=None,endpoint_preference=None):
        up=self.frame()[:3,:3].T@np.asarray([0.,0.,1.])
        goals=oriented_recovery_goals(position,quat_wxyz_to_matrix(quat),up)
        groups=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,start,
            [row['position_robot_m'] for row in goals],[row['quaternion_wxyz'] for row in goals])
        options=[(i,branch) for i,group in enumerate(groups) for branch in group[:3]]
        gaps=(world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,
            [branch['joint_positions'] for _,branch in options]) if options else [])
        attempts.append(dict(stage='oriented_recovery_batch',status='BATCH_ORIENTED_RECOVERY',
            goal_count=len(goals),world_clear_branches=len(options),
            margin_clear_branches=sum(gap['passed'] for gap in gaps)))
        ranked=sorted(zip(options,gaps),key=lambda item:item[1].get('minimum_gap_m',-np.inf),reverse=True)
        preferences={}
        if endpoint_preference is not None:
            for (index,branch),_ in ranked:
                key=(index,tuple(branch['joint_positions']))
                preferences[key]=endpoint_preference(branch['joint_positions'])
                score=float(preferences[key]['score'])
                if not np.isfinite(score) or not 0.<=score<=1.:
                    raise ValueError('Recovery observation preference must be a finite coverage fraction')
            ranked.sort(key=lambda item:preferences[(item[0][0],tuple(item[0][1]['joint_positions']))]['score'])
        for (index,branch),gap in ranked:
            if not gap['passed']:continue
            goal=goals[index]
            plan=self.planner.plan_contact_escape_interpolated(PIPER_ARM_JOINT_NAMES,start,
                goal['position_robot_m'],goal['quaternion_wxyz'],None,contact_link_names=self.contact_links,
                minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
            row=dict(stage='oriented_local_recovery',goal=goal,status=plan.status);attempts.append(row)
            if endpoint_preference is not None:
                row['observation_preference']=preferences[(index,tuple(branch['joint_positions']))]
            if not plan.success:continue
            actual_gap=world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,[plan.positions[-1]])[0]
            row['endpoint_clearance']=actual_gap
            if not actual_gap['passed']:continue
            proof=self.planner.check_recovery_curve(PIPER_ARM_JOINT_NAMES,
                source_cubic_collision_samples(plan.positions,interpolation='natural'),self.contact_links)
            row['continuous_contact_escape']=proof
            if not proof['passed']:continue
            if open_after:
                row['opening_sweep']=self.opening_sweep_at(plan.positions[-1])
                if not row['opening_sweep']['passed']:continue
            if require_closing_clearance:
                row['empty_closing_sweep']=self.empty_closing_sweep_at(plan.positions[-1])
                if not row['empty_closing_sweep']['passed']:continue
            if endpoint_guard is not None:
                row['observation_clearance']=endpoint_guard(plan.positions[-1])
                if not row['observation_clearance']['passed']:continue
            parameters=self.timing_parameters()
            if not self.prepare_plan_timing(plan,'oriented_recovery',parameters=parameters):
                row['timing_passed']=False;continue
            prepared=reuse_prepared_dynamics(plan.prepared_dynamics,plan.positions,plan.joint_names,
                parameters,self.dynamics.model_signature)
            if prepared is None:
                raise RuntimeError('Oriented recovery timing did not bind its actual hand/source')
            proof=self.planner.check_recovery_curve(PIPER_ARM_JOINT_NAMES,
                prepared[0].collision_samples(),self.contact_links)
            row.update(timing_passed=True,retimed_contact_escape=proof)
            if proof['passed']:
                return plan
        return None

    def begin_deferred_retry(self):
        # A successful unrelated pick does not make a failed grasp valid.
        # Retry deferred objects once, only after all other observed instances.
        pending=self.deferred-self.deferred_retried
        if not pending:
            return False
        self.deferred_retried.update(pending)
        self.deferred.difference_update(pending)
        write_json(self.cycle_dir/'deferred_retry.json',dict(target_indices=sorted(pending),
            reason='No feasible non-deferred observed instance remains',retry_epoch=1))
        return True

    def closing_sweep_clear(self,joints,target_name):
        from .grasp_closing_cache import closing_sweep
        return closing_sweep(self,joints,target_name,
            lambda:GraspSortingTask._closing_sweep_uncached(self,joints,target_name))

    def _closing_sweep_uncached(self,joints,target_name):
        """Reject closures whose fingers reach a neighbour before the selected parcel."""
        args=getattr(self,'args',None)
        if not getattr(args,'check_empty_closing_sweep',False):
            if getattr(args,'skip_first_contact_closing_sweep',False):
                return True,[dict(skipped=True,reason='First-contact closing sweep disabled',
                    physical_grip_verified=False,endpoint_and_path_checks_unchanged=True)]
            return GraspSortingTask.first_contact_closing_sweep(self,joints,target_name)
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        checked=[]
        self.planner.enable_obstacle(target_name,False)
        try:
            # Start at full closure to reject floor-striking tips cheaply, then
            # resolve the intervening knuckle sweep at 0.1-radian spacing.
            for angle in (.7,.1,.2,.3,.4,.5,.6):
                self.hand.set_angle(angle)
                clear=all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,[joints]))
                checked.append(dict(angle_rad=angle,environment_and_self_clear=clear))
                if not clear:
                    return False,checked
            return True,checked
        finally:
            self.hand.set_angle(original)
            self.planner.enable_obstacle(target_name,True)

    def target_first_contact_gap(self,joints,target_name):
        """Jaw gap at which the pads first meet the selected parcel's collision box."""
        gaps=GraspSortingTask.target_contact_gaps(self,joints,target_name)
        return None if gaps is None else gaps[0]

    def target_contact_gaps(self,joints,target_name):
        """Gaps at which the first and then the second pad meet the selected parcel.

        The jaws are coupled: the first pad stalls the hand and the squeeze then
        has to carry the parcel until the other pad arrives, so that pad runs the
        stroke down to the second gap (zero when the parcel does not straddle the
        jaw centre).
        """
        boxes=[box for box in (getattr(self,'_planner_parcel_boxes',None) or ()) if box.get('name')==target_name]
        if len(boxes)!=1:return None
        box=boxes[0]
        tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,joints))
        half=np.asarray(box['dimensions'],dtype=float)/2.
        grid=np.stack(np.meshgrid(*[np.linspace(-1.,1.,9)]*3,indexing='ij'),-1).reshape(-1,3)*half
        points=grid@quat_wxyz_to_matrix(box['quaternion_wxyz']).T+np.asarray(box['center'],dtype=float)
        local=(points-tool[:3,3])@tool[:3,:3]
        pad_half=np.asarray(self.pad_half_extents,dtype=float)
        slab=((np.abs(local[:,1])<=pad_half[1])&(local[:,2]>=min(self.pad_z_centers)-pad_half[2])&
            (local[:,2]<=max(self.pad_z_centers)+pad_half[2]))
        if not np.any(slab):return None
        closing=local[slab,0]
        return (float(2.*np.max(np.abs(closing))),
            float(2.*max(0.,min(np.max(closing),-np.min(closing)))))

    def first_contact_closing_sweep(self,joints,target_name,*,spacing_rad=.035):
        """Sweep the stroke that physically runs before both pads hold the selected parcel."""
        gaps=GraspSortingTask.target_contact_gaps(self,joints,target_name)
        if gaps is None:
            return True,[dict(skipped=True,reason='No selected-parcel box inside the pad closing slab',
                physical_grip_verified=False,endpoint_and_path_checks_unchanged=True)]
        gap,second=gaps
        stop=float(np.interp(second,self.jaw_gaps[::-1],self.jaw_angles[::-1]))
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        angles=np.linspace(0.,stop,max(2,int(np.ceil(stop/spacing_rad))+1))
        checked=[]
        self.planner.enable_obstacle(target_name,False)
        try:
            # Coarse-to-fine: the contact angle is where a lower neighbour is
            # usually struck, then fill in the earlier stroke.
            for angle in (angles[-1],*angles[:-1]):
                self.hand.set_angle(float(angle))
                clear=all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,[joints]))
                checked.append(dict(angle_rad=float(angle),first_contact_gap_m=gap,
                    second_contact_gap_m=second,environment_and_self_clear=clear))
                if not clear:
                    if hasattr(self.planner,'motion_gen'):
                        from .grasp_collision_diagnostics import proxy_collision_report
                        checked[-1]['collision_diagnostic']=proxy_collision_report(
                            self.planner,PIPER_ARM_JOINT_NAMES,joints)
                    return False,checked
            return True,checked
        finally:
            self.hand.set_angle(original)
            self.planner.enable_obstacle(target_name,True)

    def carried_pose(self):
        box=self.boxes()[self.attached]
        tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,self.q()))
        obj=pose_matrix(box['center'],box['quaternion_wxyz'])
        return tool,obj,invert_transform(tool)@obj

    def refresh_carried_model(self,target,label):
        # Collision-only refresh; do not reset the measured physical slip
        # reference or add any constraint to the actual rigid parcel.
        self.planner.detach_object()
        boxes=self.sync_world()
        if not self.planner.attach_object(PIPER_ARM_JOINT_NAMES,self.q(),target['name']):
            raise RuntimeError('Could not refresh actual carried-object collision geometry')
        write_json(self.cycle_dir/f'{label}.json',dict(arm_q=self.q(),boxes=boxes,
            parcel_collision_boxes=self.collision_boxes(boxes),
            robot_frame_world_m=self.frame(),static_boxes=scene2_static_cuboids_robot(),
            hand_joints_rad=self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy(),
            start_status=self.planner.check_state(PIPER_ARM_JOINT_NAMES,self.q())))

    def lift_path(self,target,start=None,tool=None,obj=None,rise_m=.12,timing_override=None,continuation=None):
        if start is None:
            start=self.q();tool,obj,local=self.carried_pose()
        else:
            local=invert_transform(tool)@obj
        quat=matrix_to_quat_wxyz(tool[:3,:3])
        attempts=[]
        escape_heights=[height for height in (.02,.04,.06,.08,.10,.12) if height<=rise_m+1e-9]
        if not escape_heights:
            escape_heights=[rise_m]
        for height in escape_heights:
            first=self.planner.plan_contact_escape_interpolated(PIPER_ARM_JOINT_NAMES,start,
                tool[:3,3]+[0.,0.,height],quat,target['name'],contact_link_names=self.contact_links,
                minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
            attempts.append(dict(height_m=height,status=first.status,
                proof=getattr(self.planner,'last_contact_escape_report',{})))
            if first.success:
                break
        write_json(self.cycle_dir/'initial_lift_clearance.json',dict(status=first.status,attempts=attempts))
        if not first.success:
            return first
        # Parallel-jaw grasps can pivot on small contact patches. Search a
        # constant-attitude exit before spending grip margin on wrist rotation.
        base_from_world=self.frame()[:3,:3].T
        inward_attempts=[]
        actual_timing=(timing_override if timing_override is not None else
            self.timing_parameters() if getattr(self,'attached',None) is not None else None)
        offsets=[(0.,0.)]
        directions=((1.,0.),(0.,1.),(-1.,0.),(0.,-1.),
                    (np.sqrt(.5),np.sqrt(.5)),(-np.sqrt(.5),np.sqrt(.5)),
                    (np.sqrt(.5),-np.sqrt(.5)),(-np.sqrt(.5),-np.sqrt(.5)))
        for distance in (.04,.08,.12,.16):
            offsets.extend((distance*x,distance*y) for x,y in directions)
        for x,y in offsets:
            offset=base_from_world@np.asarray([x,y,rise_m])
            second=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                first.positions[-1],tool[:3,3]+offset,quat,
                minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
            inward_attempts.append(dict(offset_world_m=[x,y,rise_m],status=second.status))
            if not second.success:
                continue
            if actual_timing is not None:
                static=self.dynamics.static_reports([second.positions[-1]],PIPER_ARM_JOINT_NAMES,actual_timing)[0]
                inward_attempts[-1]['static_holding']=static
                if not static['passed']:
                    continue
            clearance=world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,[second.positions[-1]])[0]
            inward_attempts[-1]['endpoint_clearance']=clearance
            if not clearance['passed']:
                continue
            positions=np.vstack([first.positions,second.positions[1:]])
            samples=source_cubic_collision_samples(positions,interpolation='natural')
            proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,samples,target['name'],
                contact_link_names=self.contact_links)
            inward_attempts[-1]['continuous_payload_proof']=proof
            if not proof['passed']:
                continue
            write_json(self.cycle_dir/'lift_proposals.json',dict(mode='constant_attitude_spatial',
                attempts=inward_attempts))
            plan=PlannedTrajectory(True,'CONSTANT_ATTITUDE_CONTACT_ESCAPE_AND_SPATIAL_LIFT',
                tuple(PIPER_ARM_JOINT_NAMES),positions=positions,selected_goal=positions[-1])
            if actual_timing is not None and not self.prepare_plan_timing(plan,
                    f'lift_option_{len(inward_attempts):02d}',parameters=actual_timing):
                inward_attempts[-1]['timing_failed']=True
                continue
            if continuation is not None:
                inward_attempts[-1]['continuation_passed']=bool(continuation(plan))
                if not inward_attempts[-1]['continuation_passed']:
                    continue
            write_json(self.cycle_dir/'lift_proposals.json',dict(mode='constant_attitude_spatial',
                attempts=inward_attempts))
            return plan
        write_json(self.cycle_dir/'lift_proposals.json',dict(mode='rotation_fallback',attempts=inward_attempts))
        center=obj[:3,3]+[0.,0.,rise_m]
        rotations=[tool[:3,:3]]
        for axis in ('x','y'):
            for angle in (.35,-.35,.7,-.7,1.05,-1.05):
                rotations.append(tool[:3,:3]@Rotation.from_euler(axis,angle).as_matrix())
        positions=np.asarray([center-r@local[:3,3] for r in rotations])
        quats=np.asarray([matrix_to_quat_wxyz(r) for r in rotations])
        groups=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,first.positions[-1],positions,quats)
        goals=[branch['joint_positions'] for group in groups for branch in group]
        if goals:
            clearances=world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,goals)
            goals=[goal for goal,clear in zip(goals,clearances) if clear['passed']]
        if goals and actual_timing is not None:
            gravity=self.dynamics.static_reports(goals,PIPER_ARM_JOINT_NAMES,actual_timing)
            goals=[goal for goal,report in zip(goals,gravity) if report['passed']]
        paths=self.planner.plan_fixed_goal_options_interpolated(PIPER_ARM_JOINT_NAMES,first.positions[-1],goals,
            maximum_joint_speed_rad_s=5.,collision_sample_count=96)
        rotations_checked=[]
        for index,second in enumerate(paths):
            row=dict(index=index,status=second.status);rotations_checked.append(row)
            if not second.success:
                continue
            positions=np.vstack([first.positions,second.positions[1:]])
            samples=source_cubic_collision_samples(positions,interpolation='natural')
            proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,samples,target['name'],
                contact_link_names=self.contact_links)
            row['continuous_payload_proof']=proof
            if not proof['passed']:
                continue
            plan=PlannedTrajectory(True,'ONE_TIMED_CONTACT_ESCAPE_AND_OBJECT_LIFT',tuple(PIPER_ARM_JOINT_NAMES),
                positions=positions,selected_goal=positions[-1])
            if actual_timing is not None and not self.prepare_plan_timing(plan,
                    f'lift_rotation_{index:02d}',parameters=actual_timing):
                row['timing_failed']=True
                continue
            if continuation is not None:
                row['continuation_passed']=bool(continuation(plan))
                if not row['continuation_passed']:
                    continue
            write_json(self.cycle_dir/'lift_proposals.json',dict(mode='rotation_fallback',
                attempts=inward_attempts,rotation_attempts=rotations_checked))
            return plan
        write_json(self.cycle_dir/'lift_proposals.json',dict(mode='rotation_fallback',
            attempts=inward_attempts,rotation_attempts=rotations_checked))
        status='NO_CERTIFIED_LIFT_TRANSPORT_PAIR' if continuation is not None else 'NO_CERTIFIED_LIFT_PATH'
        return PlannedTrajectory(False,status,tuple(PIPER_ARM_JOINT_NAMES))

    def plan_loaded_transfer(self,target,*,start=None,tool=None,obj=None,parameters=None,
                             hand_angle=None,rise_m=None,label_prefix='held_',first_lift_only=False,lift_choice=None):
        from .grasp_piper_planning import enabled,compile_loaded_route
        if enabled(self):
            return compile_loaded_route(self,target,start=start,tool=tool,obj=obj,parameters=parameters,
                hand_angle=hand_angle,rise_m=rise_m,label_prefix=label_prefix,first_lift_only=first_lift_only,
                lift_choice=lift_choice)
        rise_m=(getattr(getattr(self,'args',None),'lift_rise_m',.12) if rise_m is None else rise_m)
        if not np.isfinite(rise_m) or rise_m<=0.:
            raise ValueError('Planned lift must be finite and positive')
        if start is None:
            start=self.q();tool,obj,local=self.carried_pose()
        else:
            local=invert_transform(tool)@obj
        parameters=self.timing_parameters() if parameters is None else parameters
        angle=(float(self.robot.data.joint_pos[0,self.drive_ids[0]]) if hand_angle is None else float(hand_angle))
        selected=None;attempts=[];began=time.perf_counter();passed=False;search_complete=False
        allow_slow = False
        checked_lifts=[]
        pending_searches={}
        def continuation(lift):
            nonlocal selected
            end=np.asarray(lift.positions[-1])
            future=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,end))
            resume=pending_searches.get(id(lift)) if allow_slow else None
            transport=(resume() if callable(resume) else
                self.transport_path(target,start=end,carried=(future,future@local,local),
                    parameters=parameters,hand_angle=angle,label_prefix=label_prefix,
                    allow_trajopt=allow_slow))
            if not allow_slow:
                checked_lifts.append(lift)
                pending_searches[id(lift)]=getattr(transport,'resume_loaded_search',None)
            passed=bool(transport.success and getattr(transport,'prepared_dynamics',None) is not None)
            attempts.append(dict(lift_end_joints_rad=end,transport_status=str(transport.status),
                passed=passed,timing_certified=getattr(transport,'prepared_dynamics',None) is not None))
            attempts[-1]['search_tier'] = 'complete' if allow_slow else 'interpolated'
            if passed:
                selected=transport
            elif first_lift_only:
                raise AlternateLiftSearchDeferred
            return passed
        try:
            try:
                lift=self.lift_path(target,start=start,tool=tool,obj=obj,rise_m=rise_m,
                    timing_override=parameters,continuation=continuation)
                if not lift.success and not first_lift_only:
                    allow_slow = True
                    # Physics/world/hand are unchanged within this query. Each
                    # lift is already checked and timed; resume its transport
                    # fallback instead of regenerating the whole lift search.
                    for checked in checked_lifts:
                        raise_pending_interrupt()
                        if getattr(self,'planning_cancel',None) is not None and self.planning_cancel.is_set():
                            raise CancelledError('Next-pick snapshot superseded')
                        if continuation(checked):
                            lift=checked
                            break
            except AlternateLiftSearchDeferred:
                lift=PlannedTrajectory(False,'DEFERRED_ALTERNATE_LIFT_SEARCH',tuple(PIPER_ARM_JOINT_NAMES))
            if lift.success and selected is None:
                lift=PlannedTrajectory(False,'NO_CERTIFIED_LIFT_TRANSPORT_PAIR',tuple(PIPER_ARM_JOINT_NAMES))
            passed=bool(lift.success and selected is not None)
            search_complete=lift.status!='DEFERRED_ALTERNATE_LIFT_SEARCH'
            lift.prepared_loaded_route=dict(transport=selected,attempts=attempts)
            return lift
        finally:
            write_json(self.cycle_dir/f'{label_prefix}loaded_pair_search.json',dict(
                target=target['name'],start_joints_rad=np.asarray(start),hand_angle_rad=angle,
                planned_lift_rise_m=float(rise_m),
                passed=passed,search_complete=search_complete,first_lift_only=first_lift_only,
                attempts=attempts,wall_s=time.perf_counter()-began))

    def reuse_preflight_loaded_transfer(self, choice):
        from .grasp_piper_planning import enabled,reuse_actual_preflight
        if enabled(self):return reuse_actual_preflight(self,choice)
        from .grasp_route_reuse import load_selected_route
        target = choice['target']
        report = dict(passed=False, source='selected_preflight_actual_state_revalidation',
                      target=target['name'], fresh_search_started=False)
        began = time.perf_counter()
        def reject(reason):
            report['reason'] = reason
            return None
        try:
            if self.attached != target['index']:
                return reject('wrong_actual_payload')
            positions, boundary, provenance = load_selected_route(choice, PIPER_ARM_JOINT_NAMES)
            report.update(provenance)
            measured = self.q()
            report['start_adjustment_rad'] = (measured-positions[0]).tolist()
            positions[0] = measured
            if not self.planner.check_source_joint_limits(PIPER_ARM_JOINT_NAMES, positions)['passed']:
                return reject('actual_start_joint_limits')
            _, obj, local = self.carried_pose()
            lift_tool = pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES, positions[boundary]))
            end_tool = pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES, positions[-1]))
            lifted, released = self.frame() @ lift_tool @ local, self.frame() @ end_tool @ local
            report['actual_payload_lift_m'] = float(lifted[2, 3]-(self.frame() @ obj)[2, 3])
            if report['actual_payload_lift_m'] < .10:
                return reject('actual_payload_lift_insufficient')
            dimensions = np.asarray(self.assets[target['index']].dimensions_m)
            half = abs(released[:3, :3]) @ dimensions/2
            report['actual_release_center_world_m'] = released[:3, 3].tolist()
            if not release_center_is_safe(released[:3, 3], dimensions, half,
                                           SCENE2_BELT_TOP_Z_M, SCENE2_BELT_WIDTH_M):
                return reject('actual_payload_outside_release_region')
            proof = self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
                source_cubic_collision_samples(positions, interpolation='natural'), target['name'],
                contact_link_names=self.contact_links)
            report['source_collision_proof'] = proof
            if not proof['passed']:
                return reject('actual_combined_curve_collision')
            opening = self.opening_sweep_at(positions[-1])
            report['opening_sweep'] = opening
            if not opening['passed']:
                return reject('actual_release_opening_collision')
            candidate = PlannedTrajectory(True, 'REUSED_PREFLIGHT_ACTUAL_STATE_CHECKED',
                tuple(PIPER_ARM_JOINT_NAMES), positions=positions, selected_goal=positions[-1])
            candidate.velocities = np.gradient(positions, candidate.interpolation_dt, axis=0)
            parameters = self.timing_parameters()
            if not self.prepare_plan_timing(candidate, 'reused_loaded_chain', parameters=parameters):
                return reject('actual_dynamics_infeasible')
            prepared = reuse_prepared_dynamics(candidate.prepared_dynamics, positions,
                PIPER_ARM_JOINT_NAMES, parameters, self.dynamics.model_signature)
            if prepared is None:
                raise RuntimeError('Reused route timing does not bind actual payload/source')
            proof = self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
                prepared[0].collision_samples(), target['name'], contact_link_names=self.contact_links)
            report['retimed_collision_proof'] = proof
            if not proof['passed']:
                return reject('retimed_actual_curve_collision')
            report.update(passed=True, reason='selected_route_retimed_and_revalidated', lift_boundary=boundary)
            return candidate, boundary
        finally:
            report['wall_s'] = time.perf_counter()-began
            write_json(self.cycle_dir/'preflight_route_reuse.json', report)

    def revalidate_paired_transport(self,plan,target):
        report=dict(passed=False,source='post_lift_measured_payload_and_joint_state')
        def finish(reason):
            report['reason']=reason
            write_json(self.cycle_dir/'paired_transport_revalidation.json',report)
        if plan is None or not plan.success:
            finish('missing_paired_transport');return None
        if self.attached!=target['index']:
            finish('wrong_actual_payload');return None
        positions=np.asarray(plan.positions,dtype=float).copy()
        if positions.ndim!=2 or len(positions)<2 or positions.shape[1]!=6 or not np.isfinite(positions).all():
            finish('invalid_paired_source');return None
        measured=self.q()
        if np.asarray(measured).shape!=(6,) or not np.isfinite(measured).all():
            finish('invalid_measured_joint_state');return None
        report['start_adjustment_rad']=(measured-positions[0]).tolist()
        positions[0]=measured
        _,_,local=self.carried_pose()
        final_tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,positions[-1]))
        final_object=self.frame()@final_tool@local
        dimensions=np.asarray(self.assets[target['index']].dimensions_m)
        half=abs(final_object[:3,:3])@dimensions/2
        report['actual_release_center_world_m']=final_object[:3,3].tolist()
        if not release_center_is_safe(final_object[:3,3],dimensions,half,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M):
            finish('actual_payload_outside_release_region');return None
        candidate=PlannedTrajectory(True,'MEASURED_STATE_REVALIDATED_PAIRED_TRANSPORT',
            tuple(PIPER_ARM_JOINT_NAMES),positions=positions,selected_goal=positions[-1])
        proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
            source_cubic_collision_samples(positions,interpolation='natural'),target['name'],
            contact_link_names=self.contact_links)
        report['source_collision_proof']=proof
        if not proof['passed']:
            finish('actual_payload_source_collision');return None
        opening=self.opening_sweep_at(positions[-1]);report['opening_sweep']=opening
        if not opening['passed']:
            finish('actual_hand_opening_collision');return None
        parameters=self.timing_parameters()
        if not self.prepare_plan_timing(candidate,'paired_transport',parameters=parameters):
            finish('actual_dynamics_infeasible');return None
        prepared=reuse_prepared_dynamics(candidate.prepared_dynamics,positions,PIPER_ARM_JOINT_NAMES,
            parameters,self.dynamics.model_signature)
        if prepared is None:
            finish('actual_dynamics_source_binding_failed')
            raise RuntimeError('Paired transport timing did not bind measured payload/source')
        proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
            prepared[0].collision_samples(),target['name'],contact_link_names=self.contact_links)
        report['retimed_collision_proof']=proof
        if not proof['passed']:
            finish('retimed_actual_payload_collision');return None
        report['passed']=True;finish('paired_geometry_retimed_and_revalidated')
        return candidate

    def screen_predicted_payload(self,joints,target,width):
        from .grasp_payload_screen import predicted_payload_self_clearance
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        angle=float(np.interp(width,self.jaw_gaps[::-1],self.jaw_angles[::-1]))
        return predicted_payload_self_clearance(self.planner,self.hand,PIPER_ARM_JOINT_NAMES,
            joints,target,angle,original)

    def preflight_loaded_transfer(self,joints,target,width,parameters=None,first_lift_only=False,rise_m=None):
        if getattr(self,'attached',None) is not None:
            raise RuntimeError('Loaded preflight is only permitted before physical gripping')
        original=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        angle=float(np.interp(width,self.jaw_gaps[::-1],self.jaw_angles[::-1]))
        parameters=(self.predicted_grasp_timing(joints,target,width) if parameters is None else parameters)
        report=dict(passed=False,prediction_only=True,checked_before_physical_grip=True,
            target=target['name'],predicted_hand_angle_rad=angle,start_joints_rad=np.asarray(joints),
            lift_checked=False,transport_checked=False)
        began=time.perf_counter()
        try:
            self.hand.set_angle(angle)
            if not self.planner.attach_object(PIPER_ARM_JOINT_NAMES,joints,target['name']):
                report['reason']='PREDICTED_PAYLOAD_ATTACH_FAILED'
                return False,report['reason']
            tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,joints))
            obj=pose_matrix(target['center'],target['quaternion_wxyz'])
            local=invert_transform(tool)@obj
            path=self.plan_loaded_transfer(target,start=joints,tool=tool,obj=obj,parameters=parameters,
                hand_angle=angle,label_prefix='preflight_',first_lift_only=first_lift_only,rise_m=rise_m)
            pair=getattr(path,'prepared_loaded_route',None) or {}
            report['transport_checked']=bool(pair.get('attempts'))
            report['continuation_attempts']=pair.get('attempts',[])
            report['lift_checked']=True
            if not path.success:
                report['reason']=str(path.status)
                return False,report['reason']
            if pair.get('timing_deferred'):
                from .grasp_piper_planning import store_preflight
                if not self.prepare_plan_timing(pair['continuous'],'piper_complete_preflight',parameters=parameters):
                    report['reason']='PREDICTED_COMPLETE_ROUTE_DYNAMICS_INFEASIBLE'
                    return False,report['reason']
                report['combined_predicted_timing_checked']=True
                return store_preflight(self,target,joints,local,angle,path,report)
            if getattr(path,'prepared_dynamics',None) is None:
                report['reason']='PREDICTED_LIFT_MISSING_CERTIFIED_TIMING'
                return False,report['reason']
            samples=source_cubic_collision_samples(path.positions,interpolation='natural')
            proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,samples,target['name'],
                contact_link_names=self.contact_links)
            report['lift_collision_proof']=proof
            if not proof['passed']:
                report['reason']=proof.get('reason','PREDICTED_LIFT_COLLISION')
                return False,report['reason']
            end=np.asarray(path.positions[-1])
            transport=pair.get('transport')
            if transport is None or not transport.success:
                report['reason']='NO_CERTIFIED_LIFT_TRANSPORT_PAIR'
                return False,report['reason']
            if getattr(transport,'prepared_dynamics',None) is None:
                report['reason']='PREDICTED_TRANSPORT_MISSING_CERTIFIED_TIMING'
                return False,report['reason']
            source=self.cycle_dir/'loaded_transfer_preflight.npz'
            np.savez(source,lift_positions=path.positions,transport_positions=transport.positions,
                predicted_object_from_tool=local,hand_angle_rad=angle,
                joint_names=np.asarray(PIPER_ARM_JOINT_NAMES))
            report.update(passed=True,reason='PREDICTED_LIFT_TRANSPORT_RELEASE_CHECKED',
                source_paths=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                lift_end_joints_rad=end)
            return True,report['reason']
        except BaseException as error:
            report.update(error=str(error),error_type=type(error).__name__)
            raise
        finally:
            self.planner.detach_object()
            self.hand.set_angle(original)
            self.planner.enable_obstacle(target['name'],True)
            report['wall_s']=time.perf_counter()-began
            write_json(self.cycle_dir/'loaded_transfer_preflight.json',report)

    def release_goals(self,*,start=None,carried=None,target=None,parameters=None,hand_angle=None,label_prefix=''):
        start=self.q() if start is None else np.asarray(start)
        tool,obj,local=self.carried_pose() if carried is None else carried
        parameters=self.timing_parameters() if parameters is None else parameters
        index=self.attached if target is None else target['index']
        if index is None:
            raise RuntimeError('Release planning requires an actual or explicit predicted payload')
        rotations=[tool[:3,:3]]
        for axis in ('x','y'):
            for angle in (.35,-.35,.7,-.7,1.05,-1.05):
                rotations.append(tool[:3,:3]@Rotation.from_euler(axis,angle).as_matrix())
        for yaw in np.linspace(0.,2*np.pi,8,endpoint=False):
            rotations.append(Rotation.from_euler('z',yaw).as_matrix()@np.diag([1.,-1.,-1.]))
        positions=[];quats=[];world_from_base=self.frame();base_from_world=invert_transform(world_from_base)
        dimensions=np.asarray(self.assets[index].dimensions_m)
        for r in rotations:
            object_rotation=world_from_base[:3,:3]@r@local[:3,:3]
            half=abs(object_rotation)@dimensions/2
            for center_world in release_centers_world(dimensions,half,
                    SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M):
                center=(base_from_world@np.r_[center_world,1.])[:3]
                positions.append(center-r@local[:3,3]);quats.append(matrix_to_quat_wxyz(r))
        groups=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,start,positions,quats)
        options=sorted([row for group in groups for row in group],key=lambda row:row['score'])
        if options:
            static=self.dynamics.static_reports([row['joint_positions'] for row in options],
                PIPER_ARM_JOINT_NAMES,parameters)
            write_json(self.cycle_dir/f'{label_prefix}release_static_holding.json',dict(
                input_goals=len(options),checks=static,effort_limits_nm=self.parameters['effort_limits_nm']))
            options=[row for row,report in zip(options,static) if report['passed']]
        original=(float(self.robot.data.joint_pos[0,self.drive_ids[0]]) if hand_angle is None else float(hand_angle))
        retained=options;checks=[]
        try:
            # A route checked with closed fingers does not certify that the
            # gripper can open beside the belt/stop at the release endpoint.
            for angle in np.linspace(original,0.,max(2,int(np.ceil(abs(original)/.05))+1)):
                if not retained:
                    break
                self.hand.set_angle(float(angle))
                valid=self.planner.check_states(PIPER_ARM_JOINT_NAMES,
                    [row['joint_positions'] for row in retained])
                clearances=world_clearance_reports(self.planner,PIPER_ARM_JOINT_NAMES,
                    [row['joint_positions'] for row in retained])
                before=len(retained)
                retained=[row for row,clear,gap in zip(retained,valid,clearances) if clear and gap['passed']]
                checks.append(dict(angle_rad=float(angle),checked=before,retained=len(retained)))
        finally:
            self.hand.set_angle(original)
        write_json(self.cycle_dir/f'{label_prefix}release_opening_sweep.json',dict(input_goals=len(options),
            retained_goals=len(retained),checks=checks,world_and_self_checked=True))
        return retained

    def transport_path(self,target,*,start=None,carried=None,parameters=None,hand_angle=None,label_prefix='',
                       allow_trajopt=True):
        start=self.q() if start is None else np.asarray(start)
        options=self.release_goals(start=start,carried=carried,target=target,parameters=parameters,
            hand_angle=hand_angle,label_prefix=label_prefix);records=[]
        for offset in range(0,len(options),24):
            paths=self.planner.plan_fixed_goal_options_interpolated(PIPER_ARM_JOINT_NAMES,start,
                [row['joint_positions'] for row in options[offset:offset+24]],
                maximum_joint_speed_rad_s=5.,collision_sample_count=96)
            valid=[plan for plan in paths if plan.success]
            curves=[source_cubic_collision_samples(plan.positions,interpolation='natural') for plan in valid]
            while valid:
                proofs=self.planner.check_attached_transfer_batch(PIPER_ARM_JOINT_NAMES,curves,
                    target['name'],first_valid_only=True)
                if not proofs:
                    break
                records.extend(proofs)
                for plan,proof in zip(valid,proofs):
                    if proof['passed']:
                        label=f'{label_prefix}transport_option_{len(records):03d}'
                        proof['timing_passed']=(self.prepare_plan_timing(plan,label) if parameters is None else
                            self.prepare_plan_timing(plan,label,parameters=parameters))
                        if proof['timing_passed']:
                            write_json(self.cycle_dir/f'{label_prefix}transport_alternatives.json',records)
                            return plan
                valid=valid[len(proofs):];curves=curves[len(proofs):]
        def complete_search():
            for option in options[:4]:
                raise_pending_interrupt()
                if getattr(self,'planning_cancel',None) is not None and self.planning_cancel.is_set():
                    raise CancelledError('Next-pick snapshot superseded')
                stages=['trajopt']
                if not getattr(getattr(self,'args',None),'disable_graph_fallback',False):
                    stages.append('graph')
                for stage in stages:
                    began=time.perf_counter()
                    if stage=='graph':
                        from .grasp_graph_path import graph_joint_path
                        plan=graph_joint_path(self.planner,PIPER_ARM_JOINT_NAMES,start,option['joint_positions'])
                    else:
                        plan=self.planner.plan_joint_positions(PIPER_ARM_JOINT_NAMES,start,option['joint_positions'],
                            max_attempts=3,timeout=3.,enable_graph=False)
                    row=dict(stage='transport_'+stage,status=str(plan.status),wall_s=time.perf_counter()-began)
                    records.append(row)
                    if not plan.success:
                        row['passed']=False;continue
                    curve=source_cubic_collision_samples(plan.positions,interpolation='natural')
                    proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,curve,target['name'])
                    row.update(proof)
                    if proof['passed']:
                        label=f'{label_prefix}transport_{stage}'
                        row['timing_passed']=(self.prepare_plan_timing(plan,label) if parameters is None else
                            self.prepare_plan_timing(plan,label,parameters=parameters))
                        if row['timing_passed']:
                            write_json(self.cycle_dir/f'{label_prefix}transport_alternatives.json',records)
                            return plan
            write_json(self.cycle_dir/f'{label_prefix}transport_alternatives.json',records)
            return PlannedTrajectory(False,'NO_CONTINUOUS_LOADED_ROUTE',tuple(PIPER_ARM_JOINT_NAMES))
        if allow_trajopt:
            return complete_search()
        write_json(self.cycle_dir/f'{label_prefix}transport_alternatives.json',records)
        deferred=PlannedTrajectory(False,'DEFERRED_LOADED_TRANSPORT_FALLBACK',tuple(PIPER_ARM_JOINT_NAMES))
        # Query-local continuation captures these exact goals and collision
        # results. Never persist it or reuse it after a measured-state change.
        deferred.resume_loaded_search=complete_search
        return deferred

    def select(self,response):
        from .grasp_piper_planning import enabled
        if enabled(self) and getattr(self.args,'grasp_insertion_mode','backoff')=='original':
            from .grasp_source_planning import select_with_piper_source
            return select_with_piper_source(self,response)
        refiner=getattr(self,'pad_refiner',None)
        if refiner is not None:refiner.clear()
        report_progress(self,'ranking_observed_grasps',instance_rank=int(response['metadata']['selected_instance_rank']))
        data=np.load(response['predictions']);poses=data['poses_robot_m'];scores=data['scores']
        obs=np.load(Path(response['predictions']).parent/'observed_instances.npz')
        mask=obs['masks'][int(obs['target_mask_index'])]
        selected=mask[obs['pixels'][:,1],obs['pixels'][:,0]]
        target_points=obs['points_robot_m'][selected]
        boxes=self.sync_world()
        # Simulator truth is used only to associate the perceived instance and
        # synchronize collision obstacles, never to synthesize a grasp pose.
        centroid=np.median(target_points,axis=0)
        boxes=sorted((box for box in boxes if box['index'] not in self.finished),
            key=lambda box:np.linalg.norm(np.asarray(box['center'])-centroid))
        if not boxes:
            return None
        # Open fingers must clear the target as well as its neighbors. Unlike
        # vacuum contact, insertion does not require disabling this obstacle.
        target=boxes[0]
        if np.linalg.norm(np.asarray(target['center'])-centroid)>.5*np.linalg.norm(target['dimensions'])+.03:
            write_json(self.cycle_dir/'instance_association_failure.json',dict(observed_centroid=centroid,
                nearest_collision_object=target,reason='Observed instance is not near any remaining parcel'))
            return None
        if getattr(self.args,'parcel_reposition',False):
            if self.reposition_workspace is None:
                raise RuntimeError('Repositioning has no frame-bound capture workspace')
            from .grasp_reposition import cache_reposition_observation
            cache_reposition_observation(self.reposition_observations,target['index'],dict(
                target=target,points=target_points.copy(),capture_id=getattr(self,'reposition_capture_id',None),
                source_predictions=response['predictions'],workspace_bounds_robot_m=(
                    getattr(self,'reposition_workspace_nominal',None) or self.reposition_workspace),
                pixels=obs['pixels'][selected].copy(),reference_depth_m=obs['points_camera_m'][selected,2].copy()))
        if target['index'] in self.deferred or not len(poses):
            return None
        camera_axis=(poses[0,:3,:3]@data['poses_camera_m'][0,:3,:3].T)[:,2]
        if getattr(self.args,'parcel_collision_proxy','obb')=='convex-boxes':
            self.collision_target_index=target['index']
            self.sync_world()
        if refiner is not None:refiner.set_target(target)
        q=self.q();records=[]
        world=dict(boxes=self.boxes(),arm_q=q,
            robot_frame_world_m=self.frame(),static_boxes=scene2_static_cuboids_robot(),
            hand_joints_rad=self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy(),
            target=target,observed_centroid=centroid,start_status=self.planner.check_state(PIPER_ARM_JOINT_NAMES,q),
            perception_predictions=str(Path(response['predictions']).resolve()),
            robot_collision_model=getattr(self.planner,'model_provenance',None),
            max_grasp_width_m=self.args.max_grasp_width,
            selected_instance_rank=response['metadata']['selected_instance_rank'])
        world['target_pad_collision_model']=getattr(self.args,'target_pad_collision_model','conservative')
        if getattr(self.args,'parcel_collision_proxy','obb') in ('convex-boxes','oriented-obb'):
            world.update(parcel_collision_boxes=self._planner_parcel_boxes,
                collision_proxy=self.args.parcel_collision_proxy,
                target_keeps_original_obb=self.args.parcel_collision_proxy=='convex-boxes')
        write_json(self.cycle_dir/'planning_world.json',world)
        write_json(self.cycle_dir/f"planning_world_{Path(response['predictions']).parent.name}.json",world)
        # A parallel jaw grasp has only a 180-degree jaw symmetry, not the
        # arbitrary suction-axis rolls used by the original vacuum tool.
        expanded=[]
        original=getattr(self.args,'grasp_insertion_mode','backoff')=='original'
        if original and getattr(self.args,'grasp_ranking','learned')!='learned':
            raise ValueError('Original prediction mode cannot reorder learned scores')
        refinement=getattr(self,'contact_refinements',{}).pop(target['index'],None)
        if original:
            refinement=None
        refinement_index=None
        if refinement is not None:
            refinement_index=len(poses)
            poses=np.concatenate((poses,np.asarray(refinement['pose'])[None]))
            scores=np.r_[scores,refinement['score']]
            records.append(dict(stage='tactile_centering_proposal',proposal=refinement,
                current_observation=response['predictions'],synthetic_pool_index=refinement_index))
        ranking=getattr(self.args,'grasp_ranking','learned' if original else 'stability')
        up_base=self.frame()[:3,:3].T@np.asarray([0.,0.,1.])
        from .grasp_piper_planning import enabled,reachable_original_ids
        reachable=None
        if original and enabled(self):
            began=time.perf_counter();reachable=reachable_original_ids(poses,q)
            records.append(dict(stage='analytic_endpoint_screening',input_poses=len(poses),
                reachable_poses=len(reachable),wall_s=time.perf_counter()-began))
        for i in (np.argsort(-scores,kind='stable') if original else np.argsort(scores)[::-1]):
            if reachable is not None and int(i) not in reachable:continue
            raise_pending_interrupt()
            if getattr(self,'planning_cancel',None) is not None and self.planning_cancel.is_set():
                raise CancelledError('Next-pick snapshot superseded')
            report_progress(self,'ranking_observed_grasps',candidate=int(i),expanded=len(expanded))
            # Actual pads extend 70 mm along the insertion axis. Search within
            # their contact span, retaining the learned orientation/contact.
            for back in ((0.,) if i==refinement_index else insertion_backoffs(
                    getattr(self.args,'grasp_insertion_mode','backoff'))):
                for symmetric in ((False,) if original else (False,True)):
                    pose=poses[i].copy();pose[:3,3]-=back*pose[:3,2]
                    if symmetric:
                        pose[:3,:2]*=-1
                    if any(same_failed_contact(pose,old) for old in self.failed_poses):
                        continue
                    local=(target_points-pose[:3,3])@pose[:3,:3]
                    support = None
                    if original:
                        support = observed_sweep_support(local, self.jaw_gaps,
                            self.pad_z_centers, self.pad_half_extents)
                        if not support['supported']:
                            records.append(dict(candidate=int(i), stage='observed_closing_support', **support))
                            continue
                    if original:
                        # Width and gravity diagnostics cannot change learned
                        # ranking. Solve them only if this pose reaches preflight.
                        expanded.append((int(i),pose,back,None,None,
                            dict(observed_sweep_support=support)))
                        continue
                    geometry=observed_pad_contact(local,self.jaw_angles,self.jaw_gaps,
                        self.pad_z_centers,self.pad_half_extents,self.args.max_grasp_width)
                    if (i==refinement_index and refinement.get('refinement_mode')=='pad-seat'):
                        from .grasp_tactile_centering import recenter_seated_contact
                        centered=recenter_seated_contact(pose,target_points,
                            (self.jaw_angles,self.jaw_gaps,self.pad_z_centers,self.pad_half_extents),
                            camera_axis,self.args.max_grasp_width)
                        records.append(dict(stage='seated_contact_recentering',candidate=int(i),
                            jaw_symmetry=symmetric,report=centered))
                        if centered['available']:
                            pose=centered['pose'];geometry=dict(centered['geometry'])
                            geometry['seated_contact_recentering']={key:value for key,value in centered.items()
                                if key not in ('geometry','pose')}
                            local=(target_points-pose[:3,3])@pose[:3,:3]
                    if geometry is None:
                        continue
                    if any(same_failed_contact(pose,old) for old in self.failed_poses):
                        continue
                    span=np.asarray(geometry['closing_span_m'])
                    if i!=refinement_index and ranking not in ('learned','observed-antipodal') and pose[2,2]<-.75 and span[0]<-.015 and span[1]>.015:
                        # Refine only an observed two-sided top grip. A single
                        # visible face is not enough to infer its hidden center.
                        offset=float(np.mean(span))
                        if abs(offset)<.015:
                            pose[:3,3]+=offset*pose[:3,0]
                            local[:,0]-=offset
                            geometry=observed_pad_contact(local,self.jaw_angles,self.jaw_gaps,
                                self.pad_z_centers,self.pad_half_extents,self.args.max_grasp_width)
                            if geometry is None:
                                continue
                            span=np.asarray(geometry['closing_span_m'])
                    visibility=contact_visibility_report(span,pose[:3,0],camera_axis)
                    geometry['contact_visibility']=visibility
                    if not visibility['passed']:
                        continue
                    if np.min(abs(span))>self.args.max_grasp_width/2:
                        continue
                    if ranking in ('visible-body','contact-patch'):
                        geometry['visible_body']=visible_body_report(local,pose[:3,0],camera_axis,
                            self.args.max_grasp_width)
                    if ranking in ('contact-patch','observed-antipodal'):
                        geometry['pad_patch']=observed_pad_patch(local,geometry,
                            camera_axis_local=pose[:3,:3].T@camera_axis)
                    median=np.median(local,axis=0)
                    utility,lever=gravity_stability_utility(scores[i],median,
                        pose[:3,:3].T@up_base)
                    expanded.append((int(i),pose,back,utility,lever,geometry))
        if not expanded:
            return None
        if original:
            expanded.sort(key=lambda item:float(scores[item[0]]),reverse=True)
        else:
            expanded.sort(key=lambda item:(item[0]==refinement_index,
                *grasp_ranking_key(scores[item[0]],item[3],ranking,item[2],
                    item[5].get('visible_body',{}).get('preferred',False),
                    item[5].get('pad_patch',{}).get('score',0.),
                    item[5].get('pad_patch',{}).get('visible_normal_contradiction',False),
                    item[5].get('pad_patch',{}).get('available',False),
                    item[5].get('pad_patch',{}).get('bilateral_outward_normal_evidence',False))),reverse=True)
        pre=np.asarray([pose[:3,3]-.015*pose[:3,2] for _,pose,_,_,_,_ in expanded])
        quats=np.asarray([matrix_to_quat_wxyz(pose[:3,:3]) for _,pose,_,_,_,_ in expanded])
        cached_pairs=None
        if original and enabled(self):
            from .grasp_piper_planning import admit_closing_pairs,PackagePlanningBudget
            self.package_planning_budget=PackagePlanningBudget()
            began=time.perf_counter()
            cached_pairs=self.planner.analytic_batch_continuous_goal_pairs(PIPER_ARM_JOINT_NAMES,q,
                pre,quats,[item[1][:3,3] for item in expanded],quats,fallback_to_numerical=False)
            if len(cached_pairs)!=len(expanded):raise RuntimeError('Incomplete Piper package IK batch')
            records.append(dict(stage='package_batch_pair_ik',wall_s=time.perf_counter()-began,
                candidate_count=len(expanded),feasible_pose_count=sum(row['success'] for row in cached_pairs),
                policy='piper_batch_pair_ik_then_jaw_contact_admission'))
            keep,admitted_pairs=admit_closing_pairs(self,expanded,cached_pairs,records,target['name'])
            expanded=[expanded[index] for index in keep];pre=pre[keep];quats=quats[keep]
            cached_pairs=admitted_pairs
        deferred_branches=[]
        tiered=getattr(self.args,'loaded_pair_search','exhaustive')=='tiered'
        def schedule():
            batch_size=int(getattr(self.args,'grasp_ik_batch_size',20))
            if batch_size<1:
                raise ValueError('IK batch size must be positive')
            for offset in range(0,len(expanded),batch_size):
                raise_pending_interrupt()
                if getattr(self,'planning_cancel',None) is not None and self.planning_cancel.is_set():
                    raise CancelledError('Next-pick snapshot superseded')
                pending=getattr(self,'ready_next_planning',None)
                if enabled(self) and pending is not None:
                    ready=pending.get('initial_plan_future',pending['planning_future'])
                    if ready.done():
                        hint=GraspSortingTask.adopt_next_planning(self,pending['cycle'],0)
                        if hint is not None:raise BackgroundChoiceReady(hint)
                        if refiner is not None:refiner.set_target(target)
                page=expanded[offset:offset+batch_size]
                report_progress(self,'batch_pregrasp_ik',pose_count=len(page),
                    offset=offset,total_poses=len(pre))
                began=time.perf_counter()
                if cached_pairs is not None:
                    pairs=cached_pairs[offset:offset+batch_size]
                    solutions=[row.get('pair_candidates',[]) if row['success'] else [] for row in pairs]
                elif enabled(self):
                    pairs=self.planner.analytic_batch_continuous_goal_pairs(PIPER_ARM_JOINT_NAMES,q,
                        pre[offset:offset+batch_size],quats[offset:offset+batch_size],
                        [item[1][:3,3] for item in page],quats[offset:offset+batch_size],fallback_to_numerical=False)
                    solutions=[row.get('pair_candidates',[]) if row['success'] else [] for row in pairs]
                else:
                    solutions=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,q,
                        pre[offset:offset+batch_size],quats[offset:offset+batch_size])
                if len(solutions)!=len(page):
                    raise RuntimeError('Analytic IK batch lost candidate correspondence')
                records.append(dict(stage='batch_pregrasp_ik',poses=len(page),offset=offset,
                    total_ranked_poses=len(pre),wall_s=time.perf_counter()-began,
                    valid_branches=[len(x) for x in solutions],target_name=target['name'],
                    target_index=target['index'],
                    candidate_evidence=[dict(candidate=item[0],insertion_backoff_m=item[2],
                        pregrasp_position_m=position,pregrasp_quaternion_wxyz=quaternion,
                        bilateral_visible_patch=item[5].get('pad_patch',{}).get('available',False),
                        bilateral_outward_normal_evidence=item[5].get('pad_patch',{}).get(
                            'bilateral_outward_normal_evidence',False))
                        for item,position,quaternion in zip(page,pre[offset:offset+batch_size],
                            quats[offset:offset+batch_size])],
                    insertion_mode=getattr(self.args,'grasp_insertion_mode','backoff'),
                    depth_summary=[dict(insertion_backoff_m=depth,
                        observed_supported_poses=sum(item[2]==depth for item in page),
                        world_clear_ik_branches=sum(len(branches) for item,branches in zip(page,solutions)
                            if item[2]==depth)) for depth in sorted({item[2] for item in page})]))
                for item,quat,branches in zip(page,quats[offset:offset+batch_size],solutions):
                    if original and enabled(self):
                        if self.package_planning_budget.exhausted(records,target['name']):return
                        pass_budget=getattr(self,'planning_pass_budget',None)
                        if pass_budget is not None and pass_budget.exhausted(records,target['name']):return
                        from .grasp_piper_planning import prepare_candidate_approach
                        selected_branch=prepare_candidate_approach(self,q,branches,records,item[0])
                        if selected_branch is not None:yield item,quat,selected_branch,False
                        continue
                    for branch in branches[:3]:
                        yield item,quat,branch,tiered
            # Deferred means incomplete, never geometrically infeasible.
            # No original branch or alternate lift is discarded by this tier.
            yield from deferred_branches
        for item,quat,branch,first_lift_only in schedule():
            raise_pending_interrupt()
            if getattr(self,'planning_cancel',None) is not None and self.planning_cancel.is_set():
                raise CancelledError('Next-pick snapshot superseded')
            if enabled(self):
                from .grasp_piper_planning import ready_background_choice
                hint=ready_background_choice(self)
                if hint is not None:raise BackgroundChoiceReady(hint)
                if refiner is not None:refiner.set_target(target)
            i,pose,back,selection_score,gravity_lever,geometry=item
            report_progress(self,'checking_grasp_and_loaded_route',candidate=int(i),target=target['name'])
            goal=np.asarray(branch['joint_positions'])
            approach=branch.get('_checked_pregrasp_plan')
            contact=branch.get('_checked_contact_plan')
            if contact is None:
                contact=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,goal,
                    pose[:3,3],quat,minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
            records.append(dict(candidate=i,stage='contact',status=contact.status))
            if not contact.success:
                continue
            if '_checked_contact_cubic_samples' in branch:
                records.append(dict(candidate=i,stage='contact_cubic',passed=True,reused_same_query_proof=True,
                    samples=branch['_checked_contact_cubic_samples']))
            else:
                samples=source_cubic_collision_samples(contact.positions,interpolation='natural')
                clear=np.asarray(self.planner.check_states(PIPER_ARM_JOINT_NAMES,samples),dtype=bool)
                records.append(dict(candidate=i,stage='contact_cubic',passed=bool(np.all(clear)),
                    samples=len(samples),failed_sample_indices=np.flatnonzero(~clear).tolist()))
                if not np.all(clear):continue
            if '_checked_closing_sweep' in branch:
                safe,sweep=True,branch['_checked_closing_sweep']
            else:safe,sweep=self.closing_sweep_clear(contact.positions[-1],target['name'])
            records.append(dict(candidate=i,stage='closing_sweep',passed=safe,samples=sweep))
            if not safe:
                continue
            if original and 'width_source' not in geometry:
                began=time.perf_counter()
                local=(target_points-pose[:3,3])@pose[:3,:3]
                observed=observed_pad_contact(local,self.jaw_angles,self.jaw_gaps,
                    self.pad_z_centers,self.pad_half_extents,self.args.max_grasp_width)
                # Unknown partial width keeps the existing full-aperture
                # assumption; no new rejection or model-pose correction.
                geometry.update(observed if observed is not None else dict(
                    observed_width_m=self.args.max_grasp_width,
                    contact_aperture_m=self.args.max_grasp_width,
                    width_source='unknown_full_aperture_preflight_assumption',
                    closed_width_verified=False,unseen_extent_bounded=False,
                    requires_contact_feedback=True))
                records.append(dict(candidate=i,stage='observed_width_preflight',
                    wall_s=time.perf_counter()-began,width_source=geometry['width_source']))
            width=geometry.get('contact_aperture_m',geometry['observed_width_m'])
            began=time.perf_counter()
            screen=self.screen_predicted_payload(contact.positions[-1],target,width)
            records.append(dict(candidate=i,stage='predicted_payload_self_screen',
                wall_s=time.perf_counter()-began,**screen))
            if not screen['passed']:
                continue
            predicted_timing=self.predicted_grasp_timing(contact.positions[-1],target,width)
            holding=self.dynamics.static_reports([contact.positions[-1]],
                PIPER_ARM_JOINT_NAMES,predicted_timing)[0]
            records.append(dict(candidate=i,stage='predicted_closed_grip_static',**holding))
            if not holding['passed']:
                continue
            # Piper completes approach/contact before loaded preflight. The
            # jaw adapter may additionally have proved a closing sweep.
            began=time.perf_counter()
            defer_trajopt=bool(first_lift_only and getattr(self.args,'defer_pregrasp_trajopt',False))
            if approach is None:
                approach=self.joint_path(q,goal,allow_trajopt=False,allow_graph=False)
            records.append(dict(candidate=i,stage='pregrasp_fast',status=approach.status,
                wall_s=time.perf_counter()-began,trajopt_allowed=False))
            if not approach.success and defer_trajopt:
                deferred_branches.append((item,quat,branch,False))
                continue
            if not approach.success:
                if getattr(self,'pad_refiner',None) is not None:
                    from .grasp_approach import staged_grasp_approach
                    approach,staging=staged_grasp_approach(self,q,goal)
                    records.append(dict(candidate=i,stage='staged_pregrasp',report=staging))
                if not approach.success:approach=self.joint_path(q,goal)
                records.append(dict(candidate=i,stage='pregrasp_trajopt_fallback',status=approach.status))
                if not approach.success:continue
            if approach.success:
                samples=source_cubic_collision_samples(approach.positions,interpolation='natural')
                if not unloaded_curve_clear(self,samples):
                    records.append(dict(candidate=i,stage='pregrasp_cubic',status='CONTINUOUS_CURVE_COLLISION'));continue
            began=time.perf_counter()
            rise_m=float(getattr(self.args,'lift_rise_m',.12))
            if getattr(self.args,'seating_clearance',False):
                if 'seating_clearance' not in geometry:
                    geometry['seating_clearance']=observed_seating_clearance(
                        (target_points-pose[:3,3])@pose[:3,:3],pose[:3,:3].T@up_base,
                        geometry.get('pad_center_z_m',GRASPGEN_DEPTH_M),rise_m)
                rise_m=geometry['seating_clearance']['planned_lift_rise_m']
            lift_ok,lift_status=self.preflight_loaded_transfer(contact.positions[-1],target,
                geometry.get('contact_aperture_m',geometry['observed_width_m']),
                parameters=predicted_timing,first_lift_only=first_lift_only,rise_m=rise_m)
            records.append(dict(candidate=i,stage='loaded_transfer_preflight',passed=lift_ok,status=lift_status,
                start_joints_rad=contact.positions[-1],predicted_grasp_width_m=width,
                first_lift_only=first_lift_only,wall_s=time.perf_counter()-began))
            if not lift_ok:
                if first_lift_only and lift_status=='DEFERRED_ALTERNATE_LIFT_SEARCH':
                    deferred_branches.append((item,quat,branch,False))
                continue
            began=time.perf_counter()
            records.append(dict(candidate=i,stage='pregrasp',status=approach.status,
                wall_s=time.perf_counter()-began,trajopt_allowed=not defer_trajopt))
            if not approach.success:
                if defer_trajopt:
                    deferred_branches.append((item,quat,branch,False))
                continue
            samples=source_cubic_collision_samples(approach.positions,interpolation='natural')
            if not unloaded_curve_clear(self,samples):
                records.append(dict(candidate=i,stage='pregrasp_cubic',status='CONTINUOUS_CURVE_COLLISION'));continue
            write_json(self.cycle_dir/'candidate_plans.json',records)
            source=(dict(kind='tactile_centering',**refinement) if i==refinement_index else
                dict(kind='current_graspgen',source_candidate=int(i),source_predictions=response['predictions']))
            learned=(np.asarray(refinement['source_learned_pose']) if i==refinement_index else poses[i])
            if original and not np.array_equal(pose,learned):
                raise RuntimeError('Original GraspGen pose changed before execution')
            if original:
                local=(target_points-pose[:3,3])@pose[:3,:3]
                selection_score,gravity_lever=gravity_stability_utility(scores[i],
                    np.median(local,axis=0),pose[:3,:3].T@up_base)
            return dict(candidate=i,score=float(scores[i]),pose=pose,target=target,
                original_prediction_preserved=bool(original),
                candidate_source=source,
                ranking_policy=ranking,
                insertion_mode=getattr(self.args,'grasp_insertion_mode','backoff'),
                translation_change_from_learned_m=float(np.linalg.norm(pose[:3,3]-learned[:3,3])),
                selection_score=selection_score,perception_predictions=response['predictions'],
                observed_gravity_lever_m=gravity_lever,
                planned_lift_rise_m=rise_m,
                predicted_pad_contact=geometry,
                learned_pose=learned,insertion_backoff_m=back,
                loaded_transfer_preflight=str(self.cycle_dir/'loaded_transfer_preflight.json'),
                pregrasp=approach,contact=contact,
                width=geometry.get('contact_aperture_m',geometry['observed_width_m']))
        self.planner.enable_obstacle(target['name'],True)
        write_json(self.cycle_dir/f"candidate_plans_rank_{response['metadata']['selected_instance_rank']}.json",records)
        return None

    def verify_reposition_change(self,observation):
        from .grasp_reposition import observed_reposition_change
        from .perception_geometry import points_inside_oriented_boxes
        self.sim.render();camera=self.scene['rgbd_camera'];camera.update(0.,force_recompute=True)
        depth=camera.data.output['distance_to_image_plane'][0].cpu().numpy().squeeze()
        pixels=np.asarray(observation['pixels']);z=depth[pixels[:,1],pixels[:,0]]
        k=camera.data.intrinsic_matrices[0].cpu().numpy()
        points=np.column_stack(((pixels[:,0]-k[0,2])*z/k[0,0],
            (pixels[:,1]-k[1,2])*z/k[1,1],z))
        extrinsic=camera_to_robot_extrinsic(camera.data.pos_w[0].cpu().numpy(),
            camera.data.quat_w_ros[0].cpu().numpy(),self.robot.data.root_pos_w[0].cpu().numpy(),
            self.robot.data.root_quat_w[0].cpu().numpy())
        points=camera_points_to_robot_m(points*1000.,extrinsic)
        measured=dict(zip(PIPER_ARM_JOINT_NAMES,self.q()))
        measured.update(zip(GRIPPER_JOINTS,self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy()))
        valid=np.isfinite(points).all(1)&np.isfinite(z)&(z>0.)
        excluded=np.zeros(len(points),dtype=bool)
        excluded[valid]=points_inside_oriented_boxes(points[valid],self.self_geometry.boxes(measured),margin_m=.005)
        report=observed_reposition_change(observation['reference_depth_m'],z,excluded)
        report.update(source_predictions=observation['source_predictions'],camera_frame=int(camera.frame[0]),
            robot_excluded_fraction=float(excluded.mean()))
        return report

    def observe_reposition_result(self,observation,contact_observed):
        checks=[]
        try:
            report=self.verify_reposition_change(observation);checks.append(dict(report))
            for distance in (.02,.05,.10):
                if (report['changed'] or not contact_observed or
                        report.get('robot_excluded_fraction',0.)<=.1):
                    break
                self.recover_failed_grasp(open_after=True,minimum_directional_distance_m=distance)
                report=self.verify_reposition_change(observation)
                checks.append(dict(report,minimum_directional_retreat_m=distance))
            return dict(report,observation_checks=checks)
        finally:
            write_json(self.cycle_dir/'reposition_observation_checks.json',checks)

    def try_reposition(self):
        if not getattr(self.args,'parcel_reposition',False) or self.attached is not None:
            return False
        refiner=getattr(self,'pad_refiner',None)
        if refiner is not None:refiner.clear()
        from .grasp_reposition import open_pad_push_geometry,closed_tip_push_geometry,pad_push_geometry,push_stroke_distances
        distances=push_stroke_distances(getattr(self.args,'reposition_stroke_distances_m',(.05,)))
        previous=getattr(self.robot,'_grasp_motor_mode_override',None)
        previous_arm_effort=(self.robot.data.joint_effort_target[:,self.arm_ids].clone()
            if getattr(self.args,'pusher_gravity_feedforward',False) else None)
        self.robot._grasp_motor_mode_override='position'
        try:
            if getattr(self.args,'parcel_edge_push',False):
                for distance in distances:
                    if GraspSortingTask.try_reposition_geometry(self,dict(pad_push_geometry(.7,side=-1),
                            requested_shift_m=distance,edge_push=True,surface_plane='feed_slope')):
                        return True
                return False
            if getattr(self.args,'parcel_edge_access',False):
                from .grasp_top_drag import try_observed_top_drag
                if try_observed_top_drag(self):return True
                if getattr(self.args,'edge_access_only',False):return False
            geometries=(open_pad_push_geometry(),pad_push_geometry(.7),closed_tip_push_geometry(),
                             pad_push_geometry(side=-1),pad_push_geometry(.7,side=-1),
                             pad_push_geometry(.7,distal_edge=True),pad_push_geometry(.7,side=-1,distal_edge=True),
                             dict(pad_push_geometry(.7,distal_edge=True),surface_plane='feed_slope'),
                             dict(pad_push_geometry(.7,side=-1,distal_edge=True),surface_plane='feed_slope'))
            for distance in distances:
                for geometry in geometries:
                    if GraspSortingTask.try_reposition_geometry(self,dict(geometry,requested_shift_m=distance)):
                        return True
            return False
        finally:
            if previous_arm_effort is not None:
                self.robot.set_joint_effort_target(previous_arm_effort,joint_ids=self.arm_ids)
            if previous is None:
                del self.robot._grasp_motor_mode_override
            else:
                self.robot._grasp_motor_mode_override=previous

    def prepare_empty_pusher_hand(self,label):
        report=dict(passed=False,all_parcels_remain_enabled=True)
        try:
            report['before']=self.empty_closing_sweep_at(self.q())
            if not report['before']['passed']:
                try:
                    self.recover_failed_grasp(open_after=True,require_closing_clearance=True)
                except NoCheckedRecoveryError as error:
                    report['error']=str(error);return False
                report['after']=self.empty_closing_sweep_at(self.q())
                report['passed']=bool(report['after']['passed'])
            else:
                report['passed']=True
            return report['passed']
        finally:
            write_json(self.cycle_dir/f'pusher_hand_preparation_{label}.json',report)

    def try_reposition_geometry(self,hand_geometry):
        from .grasp_reposition import (observed_push_proposals,
            closed_tip_push_geometry,pad_push_geometry,check_distal_target_contact,execute_guarded_push,
            push_target_collision_forecast,calibrated_support_normal,push_collision_state)
        source_dir=self.cycle_dir;gravity_up=self.frame()[:3,:3].T@np.asarray([0.,0.,1.])
        distance=float(hand_geometry.get('requested_shift_m',.05))
        edge_push=bool(hand_geometry.get('edge_push',False))
        surface_plane=hand_geometry.get('surface_plane')
        up=(calibrated_support_normal(scene2_static_cuboids_robot(),surface_plane,gravity_up)
            if surface_plane else gravity_up)
        closed=hand_geometry['hand_angle_rad']>.5
        mode_label='tip' if hand_geometry.get('contact_axis')=='tip' else ('outer_face_closed' if closed else 'outer_face_open')
        if hand_geometry.get('pad_side',1)<0:mode_label+='_opposite'
        if hand_geometry.get('distal_edge_contact',False):mode_label+='_distal_edge'
        if surface_plane:mode_label+='_surface_parallel'
        if distance!=.05:mode_label+=f'_shift_{distance*1000:g}mm'
        if edge_push:mode_label+='_edge_push'
        face_quantiles=(.5,.15,.85) if closed else (.5,)
        height_quantiles=(.15,.5,.85) if closed else (.85,)
        if hand_geometry.get('distal_edge_contact',False):height_quantiles=(*height_quantiles,.95)
        observations=sorted(self.reposition_observations.values(),
            key=lambda row:float(np.quantile(row['points']@gravity_up,.95)),reverse=True)
        for observation in observations:
            target=observation['target'];index=target['index']
            if index in self.finished or self.reposition_counts.get(index,0)>=4:
                continue
            support=next(box for box in scene2_static_cuboids_robot() if box['name']=='feed_slope')
            def observed_proposals(geometry):
                if edge_push:
                    from .grasp_edge_access import observed_edge_push_proposals
                    return observed_edge_push_proposals(observation['points'],support,
                        observation['workspace_bounds_robot_m'],gravity_up,geometry,stroke_limit_m=distance,
                        goal_overhang_m=getattr(self.args,'edge_goal_overhang_m',.025),
                        pre_distances_m=getattr(self.args,'reposition_prepose_distances_m',(.04,)))
                return observed_push_proposals(observation['points'],up,geometry,
                    observation['workspace_bounds_robot_m'],distance_m=distance,pitches_deg=(0.,-30.,30.,-60.,60.),
                    face_quantiles=face_quantiles,height_quantiles=height_quantiles,
                    pre_distances_m=getattr(self.args,'reposition_prepose_distances_m',(.04,)))
            proposals=observed_proposals(hand_geometry)
            if not proposals:
                continue
            self.collision_target_index=index
            self.sync_world()
            opening=self.check_full_opening()
            if not opening['passed']:
                self.recover_failed_grasp(open_after=True)
            self.position_empty_hand(0.,f'pusher_open_{index:02d}_{mode_label}')
            if closed:
                if not self.prepare_empty_pusher_hand(f'{index:02d}_{mode_label}'):
                    continue
                self.position_empty_hand(.7,f'pusher_close_{index:02d}_{mode_label}')
                actual=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                hand_geometry=(closed_tip_push_geometry(actual) if hand_geometry.get('contact_axis')=='tip'
                    else pad_push_geometry(actual,side=hand_geometry.get('pad_side',1),
                        distal_edge=hand_geometry.get('distal_edge_contact',False)))
                if surface_plane:hand_geometry['surface_plane']=surface_plane
                proposals=observed_proposals(hand_geometry)
            boxes=self.sync_world();target=next(box for box in boxes if box['index']==index)
            proxy,forecast_parcels=push_collision_state(target,self.collision_boxes(boxes))
            physical=self.frame()@pose_matrix(proxy['center'],proxy['quaternion_wxyz'])
            half=abs(physical[:3,:3])@(np.asarray(proxy['dimensions'])/2)
            safe=[];support_checks=[]
            for proposal in proposals:
                # Collision-state forecast only; the action contact point
                # and direction above remain exclusively RGB-D-derived.
                future=physical[:3,3]+self.frame()[:3,:3]@(
                    proposal['direction_robot']*proposal['requested_object_shift_m'])
                lower,upper=future-half,future+half
                passed=bool(lower[0]>=min(SCENE2_SLOPE_HIGH_X_M,SCENE2_SLOPE_LOW_X_M)+.005 and
                    upper[0]<=max(SCENE2_SLOPE_HIGH_X_M,SCENE2_SLOPE_LOW_X_M)-.005 and
                    lower[1]>=-SCENE2_BELT_WIDTH_M/2+.005 and upper[1]<=SCENE2_BELT_WIDTH_M/2-.005)
                support_proof=None
                if edge_push:
                    from .grasp_edge_access import edge_support_screen,side_push_support_vertices
                    vertices=side_push_support_vertices(self,index)
                    support_proof=edge_support_screen(proxy if vertices is None else target,support,gravity_up,
                        proposal['direction_robot'],proposal['requested_object_shift_m'],allow_end_overhang=True,
                        source_vertices_local=vertices)
                    passed=support_proof['passed']
                collision=push_target_collision_forecast(proxy,proposal,scene2_static_cuboids_robot()+forecast_parcels)
                passed=bool(passed and collision['passed'])
                support_checks.append(dict(direction_robot=proposal['direction_robot'],passed=passed,
                    edge_support=support_proof,
                    target_swept_collision=collision,
                    collision_geometry='same_named_target_and_neighbor_proxies_as_curobo',
                    predicted_collision_box_world_min_m=lower,predicted_collision_box_world_max_m=upper,
                    scope='Translation-only support forecast, not a rotation/settling guarantee'))
                if passed:safe.append(proposal)
            write_json(source_dir/f'push_support_checks_{index:02d}_{mode_label}.json',support_checks)
            proposals=safe
            if not proposals:
                continue
            groups=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,self.q(),
                [row['pre_position_robot_m'] for row in proposals],
                [row['quaternion_wxyz'] for row in proposals])
            checked=[dict(stage='batch_push_prepose_ik',proposals=proposals,
                hand_geometry=hand_geometry,hand_angle_rad=float(self.robot.data.joint_pos[0,self.drive_ids[0]]),
                valid_branches=[len(group) for group in groups],arm_q=self.q(),boxes=self.boxes(),
                static_boxes=scene2_static_cuboids_robot(),robot_frame_world_m=self.frame(),
                robot_collision_model=self.planner.model_provenance)]
            for proposal,branches in zip(proposals,groups):
                if self.reposition_counts.get(index,0)>=4:
                    break
                for branch in branches[:3]:
                    start=self.q();goal=np.asarray(branch['joint_positions'])
                    approach=self.joint_path(start,goal)
                    row=dict(proposal=proposal,stage='push_branch',approach_status=approach.status)
                    checked.append(row)
                    if not approach.success:
                        continue
                    free=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,goal,
                        proposal['start_position_robot_m'],proposal['quaternion_wxyz'],
                        minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
                    row['entry_status']=free.status
                    row['guarded_entry_from_prepose']=not free.success
                    push_start=free.positions[-1] if free.success else goal
                    self.planner.enable_obstacle(target['name'],False)
                    try:
                        push=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,push_start,
                            proposal['end_position_robot_m'],proposal['quaternion_wxyz'],
                            minimum_duration_s=.02,maximum_joint_speed_rad_s=.15,sample_spacing_m=.002)
                    finally:
                        self.planner.enable_obstacle(target['name'],True)
                    row['push_status']=push.status
                    if not push.success:
                        continue
                    row['contact_proof']=check_distal_target_contact(self.planner,PIPER_ARM_JOINT_NAMES,
                        source_cubic_collision_samples(push.positions,interpolation='natural'),
                        target['name'],proposal['allowed_contact_links'])
                    if not row['contact_proof']['passed']:
                        continue
                    number=len(self.reposition_events);self.cycle_dir=source_dir/f'reposition_{number:02d}'
                    self.cycle_dir.mkdir(parents=True,exist_ok=True)
                    event=dict(target=target['name'],index=index,source_predictions=observation['source_predictions'],
                        proposal=proposal,hand_geometry=hand_geometry,planning_checks=checked,
                        physical_attachment_used=False,runtime_actor_pose_override=False,sorting_pick=False)
                    if edge_push:event['kind']='observed_side_push_edge_access'
                    self.reposition_events.append(event)
                    self.reposition_counts[index]=self.reposition_counts.get(index,0)+1
                    before=self.parcels.data.object_link_pos_w[0,index].cpu().numpy().copy()
                    try:
                        write_json(self.cycle_dir/'push_proposal.json',event)
                        self.execute(approach,'reposition_approach')
                        # Rebind every segment to measured joints after motion.
                        free=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,self.q(),
                            proposal['start_position_robot_m'],proposal['quaternion_wxyz'],
                            minimum_duration_s=.02,maximum_joint_speed_rad_s=5.,sample_spacing_m=.005)
                        event['actual_entry_status']=free.status
                        event['guarded_entry_from_prepose']=not free.success
                        if free.success:
                            self.execute(free,'reposition_entry')
                        self.sync_world();self.planner.enable_obstacle(target['name'],False)
                        try:
                            push=self.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,self.q(),
                                proposal['end_position_robot_m'],proposal['quaternion_wxyz'],
                                minimum_duration_s=.02,maximum_joint_speed_rad_s=.15,sample_spacing_m=.002)
                        finally:
                            self.planner.enable_obstacle(target['name'],True)
                        if not push.success:
                            event['execution']=dict(executed=False,reason=push.status)
                        else:
                            guard=None
                            if edge_push:
                                from .grasp_edge_access import live_side_push_support
                                guard=lambda:live_side_push_support(self,target,support,gravity_up,
                                    proposal['direction_robot'])
                            event['execution']=execute_guarded_push(self,push,target,proposal['allowed_contact_links'],
                                live_support_guard=guard)
                        event['diagnostic_object_shift_world_m']=(
                            self.parcels.data.object_link_pos_w[0,index].cpu().numpy()-before)
                        event['object_truth_used_only_for_collision_and_diagnostics']=True
                        self.recover_failed_grasp(open_after=True)
                        event['observed_change']=self.observe_reposition_result(observation,
                            event.get('execution',{}).get('observed_target_contact',False))
                        if not event['observed_change']['changed']:
                            # A force-guarded contact with no observed motion must
                            # not reopen the same failed-grasp retry epoch.
                            break
                        self.open_empty_hand('post_reposition_open')
                        event['next_pick_hand_angle_rad']=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
                        event['next_capture_observation']=self.observe_reposition_result(observation,True)
                        self.deferred.discard(index);self.deferred_retried.discard(index)
                        self.local_probe_retries.pop(index,None);self.contact_refinements.pop(index,None)
                        return True
                    except BaseException as error:
                        event.update(error=str(error),error_type=type(error).__name__)
                        raise
                    finally:
                        write_json(self.out/'reposition_events.json',self.reposition_events)
                        write_json(self.cycle_dir/'reposition_result.json',event)
                        self.cycle_dir=source_dir
            write_json(source_dir/f'push_checks_{index:02d}_{mode_label}.json',checked)
        return False

    def run(self):
        return self.piper_runtime().run()

    def execute_seated_transfer(self,continuous,boundary,target,confirm_lift,release_at_endpoint):
        """Experimental jaw seating: measure the payload once before transporting."""
        if not 1<=boundary<len(continuous.positions)-1:
            raise ValueError('Seating requires separate lift and transfer source rows')
        self.next_release_context=None
        positions=np.asarray(continuous.positions[:boundary+1],dtype=float).copy()
        lift=PlannedTrajectory(True,'MEASURED_GRIP_SEATING_LIFT',tuple(PIPER_ARM_JOINT_NAMES),
            positions=positions,selected_goal=positions[-1])
        lift.velocities=np.gradient(positions,lift.interpolation_dt,axis=0)
        proof=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
            source_cubic_collision_samples(positions,interpolation='natural'),target['name'],
            contact_link_names=self.contact_links)
        report=dict(target=target['name'],source_lift_collision=proof,
            physical_attachment=False,one_measured_payload_rebind=True,
            mode='simulation_encoder_lift',fixed_relative_motion_is_not_a_grip_loss_proof=True)
        if not proof['passed'] or not self.prepare_plan_timing(lift,'physical_seating_lift'):
            raise PhysicalGraspFailure('Separated seating lift has no checked timed source')
        prepared=reuse_prepared_dynamics(lift.prepared_dynamics,lift.positions,lift.joint_names,
            self.timing_parameters(),model_signature=self.dynamics.model_signature)
        if prepared is None:
            raise PhysicalGraspFailure('Seating lift timing does not match measured payload')
        curve,_=prepared
        report['retimed_lift_collision']=self.planner.check_attached_transfer(PIPER_ARM_JOINT_NAMES,
            curve.collision_samples(),target['name'],contact_link_names=self.contact_links)
        if not report['retimed_lift_collision']['passed']:
            raise PhysicalGraspFailure('Retimed seating lift collision')
        self.piper_runtime().playback(lift,'physical_seating_lift')
        confirm_lift()
        began=time.perf_counter()
        self.refresh_carried_model(target,'seated_payload_world')
        transport=self.transport_path(target)
        report.update(transport_status=str(transport.status),
            measured_rebind_and_transport_plan_wall_s=time.perf_counter()-began,
            measured_tool_from_object=self.physical_carried_relative())
        write_json(self.cycle_dir/'seated_payload_transfer.json',report)
        if not transport.success:
            raise PhysicalGraspFailure('Measured seated payload has no checked transport path')
        self.set_next_release_context(transport)
        self.piper_runtime().playback(transport,'seated_transport',events=[
            dict(name='release_at_target',waypoint_index=len(transport.positions)-1,
                 callback=release_at_endpoint,abort_on_failure=True)])

    def pick(self,choice):
        asynchronous_source=bool(choice.get('planning_implementation')=='PiperSelectionRuntime' and
            not getattr(self.args,'piper_precommit_delivery',False))
        if not asynchronous_source:
            preflight=json.loads(Path(choice['loaded_transfer_preflight']).read_text())
            start=np.asarray(preflight.get('start_joints_rad',[]),dtype=float)
            if (preflight.get('passed') is not True or preflight.get('checked_before_physical_grip') is not True or
                    preflight.get('target')!=choice['target']['name'] or
                    start.shape!=(6,) or not np.isfinite(start).all() or
                    not np.allclose(start,choice['contact'].positions[-1],rtol=0.,atol=1e-9)):
                raise RuntimeError('Selected grasp has no matching complete loaded-route preflight')
        from .grasp_piper_runtime import join_checked_paths
        if asynchronous_source:
            from .grasp_loaded_hint import start_loaded_hint
            start_loaded_hint(self,choice)
        approach,contact_boundary=join_checked_paths(choice['pregrasp'],choice['contact'])
        from .grasp_parallel_opening import playback_controls
        opening_guard,opening_gate=playback_controls(self,choice)
        opening_controls=(dict(hook=opening_guard,events=[dict(name='open_before_contact',
            waypoint_index=contact_boundary,callback=opening_gate,abort_on_failure=True)])
            if opening_gate is not None else {})
        if opening_guard is not None:opening_guard()
        self.piper_runtime().playback(approach,'approach_contact',**opening_controls,phases=[
            dict(stage='pregrasp',waypoint_index=0),
            dict(stage='contact_planned',waypoint_index=contact_boundary)])
        self.released_departure_target=None
        self.released_departure_cycle=None
        self.planner.release_departure_obstacle=None
        target=choice['target'];target_index=target['index']
        initial=self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy().copy()
        arm_before_close=dict(measured_joints_rad=self.q().copy(),
            position_target_rad=self.robot.data.joint_pos_target[0,self.arm_ids].cpu().numpy().copy(),
            velocity_target_rad_s=self.robot.data.joint_vel_target[0,self.arm_ids].cpu().numpy().copy())
        force_history,control=self.close_on_target(target_index)
        closed_target=self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy().copy()
        finger_q=self.robot.data.joint_pos[0,self.hand_ids].cpu().numpy()
        pads=physical_pad_centers(self.robot)
        net_aperture=float(np.linalg.norm(pads[0]-pads[1])-.0075)
        contact_report=opposing_contact_report(force_history,pads)
        bilateral=bilateral_target_contact_report(force_history)
        policy=getattr(self.args,'contact_policy','opposed-normal')
        # Match suction SurfaceGripper closed-state: bilateral pad contact, then adsorb.
        selected_report=dict(passed=bilateral['passed'],contact_policy=policy,
            source='bilateral selected-parcel contact gates an ideal physical fixed joint',
            bilateral_contact=bilateral,encoder_obstruction=control.get('accepted'),
            opposing_contact_diagnostic=contact_report)
        write_json(self.cycle_dir/'closure.json',dict(finger_q=finger_q,
            arm_before_close=arm_before_close,
            measured_arm_joints_rad_after_close=self.q().copy(),
            initial_target_position_world_m=initial,closed_target_position_world_m=closed_target,
            target_displacement_during_close_m=float(np.linalg.norm(closed_target-initial)),
            target_motion_used_for_closure_control=False,
            closure_control=dict(accepted=control['accepted'],reason=control['reason'],elapsed_s=control['elapsed_s']),
            target_only_force_history_w=force_history,bilateral_contact=bilateral,
            opposing_contact=contact_report,preload_contact=selected_report,contact_policy=policy,
            net_forces_w=self.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy(),
            grip_state='bilateral_contact' if bilateral['passed'] else 'not_engaged',
            stable_grip_confirmed=False,
            actual_net_aperture_m=net_aperture,physical_pad_centers_world_m=pads))
        if not bilateral['passed']:
            reason=(control['reason'] if not control.get('accepted') else
                'No bilateral contact with the selected parcel')
            raise PhysicalGraspFailure(reason,local_probe_retry=True)
        if net_aperture>self.args.max_grasp_width:
            raise PhysicalGraspFailure(f'Actual closed aperture {net_aperture:.4f} m exceeds requested width')
        # Same order as suction: adsorb after contact, then settle without
        # grinding the fingers into the locked parcel.
        self.held_arm_reference_q=self.q().copy();self.held_arm_drift_trace=[]
        self.begin_payload_adsorb(target_index,bilateral_contact=bilateral)
        # Piper joint-model SurfaceGripper settle: one step once closed/adsorbed.
        settle_forces=[];settle_steps=1
        for _ in range(settle_steps):
            self.update_hand_force_limit()
            self.step(1)
            self.check_held_arm_drift(self.held_arm_reference_q,'post_adsorb_settle')
            settle_forces.append(np.asarray([self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                0,0,target_index].cpu().numpy().copy() for side in ('left','right')]))
        pads=physical_pad_centers(self.robot)
        relative_after_latch=self.physical_carried_relative()
        latch_displacement=float(np.linalg.norm(
            relative_after_latch[:3,3]-self.held_relative_reference[:3,3]))
        latch_rotation=float(Rotation.from_matrix(
            relative_after_latch[:3,:3].T@self.held_relative_reference[:3,:3]).magnitude())
        settle_bilateral=bilateral_target_contact_report(np.asarray(settle_forces[-5:]))
        settle_report=opposing_contact_report(np.asarray(settle_forces[-5:]),pads)
        # Like a closed SurfaceGripper, success is the bilateral contact at closure.
        # The ideal latch transfers load through PhysX; pad forces are diagnostic,
        # not a claim of friction-only grasp stability.
        transport_ready=self.held_grip_transport_ready(bilateral)
        write_json(self.cycle_dir/'held_grip_settle.json',dict(
            settle_steps=settle_steps,control_period_s=.01,hand_force_n=self.hand_force_n,
            motor_target_rad=getattr(self,'adsorbed_aperture_rad',None),
            controller_override='position',payload_adsorbed=True,
            adsorb_mode='physx_fixed_joint',pose_writes=False,ideal_latch=True,
            initial_latch_displacement_m=latch_displacement,initial_latch_rotation_rad=latch_rotation,
            closure_bilateral_contact=bilateral,
            post_adsorb_bilateral_contact_diagnostic=settle_bilateral,
            opposing_contact=settle_report,
            transport_ready=transport_ready,target_only_force_history_w=settle_forces,
            maximum_held_arm_drift_rad=max(row['max_drift_rad'] for row in self.held_arm_drift_trace),
            scope='Jaw adsorb settle mirrors surface_gripper_attach_settle; aperture position-held'))
        if not transport_ready['passed']:
            self.end_payload_adsorb()
            self.end_held_grip()
            self.attached=None;self.held_relative_reference=None
            raise PhysicalGraspFailure(
                f"Held grip not transport-ready ({transport_ready['reason']})",
                local_probe_retry=True)
        if latch_displacement>.035 or latch_rotation>.35:
            raise PhysicalGraspFailure('Physical latch changed the measured grasp pose',extraction_failed=True)
        contact_report=settle_report
        grasped=self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy().copy()
        with np.load(Path(choice['perception_predictions']).parent/'observed_instances.npz',allow_pickle=False) as observation:
            from .grasp_scene_candidates import observed_pixel_selection
            points=observation['points_robot_m'][observed_pixel_selection(observation,choice.get('target_mask_indices'))]
            self.observed_held_geometry=observed_payload_geometry(points,
                pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,self.q())))
            from .grasp_capture_visibility import observed_pickup_bounds
            from .scene2_conveyor import SCENE2_SLOPE_ANGLE_RAD
            frame=self.frame()
            all_observed=observation['points_robot_m'][observed_pixel_selection(
                observation,np.arange(len(observation['masks'])))]
            all_world=all_observed@frame[:3,:3].T+frame[:3,3]
            self.observed_pickup_view_bounds=observed_pickup_bounds(all_world,
                self.scene['rgbd_camera'].data.pos_w[0].cpu().numpy(),
                SCENE2_BELT_TOP_Z_M,SCENE2_SLOPE_ANGLE_RAD)
        # Closing can move the parcel. Native boxes and their exact source
        # bindings must advance together before attaching the measured load.
        self.sync_world()
        if not self.planner.attach_object(PIPER_ARM_JOINT_NAMES,self.q(),target['name']):
            self.end_payload_adsorb()
            self.end_held_grip()
            self.attached=None;self.held_relative_reference=None
            raise RuntimeError('Could not build carried-object collision geometry')
        if asynchronous_source:
            from .grasp_loaded_hint import reuse_loaded_hint,retain_pending_loaded_hint
            retain_pending_loaded_hint(self,target)
            reused=reuse_loaded_hint(self,target)
        else:reused = self.reuse_preflight_loaded_transfer(choice)
        if reused is None:
            from .grasp_piper_planning import enabled
            if enabled(self) and getattr(self,'foreground_executor',None) is not None:
                from .grasp_foreground import plan_actual_loaded
                continuous,lift_boundary=plan_actual_loaded(self,target,choice.get('planned_lift_rise_m'),choice=choice)
            else:
                lift_plan=self.plan_loaded_transfer(target,rise_m=choice.get('planned_lift_rise_m'),lift_choice=choice)
                if not lift_plan.success:
                    raise PhysicalGraspFailure(f'Actual closed-grip lift has no checked path: {lift_plan.status}',
                        extraction_failed=True)
                paired_transport=lift_plan.prepared_loaded_route['transport']
                continuous,lift_boundary=join_checked_paths(lift_plan,paired_transport)
        else:
            continuous,lift_boundary=reused
        self.set_next_release_context(continuous)
        self.prefetch_transport_ready_frame()
        # Lift and belt transfer are one checked curve and one time law. The
        # lift boundary is an event, not a stop/replan/restart of the arm.
        physical_lift={}
        def confirm_lift():
            lifted=self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy().copy()
            rise=float(lifted[2]-initial[2])
            physical_lift.update(rise_m=rise,initial_world_m=initial,
                grasped_world_m=grasped,lifted_world_m=lifted,
                physx_attachment_constraint_used=bool(self.payload_adsorbed),
                kinematic_payload_adsorbed=False,
                adsorb_mode='physx_fixed_joint',friction_grasp_certified=False,
                stable_grip_confirmed=bool(rise>=.10 and self.payload_adsorbed))
            write_json(self.cycle_dir/'physical_lift.json',physical_lift)
            if rise<.10:
                raise PhysicalGraspFailure(f'Physical grip failed: parcel rose only {rise:.4f} m',
                    extraction_failed=True)
            return True
        released={}
        def release_at_endpoint():
            released.update(self.release_event(target,float(physical_lift['rise_m'])))
            return bool(released['success'])
        if getattr(self.args,'grip_motion_policy','rigid-relative')=='encoder-lift':
            self.execute_seated_transfer(continuous,lift_boundary,target,confirm_lift,release_at_endpoint)
            return released
        self.piper_runtime().playback(continuous,'lift_transport_continuous',
            phases=[dict(stage='lift_planned',waypoint_index=0),
                    dict(stage='predrop',waypoint_index=lift_boundary)],
            events=[dict(name='physical_lift_confirmed',waypoint_index=lift_boundary,
                         callback=confirm_lift,abort_on_failure=True),
                    dict(name='release_at_target',waypoint_index=len(continuous.positions)-1,
                         callback=release_at_endpoint,abort_on_failure=True)])
        return released

    def release_event(self,target,rise):
        """Open at the checked endpoint; wait for jaw clearance, not a timer."""
        target_index=target['index']
        self.maybe_start_next_planning()
        runtime=self.piper_runtime()
        # Open while still adsorbed so fingers retract from a locked parcel
        # (suction: vacuum holds until cup clears). Freeing first makes parcels fly.
        self.held_grip_active=False
        self.robot._grasp_motor_mode_override='position'
        self.robot.set_joint_position_target(torch.zeros((1,1)),joint_ids=self.drive_ids)
        started=time.perf_counter();trace=[];clear=False;freed_on_stall=None
        closed_angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
        opened=closed_angle;progress_tick=0;stall_ticks=max(1,round(RELEASE_OPENING_STALL_S/self.args.physics_dt))
        for tick in range(max(1,round(.8/self.args.physics_dt))):
            runtime._step()
            if tick%max(1,round(.01/self.args.physics_dt)):
                continue
            angle=float(self.robot.data.joint_pos[0,self.drive_ids[0]])
            forces=np.asarray([self.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                0,0,target_index].cpu().numpy() for side in ('left','right')])
            trace.append(dict(time_s=(tick+1)*self.args.physics_dt,angle_rad=angle,forces_w=forces,
                payload_adsorbed=bool(self.payload_adsorbed)))
            if not np.isfinite(forces).all() or not np.isfinite(angle):
                raise PhysicalGraspFailure('Nonfinite release observation')
            load=float(np.max(np.linalg.norm(forces,axis=-1)));unloaded=load<.5
            # Like vacuum-off, release once the pads have backed off the parcel;
            # the open command keeps running during the next motion.
            if unloaded and (abs(angle)<.005 or closed_angle-angle>=RELEASE_PAD_BACKOFF_RAD):
                clear=True
                break
            if angle<opened-.002:
                opened=angle;progress_tick=tick
            # The jaws cannot open: a pad or knuckle rests wedged on the pose-locked
            # parcel. Drop the lock so the opening can push it.
            if (self.payload_adsorbed and tick-progress_tick>=stall_ticks and
                    load<=RELEASE_STALL_FREE_MAX_PAD_LOAD_N):
                runtime.releasing=True
                self.end_payload_adsorb()
                freed_on_stall=dict(time_s=(tick+1)*self.args.physics_dt,angle_rad=angle)
                progress_tick=tick
        # Vacuum-off analogue: drop adsorb only after fingers have cleared.
        runtime.releasing=True
        self.end_payload_adsorb()
        self.end_held_grip()
        write_json(self.cycle_dir/'release_event.json',dict(cleared=clear,trace=trace,
            wall_s=time.perf_counter()-started,fixed_dwell_s=0.,
            condition='open_while_adsorbed_then_release',
            adsorb_ended_after_clearance=freed_on_stall is None,adsorb_freed_on_opening_stall=freed_on_stall))
        runtime.releasing=False
        if not clear:
            raise PhysicalGraspFailure('Opening did not clear the selected parcel')
        runtime.pending_release_motion=dict(wall=time.perf_counter(),frame=runtime.frame_count,
            cycle_dir=self.cycle_dir)
        return self.finish_release(target,rise)


    def finish_release(self,target,rise):
        target_index=target['index']
        self.attached=None;self.held_relative_reference=None
        self.planner.detach_object()
        self.released_departure_target=target['name']
        self.released_departure_cycle=getattr(self,'active_cycle',0)+1
        self.planner.release_departure_obstacle=target['name']
        refiner=getattr(self,'pad_refiner',None)
        if refiner is not None:refiner.clear()
        actual=self.parcels.data.object_link_pos_w[0,target_index].cpu().numpy().copy()
        success=bool(actual[0]>.05 and abs(actual[1])<.36 and actual[2]>.18)
        if success:
            self.finished.add(target_index)
            self.conveyor.queue(target_index,self.cycle_dir,len(self.finished)-1)
        return dict(success=success,status='released_on_conveyor' if success else 'release_failed',
            target=target['name'],rise_m=rise,release_position_world_m=actual.tolist())

    def set_next_release_context(self,transport):
        joints=np.asarray(transport.positions[-1],dtype=float).copy()
        _,_,local=self.carried_pose()
        tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,joints))
        self.next_release_context=dict(joints=joints,object_pose=tool@local)

    def close(self):
        for hint in getattr(self,'loaded_hint_requests',[]):hint.mark_consumed()
        if self.compliant_contact_audit is not None:
            write_json(self.out/'compliant_contact_audit.json',self.compliant_contact_audit)
        for pending in getattr(self,'lookahead_requests',[]):
            cancel=pending.get('planning_cancel')
            if cancel is not None:cancel.set()
        if getattr(self,'active_foreground_cancel',None) is not None:self.active_foreground_cancel.set()
        if getattr(self,'foreground_executor',None) is not None:self.foreground_executor.shutdown(wait=True)
        if getattr(self,'planning_executor',None) is not None:
            self.planning_executor.shutdown(wait=True)
            future=self.planning_resources_future
            if future.done() and future.exception() is None:
                future.result().dynamics.close()
        if getattr(self,'loaded_hint_executor',None) is not None:
            self.loaded_hint_executor.shutdown(wait=True)
            future=self.loaded_hint_resources_future
            if future.done() and future.exception() is None:
                future.result().dynamics.close()
        self.executor.shutdown(wait=True)
        if self.worker is not None:self.worker.close()
        self.dynamics.close()
