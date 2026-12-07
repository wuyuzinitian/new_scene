"""GraspGen/parallel-jaw boundaries around the actual Piper selection policy."""
from contextlib import contextmanager
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cached_property
from inspect import signature
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .candidate_reachability import admitted_candidate_ids
from .grasp_candidate_budget import (RAW_CANDIDATE_LIMIT, CPU_CHECK_WORKERS,
    highest_package_top_indices, parallel_candidate_checks,raw_top_candidate_indices)
from .curobo_planner import PlannedTrajectory
from .geometry import (pose_matrix,invert_transform,matrix_to_quat_wxyz,
    quat_wxyz_to_matrix,scene2_transport_rule_preflight,filter_suction_candidates)
from .grasp_asset import GRASPGEN_DEPTH_M,PAD_LINKS,DRIVE_JOINT,URDF,link_poses
from .contact_escape import obstacle_sphere_penetrations
from .grasp_candidates import observed_sweep_support,observed_pad_contact,same_failed_contact
from .grasp_departure import unloaded_curve_clear
from .grasp_piper_planning import LoadedToolAdapter,split_preparation,store_preflight
from .grasp_progress import report_progress
from .grasp_release import (release_centers_world,release_center_is_safe,
    release_joint_margin,release_option_rank)
from .grasp_runtime_io import write_json
from .grasp_runtime_signals import raise_pending_interrupt
from .piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_JOINT_SPEED_LIMITS_RAD_S
from .piper_selection_runtime import (PiperSelectionRuntime,SOURCE_METHOD_SHA256,TOOL_BOUNDARY_REWRITES,
    LIFT_HEIGHT_M,SOURCE_ARGUMENT_DEFAULTS)
from .piper_selection_runtime import SCENE2_PREGRASP_OFFSET_M
from .piper_selection_runtime import piper_short_lift_displacement_candidates
from .piper_selection_runtime import measured_piper_lift_handoff
from .piper_analytic_ik import inverse_suction_batch
from .execution_failures import FailedExtractionRegistry
from .scene2_conveyor import SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M

SOURCE_CONTACT_BLACKLIST_RADIUS_M=signature(filter_suction_candidates).parameters['blacklist_radius_m'].default
JAW_FAILURE_ORIENTATION_RAD=np.deg2rad(15.)

def predicted_grip_gates_enabled(runner):
    args=getattr(runner,'args',None)
    return bool(getattr(args,'strict_predicted_grip_preflight',False) or
        getattr(args,'piper_precommit_delivery',False))

def source_contact_blacklisted(pose,failed_poses):
    """Source30mm contact radius, but only equivalent parallel-jaw grasps."""
    if not failed_poses:return False
    contact=np.asarray(pose).copy()
    contact[:3,3]+=GRASPGEN_DEPTH_M*contact[:3,2]
    for old in failed_poses:
        previous=np.asarray(old).copy()
        previous[:3,3]+=GRASPGEN_DEPTH_M*previous[:3,2]
        if same_failed_contact(contact,previous,translation_m=SOURCE_CONTACT_BLACKLIST_RADIUS_M,
                angular_rad=JAW_FAILURE_ORIENTATION_RAD):return True
    return False


@dataclass
class LearnedCandidate:
    source_index:int
    score:float
    pose:np.ndarray
    target_name:str
    observed_target:dict
    support:dict
    geometry:dict
    pregrasp_offset_m:float=SCENE2_PREGRASP_OFFSET_M
    mask_indices:tuple=()
    insertion_backoff_m:float=0.
    learned_pose:np.ndarray=None
    insertion_backoff_reason:str=None
    fixture_backoff:tuple=None

    @property
    def selection_score(self):return self.score
    @property
    def normal(self):return -self.pose[:3,2]
    @property
    def normal_quality(self):return None
    @property
    def contact_m(self):return self.pose[:3,3]+GRASPGEN_DEPTH_M*self.pose[:3,2]
    @property
    def tcp_contact_m(self):return self.pose[:3,3]
    @property
    def pregrasp_m(self):return self.pose[:3,3]-self.pregrasp_offset_m*self.pose[:3,2]
    @cached_property
    def orientations_wxyz(self):return [matrix_to_quat_wxyz(self.pose[:3,:3])]


_OPEN_PAD_POINTS_TOOL=None


def open_pad_points_tool():
    """Samples of both open-hand pad collision boxes in the GraspGen tool frame."""
    global _OPEN_PAD_POINTS_TOOL
    if _OPEN_PAD_POINTS_TOOL is None:
        import xml.etree.ElementTree as ET
        root=ET.parse(URDF).getroot();links=link_poses(root,{DRIVE_JOINT:0.})
        base=invert_transform(links['graspgen_base']);samples=[]
        grid=np.stack(np.meshgrid(*[np.linspace(-1.,1.,5)]*3,indexing='ij'),-1).reshape(-1,3)
        for name in PAD_LINKS:
            collision=root.find(f'link[@name="{name}"]/collision')
            size=np.fromstring(collision.find('geometry/box').get('size'),sep=' ')
            origin=collision.find('origin');local=np.eye(4)
            if origin is not None:
                local[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy') or '0 0 0',sep=' ')).as_matrix()
                local[:3,3]=np.fromstring(origin.get('xyz') or '0 0 0',sep=' ')
            pad=base@links[name]@local
            samples.append((grid*size/2)@pad[:3,:3].T+pad[:3,3])
        _OPEN_PAD_POINTS_TOOL=np.vstack(samples)
    return _OPEN_PAD_POINTS_TOOL


def _box_signed_distance(points,box):
    local=(points-np.asarray(box['center'],dtype=float))@quat_wxyz_to_matrix(box['quaternion_wxyz'])
    excess=np.abs(local)-np.asarray(box['dimensions'],dtype=float)/2
    return np.linalg.norm(np.maximum(excess,0.),axis=1)+np.minimum(excess.max(axis=1),0.)


def backoff_pad_contact(task,local):
    """Observed pad contact at a shallower seat.

    Envelope support alone admits seats where no visible surface lies at pad
    depth; those then close blind at the full-aperture assumption.
    """
    return observed_pad_contact(local,task.jaw_angles,task.jaw_gaps,task.pad_z_centers,
        task.pad_half_extents,task.args.max_grasp_width)


def shallowest_seat_ids(candidates,admitted):
    """Admitted ids at the smallest insertion backoff of the package.

    The selection loop executes the first admitted candidate in model-score
    order; the 'learned' ranking it reports puts the least backoff first.
    """
    seats={candidate.source_index:float(candidate.insertion_backoff_m)
        for candidate in candidates if candidate.source_index in admitted}
    if not seats:return set(admitted)
    shallowest=min(seats.values())
    return {index for index,back in seats.items() if back<=shallowest+1e-9}


def static_support_backoff(task,pose,points,static_boxes,*,backoffs_m=(.01,.02,.03,.04,.05),
                           clearance_m=.005,maximum_backoff_m=None):
    """Shallower seat for a learned grasp whose open pads already sit inside a fixture.

    Only fires when the unchanged pose penetrates a static box (slope, stop,
    belt...). Orientation is unchanged; the contact retreats along the
    approach axis until the pads clear every fixture and still straddle
    observed target points.
    """
    pads=open_pad_points_tool()
    def clearance(candidate):
        world=pads@candidate[:3,:3].T+candidate[:3,3]
        distances={box['name']:float(_box_signed_distance(world,box).min()) for box in static_boxes}
        name=min(distances,key=distances.get)
        return distances[name],name
    initial,fixture=clearance(pose)
    report=dict(initial_clearance_m=initial,closest_fixture=fixture)
    if initial>=0.:return None,report
    for back in backoffs_m:
        if maximum_backoff_m is not None and back>=maximum_backoff_m:break
        shifted=pose.copy();shifted[:3,3]-=back*pose[:3,2]
        gap,_=clearance(shifted)
        if gap<clearance_m:continue
        local=(points-shifted[:3,3])@shifted[:3,:3]
        support=observed_sweep_support(local,task.jaw_gaps,task.pad_z_centers,task.pad_half_extents)
        if not support['supported']:continue
        contact=backoff_pad_contact(task,local)
        if contact is None:continue
        support=dict(support,pad_contact=contact,initial_blocking_box=fixture)
        report.update(insertion_backoff_m=float(back),backed_clearance_m=gap)
        return (float(back),shifted,support),report
    report.update(reason='no_fixture_clear_supported_backoff')
    return None,report


def jaw_approach_clearance(task):
    mode=getattr(getattr(task,'args',None),'jaw_pregrasp_mode','source')
    if mode=='source':return SCENE2_PREGRASP_OFFSET_M
    if mode!='finger-envelope':raise ValueError('Unknown jaw approach-clearance mode')
    centers=np.asarray(task.pad_z_centers,dtype=float)
    half=np.asarray(task.pad_half_extents,dtype=float)
    if (centers.ndim!=1 or not len(centers) or half.shape!=(3,) or
            not np.isfinite(centers).all() or not np.isfinite(half).all() or np.min(half)<=0.):
        raise ValueError('Measured URDF finger sweep dimensions required')
    clearance=max(SCENE2_PREGRASP_OFFSET_M,
        float(centers.max()+half[2]-GRASPGEN_DEPTH_M+SCENE2_PREGRASP_OFFSET_M))
    # Round outward on the source Cartesian contact-check5mm resolution.
    if getattr(getattr(task,'args',None),'grasp_candidate_policy','highest-top50')=='historical-full':
        return clearance
    return float(np.ceil(clearance/.005)*.005)


def jaw_lift_displacement_candidates(normal,minimum_vertical_m=.12,**kwargs):
    """Apply the configured jaw lift to source directions before path checking."""
    if not np.isfinite(minimum_vertical_m) or minimum_vertical_m<=0.:
        raise ValueError('Jaw lift must have a finite positive vertical clearance')
    result=[]
    for mode,source in piper_short_lift_displacement_candidates(normal,**kwargs):
        delta=np.asarray(source,dtype=float).copy()
        if delta[2]<=0. or not np.isfinite(delta).all():
            raise ValueError('Source extraction must have a finite upward displacement')
        if delta[2]<minimum_vertical_m:
            delta*=minimum_vertical_m/delta[2]
        result.append((mode,delta))
    return result


def reachable_jaw_lift_ids(candidates,reference,drop_position,solver=None,minimum_vertical_m=.12):
    """Reject impossible tool endpoints, not authorize a path or change model scores."""
    positions=[];quaternions=[];spans=[]
    for candidate in candidates:
        start=len(positions)
        displacements=jaw_lift_displacement_candidates(candidate.normal,minimum_vertical_m,
            transport_direction=np.asarray(drop_position)-candidate.tcp_contact_m)
        for _,delta in displacements:
            positions.append(candidate.tcp_contact_m+delta)
            quaternions.append(candidate.orientations_wxyz[0])
        spans.append((candidate.source_index,start,len(positions)))
    if not positions:return set()
    query=inverse_suction_batch if solver is None else solver
    reachable=np.asarray(query(np.asarray(positions),np.asarray(quaternions),reference,
        return_reachability=True),dtype=bool)
    if reachable.shape!=(len(positions),):raise ValueError('Incomplete jaw lift endpoint batch')
    return {index for index,start,end in spans if reachable[start:end].any()}


class JawCollisionAdapter(LoadedToolAdapter):
    """A vacuum contact exclusion cannot remove a whole box for open fingers."""
    def __init__(self,task,target):
        super().__init__(task.planner,task.contact_links,getattr(task,'planning_cancel',None))
        object.__setattr__(self,'target',target)
        object.__setattr__(self,'departure_reference',task.q() if callable(getattr(task,'q',None)) else None)
        object.__setattr__(self,'departure_contacts',{})
        object.__setattr__(self,'release_egress_obstacle',None)
        object.__setattr__(self,'release_egress_cache',{})
        object.__setattr__(self,'gravity_parameters',None)
        object.__setattr__(self,'gravity_client',getattr(task,'dynamics',None))
        object.__setattr__(self,'proposal_reports',[])
        object.__setattr__(self,'proposal_paths',[])
        object.__setattr__(self,'prefer_direct_grasp_branches',False)
        object.__setattr__(self,'batch_joint_plans',{})
        object.__setattr__(self,'batch_contact_plans',{})
        object.__setattr__(self,'batch_context',None)
        object.__setattr__(self,'batch_approach_frontier',None)
        object.__setattr__(self,'physical_targets',{box['name']:box for box in task.boxes()} if
            callable(getattr(task,'boxes',None)) else {})
        object.__setattr__(self,'unreleased_targets',{name for name,box in self.physical_targets.items()
            if box.get('index') not in getattr(task,'finished',set())})

    def _exact_clear_proxy_obstacles(self,names,positions):
        raw=self.planner;refiner=getattr(raw,'grasp_pad_refiner',None)
        if refiner is None:return []
        allowed={row['name'] for row in (refiner.scene_targets if
            getattr(refiner,'refine_neighbors',False) else [refiner.target]) if row is not None}
        valid=np.asarray(raw.check_states(names,positions),dtype=bool)
        if not valid.any():return []
        order=[names.index(name) for name in raw.joint_names]
        state=raw.tensor_args.to_device(np.ascontiguousarray(np.asarray(positions)[valid][:,order]))
        model=raw.motion_gen.kinematics;config=model.kinematics_config
        spheres=model.get_state(state).get_link_spheres().detach().cpu().numpy()
        links=config.link_sphere_idx_map.detach().cpu().numpy()
        pads=np.isin(links,[int(config.link_name_to_idx_map[name]) for name in PAD_LINKS])
        checker=raw.motion_gen.world_collision
        sizes,poses,flags=[value[0].detach().cpu().numpy().copy() for value in checker._cube_tensor_list]
        result=[]
        for index,name in enumerate(checker._env_obbs_names[0]):
            if name not in allowed or not flags[index]:continue
            depths=obstacle_sphere_penetrations(spheres,poses[index],sizes[index])
            pad_only=np.any(depths[:,pads]>0.,axis=1)&~np.any(depths[:,~pads]>0.,axis=1)
            if pad_only.any():result.append((name,bool(flags[index])))
        return result

    def plan_joint_goal_candidates_interpolated(self,names,start,goals,**kwargs):
        from .grasp_batch_approach import joint_key
        cached=[self.batch_joint_plans.get(joint_key(start,goal)) for goal in goals]
        for index,plan in enumerate(cached):
            if plan is not None:
                result=copy.deepcopy(plan)
                result.ik_candidates=[{'selected_candidate_index':index}]
                return result
        if not self.prefer_direct_grasp_branches or len(goals)<2:
            return self.planner.plan_joint_goal_candidates_interpolated(names,start,goals,**kwargs)
        from .grasp_branch_ranking import rank_direct_branches,remap_branch_diagnostics
        order,report=rank_direct_branches(self.planner,list(names),start,goals)
        plan=self.planner.plan_joint_goal_candidates_interpolated(names,start,
            [goals[int(index)] for index in order],**kwargs)
        plan.ik_candidates=remap_branch_diagnostics(plan.ik_candidates,order)
        report.update(status=plan.status)
        self.proposal_reports.append(report)
        return plan

    def analytic_batch_continuous_goal_pairs(self,names,start,positions,quaternions,
                                            contacts,contact_quaternions,**kwargs):
        import os
        raw=self.planner
        object.__setattr__(self,'batch_approach_frontier',None)
        if (self.batch_context is None or os.environ.get('GRASP_BATCH_APPROACH','1')=='0'
                or getattr(raw,'_attached_payload_box',None) is not None):
            return raw.analytic_batch_continuous_goal_pairs(names,start,positions,quaternions,
                contacts,contact_quaternions,**kwargs)
        import time
        with raw._motion_gen_lock:
            started=time.perf_counter()
            records=raw.analytic_batch_continuous_goal_pairs(names,start,positions,quaternions,
                contacts,contact_quaternions,**kwargs)
            endpoint_s=time.perf_counter()-started
            self.batch_joint_plans.clear()
            self.batch_contact_plans.clear()
            from .grasp_collision_cache import collision_cache_scope
            with collision_cache_scope(raw) as cache:
                result=self.prepare_batch_approaches(names,start,positions,quaternions,contacts,
                    records,endpoint_s=endpoint_s)
            return result

    def prepare_batch_approaches(self,names,start,positions,quaternions,contacts,records,**extra):
        """Prove complete approaches for endpoint records and cache their plans."""
        from .grasp_batch_approach import prepare_package,resume_package
        resume=extra.pop('resume',False)
        raw=self.planner;context=self.batch_context
        with raw._motion_gen_lock:
            obstacles=(self.target,*context.contact_approach_obstacle_names())
            checker=raw.motion_gen.world_collision
            flags=checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
            previous=[(name,bool(flags[i])) for i,name in enumerate(checker._env_obbs_names[0])
                if name in obstacles]
            # Endpoint screening enters with contact exclusions. Pregrasp
            # paths must instead use the full world, as in the source runtime.
            self.set_obstacle_states([(name,True) for name in obstacles])
            try:
                if resume:
                    records,report=resume_package(self)
                else:
                    records,report=prepare_package(self,names,start,positions,quaternions,
                        contacts,records,obstacles)
            finally:
                raw.set_obstacle_states(previous)
        report.update(extra)
        cache=getattr(raw,'_grasp_state_cache',None)
        if cache is not None:
            report['exact_state_cache']={name:cache[name] for name in ('queries','hits','misses')}
        if not resume:context.approach_batch_reports.append(report)
        suffix='_fixture_backoff' if extra.get('fixture_backoff') else ''
        write_json(context.task.cycle_dir/f'batch_approach_profile{suffix}.json',report)
        write_json(context.task.cycle_dir/f'batch_approach_profile_{self.target}{suffix}.json',report)
        return records

    def resume_batch_approaches(self,pairs):
        """Refresh only pending records belonging to this exact source batch."""
        state=self.batch_approach_frontier
        if state is None or state['next_index']>=len(state['eligible']):return False
        owners={id(row):key for key,row in pairs.items()}
        pending=state['eligible'][state['next_index']:]
        keys={index:owners.get(id(state['output'][index])) for index in pending}
        if any(key is None for key in keys.values()):return False
        before=state['report']['attempted_candidates']
        records=self.prepare_batch_approaches(state['names'],state['start'],
            state['pre_positions'],state['quaternions'],state['contacts'],state['records'],resume=True)
        for index,key in keys.items():pairs[key]=records[index]
        return state['report']['attempted_candidates']>before

    def plan_cartesian_line_interpolated(self,names,start,position,quaternion,**kwargs):
        from .grasp_batch_approach import pose_key
        plan=self.batch_contact_plans.get(pose_key(start,position,quaternion))
        if plan is not None:return copy.deepcopy(plan)
        return self.planner.plan_cartesian_line_interpolated(names,start,position,quaternion,**kwargs)

    def plan_pose_continuous(self,names,start,position,quaternion,
                             continuation_position=None,continuation_quaternion_wxyz=None,
                             max_attempts=5,timeout=10.):
        self.check_cancel();raw=self.planner
        if (not getattr(raw,'exact_jaw_native_proposals',False) or
                getattr(raw,'_attached_payload_box',None) is not None or getattr(raw,'grasp_pad_refiner',None) is None):
            return raw.plan_pose_continuous(names,start,position,quaternion,continuation_position,
                continuation_quaternion_wxyz,max_attempts,timeout)
        _,selected,records=raw.solve_continuous_goal(names,start,position,quaternion,
            continuation_position,continuation_quaternion_wxyz)
        if selected is None:return PlannedTrajectory(False,'IK_FAIL',tuple(names),ik_candidates=records)
        goal=selected[0].detach().cpu().numpy()
        proxies=self._exact_clear_proxy_obstacles(names,np.asarray([start,goal]))
        report=dict(endpoint_false_proxy_obstacles=[name for name,_ in proxies],
            proposal_disabled_pad_proxies=list(PAD_LINKS) if proxies else [],
            execution_exclusions=[],all_world_obstacles_kept=True,source_goal_unchanged=True,passed=False)
        # Native optimization cannot use the CPU source-hull pad refinement.
        # Mask only the thin pad proxies for PROPOSALS. Keep every obstacle
        # and the rest of the robot, then restore the pads and prove the
        # complete executed cubic with the unchanged exact contact checker.
        with raw._motion_gen_lock:
            config=raw.motion_gen.kinematics.kinematics_config
            saved={name:config.get_link_spheres(name).clone() for name in PAD_LINKS} if proxies else {}
            try:
                for name in saved:config.disable_link_spheres(name)
                plan=raw.plan_joint_positions(names,start,goal,max_attempts=max_attempts,
                    timeout=timeout,enable_graph=False)
            finally:
                for name,values in saved.items():config.update_link_spheres(name,values)
        plan.ik_candidates=records
        if plan.success:
            from .dynamics_client import source_cubic_collision_samples
            limits=raw.check_source_joint_limits(names,plan.positions,'natural')
            samples=source_cubic_collision_samples(plan.positions,interpolation='natural')
            proof=raw.check_execution_curve(names,samples)
            clear=bool(limits['passed'] and proof['passed'])
            report.update(passed=clear,source_joint_limits=limits,full_world_curve_samples=len(samples),
                pads_restored_before_check=True,full_world_curve_proof=proof)
            query=getattr(raw.grasp_pad_refiner,'last_refinement',{})
            report['exact_pad_rejections']=copy.deepcopy(query.get('rejections',[]))
            if not clear and query:
                bad=query['positions'][~query['clear']][:3]
                report['first_bad_source_curve_indices']=[int(np.argmin(np.max(abs(samples-row),axis=1)))
                    for row in bad]
                report['native_waypoints_exact_clear']=bool(all(raw.check_states(names,plan.positions)))
            self.proposal_paths.append(dict(knots=np.asarray(plan.positions).copy(),curve=samples.copy()))
            if not clear:plan=PlannedTrajectory(False,'EXACT_JAW_WORLD_REJECTED_NATIVE_PROPOSAL',
                tuple(names),selected_goal=goal,ik_candidates=records)
        report['native_status']=str(plan.status)
        self.proposal_reports.append(report)
        return plan

    def __setattr__(self,name,value):
        if name in ('planner','contact_links','cancel','release_ik_cache','release_ik_stats','target',
                    'departure_reference','departure_contacts','prefer_direct_grasp_branches'):
            object.__setattr__(self,name,value)
        else:
            if name=='release_departure_obstacle':object.__setattr__(self,'release_egress_obstacle',value)
            if name=='release_departure_obstacle' and value is not None and self.departure_reference is not None:
                if value not in self.departure_contacts:
                    clear,_=self.planner.check_state(PIPER_ARM_JOINT_NAMES,self.departure_reference)
                    self.departure_contacts[value]=None if clear else value
                value=self.departure_contacts[value]
            setattr(self.planner,name,value)

    def check_attached_transfer(self,names,positions,target,*args,**kwargs):
        proof=super().check_attached_transfer(names,positions,target,*args,**kwargs)
        return self._static_curve_proof(names,positions,proof)

    def _static_curve_proof(self,names,positions,proof):
        if not proof['passed'] or self.gravity_parameters is None:return proof
        reports=self.gravity_client.static_reports(positions,names,self.gravity_parameters)
        if all(row['passed'] for row in reports):return proof
        worst=max(reports,key=lambda row:row['maximum_torque_utilization'])
        return {**proof,'passed':False,'reason':'jaw_payload_static_torque_infeasible',
            'static_torque':worst,'effort_limits_nm':self.gravity_parameters['effort_limits_nm']}

    def check_attached_transfer_batch(self,names,paths,target,first_valid_only=False):
        self.check_cancel()
        if self.gravity_parameters is None:
            return self.planner.check_attached_transfer_batch(names,paths,target,
                first_valid_only=first_valid_only)
        # A geometrically valid first path can still be physically overloaded.
        # Keep ordered batch results until a complete tool proof succeeds.
        checked=self.planner.check_attached_transfer_batch(names,paths,target,first_valid_only=False)
        if len(checked)!=len(paths):raise RuntimeError('Incomplete jaw loaded batch proof')
        result=[]
        for path,proof in zip(paths,checked):
            result.append(self._static_curve_proof(names,path,proof))
            if first_valid_only and result[-1]['passed']:break
        return result

    def set_obstacle_states(self,updates):
        target_to_bind=None
        if getattr(self.planner,'_attached_payload_box',None) is None:
            protected=self.unreleased_targets|{self.target}
            refiner=getattr(self.planner,'grasp_pad_refiner',None)
            for name,flag in updates:
                if not flag and name in protected and name in self.physical_targets and refiner is not None:
                    target_to_bind=self.physical_targets[name]
            updates=[(name,True if name in protected else flag) for name,flag in updates]
        changed=self.planner.set_obstacle_states(updates)
        if target_to_bind is not None:refiner.set_target(target_to_bind)
        return changed

    def enable_obstacle(self,name,flag):return self.set_obstacle_states([(name,flag)])

    def checked_complete_approach(self,approach,contact,released_name,contact_obstacles,*args,**kwargs):
        return self.planner.checked_complete_approach(approach,contact,released_name,
            tuple(name for name in contact_obstacles if name!=self.target),*args,**kwargs)


class JawPiperSelection(PiperSelectionRuntime):
    """Piper selection with articulated-tool geometry and one complete approach."""
    def __init__(self,task,candidates,target,points,visible,contexts=None):
        self.task=task;self.candidates=candidates;self.target=target;self.points=points
        self.visible=visible;self.current_candidate=None;self.prepared=None;self.tool_records=[]
        self.target_contexts=contexts or {target['name']:dict(target=target,points=points,visible=visible)}
        self.release_check_counts=dict(queries=0,region_rejected=0,opening_rejected=0,accepted=0)
        self.release_goal_cache={}
        self.closed_payload_checks={}
        self.approach_batch_reports=[]
        self.planner=JawCollisionAdapter(task,target['name'])
        object.__setattr__(self.planner,'batch_context',self)
        self.args=SimpleNamespace(**vars(task.args))
        defaults={**SOURCE_ARGUMENT_DEFAULTS,'suction_ik_solver':'analytic',
            'interpolated_joint_speed':max(PIPER_JOINT_SPEED_LIMITS_RAD_S),'dynamics_timing':True}
        for name,value in defaults.items():
            if not hasattr(self.args,name):setattr(self.args,name,value)
        self.robot_released_parcels={box['name'] for box in task.boxes() if box['index'] in task.finished}
        self.planner_world_collision_names={box['name']:box['name'] for box in task.boxes()}
        self.failed_extractions=getattr(task,'source_failed_extractions',FailedExtractionRegistry())
        self.lookahead_dynamics_client=getattr(task,'dynamics',None)
        self.transport_clearance_tcp_z=0.;self.drop_predrop_clearance=.07
        self.minimum_continuous_hold_tcp_z=SCENE2_BELT_TOP_Z_M+.08
        self.lookahead_planner=self.planner
        self.lookahead_full_selection=None;self.validate_full_transit_before_departure=True
        self.lookahead_search_superseded=self.superseded
        self.scene2_predrop_cache=()
        released=getattr(task.planner,'release_departure_obstacle',None)
        self.preflight_release_reference=(dict(obstacle=released,joint_names=tuple(PIPER_ARM_JOINT_NAMES),
            release_joints=task.q()) if released else None)

    def superseded(self):
        raise_pending_interrupt()
        cancel=getattr(self.task,'planning_cancel',None)
        return cancel is not None and cancel.is_set()

    def tool_batch_approach_ready(self):
        return bool(self.planner.batch_joint_plans)

    def _candidate_transit(self,candidates,boxes,joint_names,joint_positions,
                           prepared_selected=None,require_complete=False):
        if prepared_selected is not None:
            return super()._candidate_transit(candidates,boxes,joint_names,joint_positions,
                prepared_selected,require_complete)
        # The observation is already complete here. A virtual trip to the
        # pregrasp followed by another full selection only repeats IK/path work.
        self.lookahead_full_selection=self.select_plan(candidates,boxes,joint_names,joint_positions)
        return (None,None,None,joint_positions,dict(enabled=False,
            mode='single_complete_piper_approach',virtual_pregrasp_reselection=False))

    def parcel_boxes(self):return self.task.boxes()
    def scene2_collision_name_map(self,boxes):return {box['name']:box['name'] for box in boxes}
    def tool_candidate_quality(self,candidate):
        if candidate.support.get('supported') is None:
            points=self.target_contexts[candidate.target_name]['points']
            local=(points-candidate.pose[:3,3])@candidate.pose[:3,:3]
            candidate.support.update(observed_sweep_support(local,
                self.task.jaw_gaps,self.task.pad_z_centers,self.task.pad_half_extents))
            if not hasattr(self,'tool_quality_counts'):
                self.tool_quality_counts=dict(kind='observed_closing_envelope_support',queried=0,
                    unsupported_rejected=0,
                    scope='Finite finger envelope only; physical opening, collisions and grip still checked')
                self.tool_records.append(self.tool_quality_counts)
            self.tool_quality_counts['queried']+=1
            self.tool_quality_counts['unsupported_rejected']+=int(not candidate.support['supported'])
        return bool(candidate.support['supported'])
    def tool_contact_goal(self,candidate):return candidate.tcp_contact_m.copy()

    def tool_load_observation(self,response):
        metadata=response['metadata']
        if metadata.get('gt_used') is not False or metadata.get('original_predictions_preserved') is not True:
            raise ValueError('Source planning requires preserved learned predictions from observed RGB-D')
        self.planner.prefer_direct_grasp_branches=metadata.get('model','').lower().startswith('graspnet')
        self.perceived_boxes=[row['visible'] for row in self.target_contexts.values()]

    def tool_learned_candidates(self,response):return self.candidates
    def tool_unloaded_dynamics_parameters(self):return self.task.timing_parameters()

    def tool_delivery_roll(self,*args,**kwargs):
        return None,dict(selected=False,reason='Vacuum +X axial-roll optimization is not a jaw-tool pose')

    def planner_world(self):
        self.task.sync_world()
        self.planner_world_collision_boxes=copy.deepcopy(self.task.planner._collision_cuboids)
        return list(self.planner_world_collision_boxes.values())

    def tool_associate_candidate(self,candidate,boxes,max_surface_distance_m=.02):
        # Identity is tied to the observed SAM instance. Actual poses only
        # associate that instance with a collision body; never generate grasps.
        name=candidate.observed_target['name'] if any(
            box['name']==candidate.observed_target['name'] for box in boxes) else candidate.target_name
        return (name,0.) if any(box['name']==name for box in boxes) else (None,None)

    def tool_rank_candidates(self,candidates,boxes,execution_boxes=None,
                             package_fallback_limit=3,per_package_limit=5,retain_angled_fallback=False):
        by_name={box['name']:box for box in boxes};groups={name:[] for name in by_name}
        for candidate in candidates:
            if candidate.observed_target['name'] in groups:groups[candidate.observed_target['name']].append(candidate)
        order=sorted(by_name,key=lambda name:-float(by_name[name]['height_q95_m']))
        ordered=[];required={};plan_order=[]
        for name in order[:int(package_fallback_limit)]:
            pool=sorted(groups[name],key=lambda candidate:-candidate.score)
            for candidate in pool[:int(per_package_limit)]:
                ordered.append(candidate);required[candidate.source_index]=name
            plan_order.append(dict(target=name,eligible_candidate_count=len(pool)))
        return dict(ordered_candidates=ordered,required_target_by_candidate=required,
            target_plan_order=plan_order,visible_package_count=len(by_name),ignored_no_candidate_targets=[])

    def tool_admitted_candidate_ids(self,candidates,pairs):
        limit=5 if getattr(self.args,'grasp_candidate_policy','highest-top50')=='historical-full' else RAW_CANDIDATE_LIMIT
        drop=self.tool_fixed_drop_option(dict(release_position=[0.,0.,0.],predrop_position=[0.,0.,0.]))
        strict=predicted_grip_gates_enabled(self)
        checked={};lift_ids=set()
        while True:
            started=time.perf_counter()
            eligible=[candidate for candidate in candidates
                if (candidate.source_index,0) not in checked and
                pairs.get((candidate.source_index,0),{}).get('success')]
            lift_ids.update(reachable_jaw_lift_ids(eligible,self.task.q(),drop['release_position'],
                minimum_vertical_m=getattr(self.args,'lift_rise_m',.12)) if strict else
                {candidate.source_index for candidate in eligible})
            self.tool_records.append(dict(kind='jaw_lift_endpoint_screen',input_candidates=len(eligible),
                endpoint_reachable_candidates=sum(c.source_index in lift_ids for c in eligible),
                wall_s=time.perf_counter()-started,skipped=not strict,
                reason='Measured-grip loaded planning is authoritative' if not strict else None,
                continuous_path_collision_and_payload_proof_still_required=True))
            self._screen_closing_branches(eligible,pairs,lift_ids,checked,limit)
            if any(row['success'] for row in checked.values()) or self.superseded():break
            resume=getattr(self.planner,'resume_batch_approaches',None)
            if resume is None or not resume(pairs):break
        rejected=[candidate for candidate in candidates
            if (candidate.source_index,0) not in checked]
        if not any(row['success'] for row in checked.values()):
            # Shallower fixture seats only rescue a package with no learned-depth grasp.
            self.retry_fixture_backoff_pairs(rejected,pairs,None if strict else lift_ids)
            rescued=[candidate for candidate in rejected
                if pairs.get((candidate.source_index,0),{}).get('success')]
            self._screen_closing_branches(rescued,pairs,lift_ids,checked,limit)
        admitted=admitted_candidate_ids(candidates,checked,limit=limit)
        kept=shallowest_seat_ids(candidates,admitted)
        if kept!=admitted:
            self.tool_records.append(dict(kind='jaw_shallowest_seat_admission',
                admitted_candidate_ids=sorted(kept),deferred_deeper_backoff_ids=sorted(admitted-kept)))
        return kept

    def _screen_closing_branches(self,candidates,pairs,lift_ids,checked,limit):
        for candidate in candidates:
            if self.superseded():break
            key=(candidate.source_index,0);pair=pairs.get(key,{});branches=[];first_sweep=None
            for branch_index,branch in enumerate(pair.get('pair_candidates',[]) if pair.get('success') and candidate.source_index in lift_ids else ()):
                # The jaw stroke depends on the tool pose, not on the arm IK branch.
                if first_sweep is None:
                    first_sweep=self.task.closing_sweep_clear(branch['contact_joint_positions'],candidate.target_name)
                    reused=False
                else:reused=True
                safe,sweep=first_sweep
                record=dict(kind='jaw_closing_sweep_eligibility',
                    candidate=candidate.source_index,target=candidate.target_name,branch=branch_index,
                    passed=bool(safe),samples=sweep,reused_same_tool_pose_sweep=reused)
                self.tool_records.append(record)
                backed=False
                # One pose per candidate: only back off before any branch is
                # accepted at the learned depth, and keep only that branch.
                if not safe and not branches and candidate.insertion_backoff_m==0.:
                    backoff=self.tool_insertion_backoff(candidate,branch)
                    record['insertion_backoff']=backoff['attempts']
                    if backoff['branch'] is not None:
                        branch=backoff['branch'];safe=backed=True
                        record.update(passed=True,insertion_backoff_m=candidate.insertion_backoff_m)
                if safe and self.closed_payload_eligibility(candidate,branch['contact_joint_positions'])['passed']:
                    branches.append(branch)
                if backed:break
            pair.update(success=bool(branches),pair_candidates=branches);checked[key]=pair
            if sum(row['success'] for row in checked.values())>=limit:break

    def retry_fixture_backoff_pairs(self,candidates,pairs,lift_ids):
        """Re-solve only contacts the planner rejected while the open pads sat inside a fixture.

        ``lift_ids`` is None when predicted lift gates are strict; rescued
        candidates then still need their own lift screen and are not admitted.
        """
        if lift_ids is None:return
        retry=[candidate for candidate in candidates if candidate.fixture_backoff is not None and
            candidate.insertion_backoff_m==0. and not pairs.get((candidate.source_index,0),{}).get('success')]
        if not retry:return
        planner=self.task.planner
        disabled=sorted({candidate.target_name for candidate in retry}|set(self.contact_approach_obstacle_names()))
        shifted=[candidate.fixture_backoff[1] for candidate in retry]
        quaternions=[candidate.orientations_wxyz[0] for candidate in retry]
        for name in disabled:planner.enable_obstacle(name,False)
        try:
            records=planner.analytic_batch_continuous_goal_pairs(PIPER_ARM_JOINT_NAMES,self.task.q(),
                [candidate.pregrasp_m for candidate in retry],quaternions,
                [pose[:3,3] for pose in shifted],quaternions,fallback_to_numerical=False)
        finally:
            for name in disabled:planner.enable_obstacle(name,True)
        adapter=getattr(self,'planner',None)
        import os
        if (getattr(adapter,'batch_context',None) is not None and hasattr(adapter,'prepare_batch_approaches')
                and os.environ.get('GRASP_BATCH_APPROACH','1')!='0'
                and getattr(planner,'_attached_payload_box',None) is None):
            # Rescued contacts need the same complete-approach proof (and plan
            # cache) as first-pass endpoints, not the per-candidate trajopt fallback.
            own=[i for i,(candidate,record) in enumerate(zip(retry,records))
                if record.get('success') and candidate.target_name==adapter.target]
            if own:
                proved=adapter.prepare_batch_approaches(PIPER_ARM_JOINT_NAMES,self.task.q(),
                    [retry[i].pregrasp_m for i in own],[quaternions[i] for i in own],
                    [shifted[i][:3,3] for i in own],[records[i] for i in own],fixture_backoff=True)
                records=list(records)
                for i,record in zip(own,proved):
                    records[i]=dict(record,continuation_solution_count=records[i].get('continuation_solution_count'))
        for candidate,record in zip(retry,records):
            row=dict(kind='jaw_fixture_backoff_pair_ik',candidate=candidate.source_index,
                target=candidate.target_name,insertion_backoff_m=candidate.fixture_backoff[0],
                passed=bool(record.get('success')),
                contact_collision_free=record.get('continuation_solution_count'))
            self.tool_records.append(row)
            if not record.get('success'):continue
            back,pose,support=candidate.fixture_backoff
            candidate.learned_pose=candidate.pose.copy()
            candidate.pose=pose;candidate.pregrasp_offset_m-=back
            candidate.insertion_backoff_m=back;candidate.support=support
            if 'pad_contact' in support:candidate.geometry=dict(support['pad_contact'])
            candidate.insertion_backoff_reason=('open_pads_inside_neighbour_parcel'
                if str(support.get('initial_blocking_box','')).startswith('parcel_') else
                'open_pads_inside_static_fixture')
            pairs[(candidate.source_index,0)]=record
            lift_ids.add(candidate.source_index)

    def tool_insertion_backoff(self,candidate,branch,backoffs_m=(.01,.02,.03,.04,.05),
                               maximum_joint_jump_rad=.35):
        """Seat a learned grasp shallower when the full-depth closing stroke strikes a neighbour.

        Orientation and pregrasp are unchanged: the contact retreats along the
        approach axis and the pregrasp offset shrinks by the same amount, so the
        checked pregrasp IK branch stays valid.
        """
        attempts=[];target=candidate.target_name;planner=self.task.planner
        seed=np.asarray(branch['contact_joint_positions'],dtype=float)
        quaternion=candidate.orientations_wxyz[0]
        points=self.target_contexts[target]['points']
        for back in backoffs_m:
            if back>=candidate.pregrasp_offset_m:break
            pose=candidate.pose.copy();pose[:3,3]=candidate.tcp_contact_m-back*candidate.pose[:3,2]
            row=dict(insertion_backoff_m=float(back));attempts.append(row)
            solutions=[np.asarray(item['joint_positions'],dtype=float) for item in
                planner.analytic_goal_candidates(PIPER_ARM_JOINT_NAMES,seed,pose[:3,3],quaternion)]
            jumps=[float(np.max(np.abs(q-seed))) for q in solutions]
            if not solutions or min(jumps)>maximum_joint_jump_rad:
                row.update(passed=False,reason='no_continuous_contact_ik');continue
            joints=solutions[int(np.argmin(jumps))]
            planner.enable_obstacle(target,False)
            try:clear=all(planner.check_states(PIPER_ARM_JOINT_NAMES,[joints]))
            finally:planner.enable_obstacle(target,True)
            if not clear:
                row.update(passed=False,reason='contact_collision');continue
            safe,sweep=self.task.closing_sweep_clear(joints,target)
            row.update(closing_sweep=sweep)
            if not safe:
                row.update(passed=False,reason='closing_sweep_strikes_neighbour');continue
            local=(points-pose[:3,3])@pose[:3,:3]
            support=observed_sweep_support(local,self.task.jaw_gaps,self.task.pad_z_centers,
                self.task.pad_half_extents)
            if not support['supported']:
                row.update(passed=False,reason='no_observed_support_at_shallower_depth');continue
            contact=backoff_pad_contact(self.task,local)
            if contact is None:
                row.update(passed=False,reason='no_observed_pad_contact_at_shallower_depth');continue
            row.update(passed=True)
            candidate.learned_pose=candidate.pose.copy()
            candidate.pose=pose;candidate.pregrasp_offset_m-=back
            candidate.insertion_backoff_m=float(back);candidate.support=support
            candidate.geometry=dict(contact)
            candidate.insertion_backoff_reason='closing_sweep_strikes_neighbour'
            return dict(branch=dict(branch,contact_joint_positions=joints),attempts=attempts)
        return dict(branch=None,attempts=attempts)

    def closed_payload_eligibility(self,candidate,joints):
        key=(candidate.source_index,np.ascontiguousarray(joints,dtype='<f8').tobytes())
        if key in self.closed_payload_checks:return self.closed_payload_checks[key]
        began=time.perf_counter();context=self.target_contexts[candidate.target_name]
        if 'width_source' not in candidate.geometry:
            local=(context['points']-candidate.pose[:3,3])@candidate.pose[:3,:3]
            geometry=observed_pad_contact(local,self.task.jaw_angles,self.task.jaw_gaps,
                self.task.pad_z_centers,self.task.pad_half_extents,self.args.max_grasp_width)
            candidate.geometry.update(geometry if geometry is not None else dict(
                observed_width_m=self.args.max_grasp_width,contact_aperture_m=self.args.max_grasp_width,
                width_source='unknown_full_aperture_preflight_assumption',closed_width_verified=False,
                unseen_extent_bounded=False,requires_contact_feedback=True))
        if not predicted_grip_gates_enabled(self):
            report=dict(passed=True,skipped=True,kind='closed_payload_eligibility',
                candidate=candidate.source_index,prediction_only=True,
                actual_loaded_route_required=True,wall_s=time.perf_counter()-began,
                reason='Partial-cloud width is not a measured closed-hand state')
            self.closed_payload_checks[key]=report;self.tool_records.append(report)
            return report
        width=candidate.geometry['contact_aperture_m'];target=context['target']
        collision=self.task.screen_predicted_payload(joints,target,width)
        report=dict(passed=collision['passed'],predicted_payload_self_collision=collision)
        if collision['passed']:
            parameters=self.task.predicted_grasp_timing(joints,target,width)
            holding=self.task.dynamics.static_reports([joints],PIPER_ARM_JOINT_NAMES,parameters)[0]
            report.update(passed=holding['passed'],predicted_closed_grip_static=holding)
        report.update(kind='closed_payload_eligibility',candidate=candidate.source_index,
            prediction_only=True,wall_s=time.perf_counter()-began)
        self.closed_payload_checks[key]=report;self.tool_records.append(report)
        return report

    def tool_prepare_contact(self,candidate,target_name,contact,attempt):
        context=self.target_contexts[candidate.target_name]
        self.target=context['target'];self.points=context['points'];self.visible=context['visible']
        self.planner.target=self.target['name']
        refiner=getattr(self.task,'pad_refiner',None)
        if refiner is not None:refiner.set_target(self.target)
        safe,sweep=self.task.closing_sweep_clear(contact.selected_goal,target_name)
        attempt['jaw_closing_sweep']=dict(passed=safe,samples=sweep)
        if not safe:return False
        proof=self.closed_payload_eligibility(candidate,contact.selected_goal)
        attempt['closed_payload_eligibility']=proof
        if not proof['passed']:return False
        self.current_candidate=candidate
        self.current_contact=contact
        return True

    def tool_defer_loaded_preflight(self,candidate,target_name,contact,attempt):
        if predicted_grip_gates_enabled(self):return False
        delta=self.task.frame()[:3,:3].T@np.asarray([0.,0.,getattr(self.args,'lift_rise_m',.12)])
        attempt.update(selected=True,loaded_preflight_deferred=True,
            short_lift_validation_success=None,short_lift_validation_status='DEFERRED_UNTIL_MEASURED_GRIP',
            planned_lift_height_m=float(np.linalg.norm(delta)),planned_lift_delta_m=delta,
            actual_loaded_route_required=True,physical_grip_verified=False)
        return True

    def tool_pregrasp_path_acceptable(self,geometry):
        length=float(geometry['path_length_m'])
        return bool(np.isfinite(length) and length>=0. and (
            not predicted_grip_gates_enabled(self) or length<=1.5))

    @contextmanager
    def closed_tool(self):
        candidate=self.current_candidate
        angle=(0. if candidate is None else float(np.interp(
            candidate.geometry.get('contact_aperture_m',self.args.max_grasp_width),
            self.task.jaw_gaps[::-1],self.task.jaw_angles[::-1])))
        original=getattr(self,'_planning_hand_angle',float(
            self.task.robot.data.joint_pos[0,self.task.drive_ids[0]]))
        self._planning_hand_angle=angle
        self.task.hand.set_angle(angle)
        try:yield angle
        finally:
            self.task.hand.set_angle(original)
            self._planning_hand_angle=original

    @contextmanager
    def loaded_query_scope(self,parameters=None):
        # One frozen payload/world/closed hand only. Never carry these endpoint
        # or opening proofs across candidates, actual-state binding or frames.
        old=self.planner.release_ik_cache
        self.planner.release_ik_cache={}
        self.planner.release_ik_stats=dict(queries=0,cache_hits=0)
        self.release_goal_cache={}
        self.release_check_counts=dict(queries=0,region_rejected=0,opening_rejected=0,accepted=0,cache_hits=0)
        if parameters is None and self.current_candidate is not None:
            parameters=self.task.predicted_grasp_timing(self.current_contact.selected_goal,self.target,
                self.current_candidate.geometry['contact_aperture_m'])
        object.__setattr__(self.planner,'gravity_parameters',parameters)
        try:yield
        finally:
            self.planner.release_ik_cache=old
            object.__setattr__(self.planner,'gravity_parameters',None)

    def tool_short_lift_query(self,*args,**kwargs):
        # In this kinematic precheck the CLOSED target follows the tool. The
        # following complete compiler proves the actual attached payload;
        # leaving its stationary source box here rejects every valid lift.
        with self.closed_tool():
            self.task.planner.enable_obstacle(self.target['name'],False)
            try:return self.planner.plan_cartesian_line_interpolated(*args,**kwargs)
            finally:self.task.planner.enable_obstacle(self.target['name'],True)

    def tool_required_rigid_lift(self,source_minimum):
        # The nominal target remains120mm. Do not reject a checked blend for
        # missing that target by IK roundoff; retain the source physical minimum.
        return float(source_minimum)

    def tool_lift_displacement_candidates(self,normal,**kwargs):
        return jaw_lift_displacement_candidates(normal,getattr(self.args,'lift_rise_m',.12),**kwargs)

    def tool_fixed_drop_option(self,option):
        xy=getattr(self.args,'jaw_release_center_world_xy',(.42,-.16))
        center=(invert_transform(self.task.frame())@np.array([*xy,SCENE2_BELT_TOP_Z_M,1.]))[:3]
        return {**option,'release_position':[center[0],center[1],option['release_position'][2]],
            'predrop_position':[center[0],center[1],option['predrop_position'][2]]}

    def tool_release_orientations(self,normal,roll_count=4):
        candidate=self.current_candidate
        if candidate is None:raise RuntimeError('Release orientation requires the checked grasp transform')
        local=(getattr(self,'payload_local',None) if hasattr(self,'payload_local') else
            invert_transform(candidate.pose)@pose_matrix(self.target['center'],self.target['quaternion_wxyz']))
        frame_rotation=self.task.frame()[:3,:3]
        object_rotation=frame_rotation@candidate.pose[:3,:3]@local[:3,:3]
        axis=int(np.argmax(abs(object_rotation[2])))
        upward=object_rotation[:,axis]*np.sign(object_rotation[2,axis])
        level=Rotation.align_vectors(np.array([[0.,0.,1.]]),upward[None])[0].as_matrix()
        rotations=[candidate.pose[:3,:3]]
        # A held jaw grasp fixes the tool->payload transform. Unlike a suction
        # cup, axial rolls alone cannot span reachable free-placement poses.
        # These are goal poses in the SAME batched source compiler, not added
        # reorientation motion stages or alterations to the learned grasp.
        for axis_name in ('x','y'):
            rotations.extend(candidate.pose[:3,:3]@Rotation.from_euler(axis_name,angle).as_matrix()
                for angle in (.35,-.35,.7,-.7,1.05,-1.05))
        # Vacuum's upright TCP implies an upright package. A side jaw grasp
        # has a different tool->payload rotation; upright the PACKAGE, never
        # copy the vacuum-tool axes onto the jaw base.
        rotations.extend(frame_rotation.T@Rotation.from_euler('z',yaw).as_matrix()@level@object_rotation@local[:3,:3].T
            for yaw in np.linspace(0.,2*np.pi,roll_count,endpoint=False))
        return [matrix_to_quat_wxyz(rotation) for rotation in rotations]

    def _jaw_release_placement_options(self,search_mode):
        """Enumerate belt placement goals for the held jaw transform."""
        dimensions=np.asarray(self.target['dimensions']);options=[]
        for index,quaternion in enumerate(self.tool_release_orientations([0,0,1],roll_count=16)):
            rotation=quat_wxyz_to_matrix(quaternion)
            extent=abs(self.task.frame()[:3,:3]@rotation@self.payload_local[:3,:3])@dimensions/2
            centers=release_centers_world(dimensions,extent,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M)
            if not centers:continue
            preferred=getattr(self.args,'jaw_release_center_world_xy',(.42,-.16))
            xy=min(centers,key=lambda p:np.linalg.norm(p[:2]-preferred))[:2]
            for center in centers:
                if search_mode!='grid' and not np.array_equal(center[:2],xy):continue
                point=(invert_transform(self.task.frame())@np.r_[center,1.])[:3]-rotation@self.payload_local[:3,3]
                options.append(dict(release_position=point,predrop_position=point,
                    drop_quaternion_wxyz=quaternion,drop_roll_index=index,
                    release_search_mode=search_mode))
        return options

    def _scene2_early_drop_contract(self,target_name,target_box,contact_tcp_position,lift_position,drop_quaternion):
        candidate=self.current_candidate
        if candidate is None:raise RuntimeError('Release contract requires a checked jaw contact')
        self.payload_local=invert_transform(candidate.pose)@pose_matrix(
            self.target['center'],self.target['quaternion_wxyz'])
        search_mode=getattr(self.args,'jaw_release_search','fixed')
        options=self.cache_jaw_release_options(self._jaw_release_placement_options(search_mode))
        # Elevated wall mounts can make the preferred XY unreachable for some
        # held tip grasps. Expand the placement lattice before aborting.
        if (search_mode!='grid' and
                not any(option.get('exact_release_analytic_ik') for option in options)):
            self.tool_records.append(dict(kind='held_release_preferred_xy_unreachable',
                preferred_search_mode=search_mode,input_goals=len(options),
                fallback_search_mode='grid'))
            options=self.cache_jaw_release_options(self._jaw_release_placement_options('grid'))
        options=self.checked_release_endpoints(options)
        self.release_options=options
        return dict(target={},options=options)

    def cache_jaw_release_options(self,options):
        """Preserve Piper's reachable-release-first contract for this held transform."""
        self.scene2_predrop_cache=[]
        if not options:return []
        started=time.perf_counter()
        with self.closed_tool():
            groups=self.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,self.task.q(),
                [option['release_position'] for option in options],
                [option['drop_quaternion_wxyz'] for option in options])
        if len(groups)!=len(options):raise RuntimeError('Incomplete release endpoint batch')
        enriched=[]
        for option,candidates in zip(options,groups):
            row={**option,'exact_release_analytic_ik':bool(candidates),
                'exact_release_analytic_solution_count':len(candidates)}
            if candidates:
                joints=[candidate['joint_positions'] for candidate in candidates]
                row.update(predrop_joint_positions=joints[0],predrop_joint_candidates=joints,
                    release_joint_limit_margin_rad=release_joint_margin(joints[0]),
                    predrop_joint_source='held_transform_release_cache',
                    cached_predrop_height_m=float(option['predrop_position'][2]))
                self.scene2_predrop_cache.append(dict(success=True,
                    height_m=float(option['predrop_position'][2]),position_m=option['predrop_position'],
                    drop_roll_index=option['drop_roll_index'],quaternion_wxyz=option['drop_quaternion_wxyz'],
                    joint_positions=joints[0],joint_candidates=joints))
            enriched.append(row)
        # Retain source reachability-first ordering, then prefer joint
        # interior for the heavier jaw before minimizing release height.
        enriched.sort(key=release_option_rank)
        self.tool_records.append(dict(kind='held_transform_release_endpoint_cache',
            input_goals=len(options),reachable_goals=sum(bool(group) for group in groups),
            wall_s=time.perf_counter()-started,full_loaded_path_validation_still_required=True))
        return enriched

    def checked_release_endpoints(self,options):
        """Cheap loaded endpoint eligibility, not complete-path precommit."""
        began=time.perf_counter()
        poses=[(index,q) for index,option in enumerate(options)
            for q in option.get('predrop_joint_candidates',())]
        if not poses:
            self.scene2_predrop_cache=[]
            return []
        parameters=getattr(self,'actual_load_parameters',None)
        if parameters is None:parameters=self.planner.gravity_parameters
        if parameters is None:
            parameters=self.task.predicted_grasp_timing(self.current_contact.selected_goal,self.target,
                self.current_candidate.geometry['contact_aperture_m'])
        reports=self.task.dynamics.static_reports([q for _,q in poses],PIPER_ARM_JOINT_NAMES,parameters)
        if len(reports)!=len(poses):raise RuntimeError('Incomplete loaded release endpoint proof')
        allowed={}
        for (index,q),proof in zip(poses,reports):
            if proof['passed']:allowed.setdefault(index,[]).append(q)
        result=[dict(option,predrop_joint_positions=allowed[index][0],
            predrop_joint_candidates=allowed[index],exact_release_analytic_solution_count=len(allowed[index]),
            exact_release_analytic_ik=True,
            release_joint_limit_margin_rad=release_joint_margin(allowed[index][0]))
            for index,option in enumerate(options) if index in allowed]
        result.sort(key=release_option_rank)
        self.scene2_predrop_cache=[dict(success=True,height_m=float(row['predrop_position'][2]),
            position_m=row['predrop_position'],drop_roll_index=row['drop_roll_index'],
            quaternion_wxyz=row['drop_quaternion_wxyz'],joint_positions=row['predrop_joint_positions'],
            joint_candidates=row['predrop_joint_candidates']) for row in result]
        self.tool_records.append(dict(kind='loaded_release_endpoint_eligibility',input_goals=len(options),
            checked_ik_branches=len(poses),feasible_goals=len(result),
            full_loaded_path_validation_still_required=True,wall_s=time.perf_counter()-began))
        return result

    def tool_transport_rule_preflight(self,*args,**kwargs):
        args=list(args)
        option=dict(args[6])
        rotation=quat_wxyz_to_matrix(option['drop_quaternion_wxyz'])
        offset=rotation@self.payload_local[:3,3]
        # Suction TCP is on the box surface; GraspGen TCP is ~195mm behind
        # the pads. The placement-region gate is about the PARCEL, not whether
        # the jaw base itself is over the belt. Do not change execution goals.
        option['release_position']=np.asarray(option['release_position'])+offset
        option['predrop_position']=np.asarray(option['predrop_position'])+offset
        args[6]=option
        args[9]=(invert_transform(self.task.frame())@np.array([0.,0.,SCENE2_BELT_TOP_Z_M,1.]))[2]
        # A jaw may grip from the side; only vacuum needs top-facing normals.
        kwargs['minimum_normal_z']=-1.
        return scene2_transport_rule_preflight(*args,**kwargs)

    def tool_release_goal_clear(self,joints):
        counts=self.release_check_counts
        counts['queries']+=1
        key=np.ascontiguousarray(joints,dtype='<f8').tobytes()
        if key in self.release_goal_cache:
            counts['cache_hits']=counts.get('cache_hits',0)+1
            return self.release_goal_cache[key]
        if self.planner.gravity_parameters is not None:
            torque=self.task.dynamics.static_reports([joints],PIPER_ARM_JOINT_NAMES,
                self.planner.gravity_parameters)[0]
            if not torque['passed']:
                counts['torque_rejected']=counts.get('torque_rejected',0)+1
                self.release_goal_cache[key]=False
                return False
        tool=pose_matrix(*self.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,joints))
        obj=self.task.frame()@tool@self.payload_local
        extent=abs(obj[:3,:3])@np.asarray(self.target['dimensions'])/2
        if not release_center_is_safe(obj[:3,3],self.target['dimensions'],extent,
                SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M):
            counts['region_rejected']+=1
            self.release_goal_cache[key]=False
            return False
        with self.closed_tool() as closed:
            try:
                for angle in np.linspace(closed,0.,max(2,int(np.ceil(abs(closed)/.05))+1)):
                    self.task.hand.set_angle(float(angle))
                    if not all(self.planner.check_states(PIPER_ARM_JOINT_NAMES,[joints])):
                        counts['opening_rejected']+=1
                        self.release_goal_cache[key]=False
                        return False
                counts['accepted']+=1
                self.release_goal_cache[key]=True
                return True
            finally:self.task.hand.set_angle(closed)

    def tool_release_goals_clear(self,joints):
        """Same release gates, grouped by hand angle instead of by goal."""
        from curobo.types.state import JointState
        values=np.asarray(joints,dtype=float)
        keys=[np.ascontiguousarray(row,dtype='<f8').tobytes() for row in values]
        pending=list(dict.fromkeys(index for index,key in enumerate(keys) if key not in self.release_goal_cache))
        if not pending:return [self.release_goal_cache[key] for key in keys]
        rows=values[pending];valid=np.ones(len(rows),dtype=bool)
        if self.planner.gravity_parameters is not None:
            proofs=self.task.dynamics.static_reports(rows,PIPER_ARM_JOINT_NAMES,self.planner.gravity_parameters)
            if len(proofs)!=len(rows):raise RuntimeError('Incomplete release torque batch')
            valid&=np.asarray([row['passed'] for row in proofs],dtype=bool)
        raw=self.planner.planner
        order=[PIPER_ARM_JOINT_NAMES.index(name) for name in raw.joint_names]
        state=JointState.from_position(raw.tensor_args.to_device(np.ascontiguousarray(rows[:,order])),
            joint_names=list(raw.joint_names))
        fk=raw.motion_gen.compute_kinematics(state).ee_pose
        points=fk.position.detach().cpu().numpy();quats=fk.quaternion.detach().cpu().numpy()
        for index,(position,quaternion) in enumerate(zip(points,quats)):
            obj=self.task.frame()@pose_matrix(position,quaternion)@self.payload_local
            extent=abs(obj[:3,:3])@np.asarray(self.target['dimensions'])/2
            valid[index]&=release_center_is_safe(obj[:3,3],self.target['dimensions'],extent,
                SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M)
        with self.closed_tool() as closed:
            try:
                for angle in np.linspace(closed,0.,max(2,int(np.ceil(abs(closed)/.05))+1)):
                    active=np.flatnonzero(valid)
                    if not len(active):break
                    self.task.hand.set_angle(float(angle))
                    valid[active]=self.planner.check_states(PIPER_ARM_JOINT_NAMES,rows[active])
            finally:self.task.hand.set_angle(closed)
        for index,passed in zip(pending,valid):self.release_goal_cache[keys[index]]=bool(passed)
        self.release_check_counts['batch_queries']=self.release_check_counts.get('batch_queries',0)+1
        self.release_check_counts['batch_goals']=self.release_check_counts.get('batch_goals',0)+len(rows)
        return [self.release_goal_cache[key] for key in keys]

    def preflight_scene2_complete_route(self,*args,**kwargs):
        self.release_check_counts=dict(queries=0,region_rejected=0,opening_rejected=0,accepted=0)
        write_json(self.task.cycle_dir/'source_release_contract.json',dict(
            payload_local=self.payload_local,release_options=args[5],target=self.target,
            tool_pose=self.current_candidate.pose))
        if getattr(self.task,'source_release_diagnostics',False):
            write_json(self.task.cycle_dir/f'source_release_contract_{self.current_candidate.source_index}.json',dict(
                payload_local=self.payload_local,release_options=args[5],target=self.target,
                tool_pose=self.current_candidate.pose,contact_joints=args[1],
                predicted_angle_rad=float(np.interp(self.current_candidate.geometry['contact_aperture_m'],
                    self.task.jaw_gaps[::-1],self.task.jaw_angles[::-1]))))
        with self.loaded_query_scope(),self.closed_tool() as angle:
            result=super().preflight_scene2_complete_route(*args,**kwargs)
            result['jaw_release_check_counts']=self.release_check_counts
            result['jaw_release_ik_cache']=dict(self.planner.release_ik_stats)
            if result['ok']:
                self.prepared=copy.deepcopy(result)
                path=split_preparation(result['prepared_route']['preparation'])
                report=dict(backend='PiperSelectionRuntime.preflight_scene2_complete_route',
                    prediction_only=True,checked_before_physical_grip=True)
                store_preflight(self.task,self.target,args[1],self.payload_local,angle,path,report)
                write_json(self.task.cycle_dir/'loaded_transfer_preflight.json',report)
            return result

def select_with_piper_source(task,response):
    """Prefer the highest observed parcel; fall back within this same frame."""
    excluded=set();history=[];began=time.perf_counter()
    patterns=('raw_candidate_budget.json','planning_world*.json','source_planning_policy.json',
        'candidate_plans*.json','jaw_tool_eligibility.json','jaw_native_proposal*',
        'batch_approach_profile*.json','loaded_transfer_preflight.json')
    def artifacts():
        return {path:(path.stat().st_mtime_ns,path.stat().st_size)
            for pattern in patterns for path in task.cycle_dir.glob(pattern) if path.is_file()}
    while True:
        previous=artifacts();attempt_started=time.perf_counter()
        choice=_select_with_piper_source(task,response,frozenset(excluded))
        attempt_wall_s=time.perf_counter()-attempt_started
        record_path=task.cycle_dir/'raw_candidate_budget.json'
        budget=json.loads(record_path.read_text()) if record_path.is_file() else {}
        target=getattr(task,'_source_attempt_target',budget.get('selected_package'))
        remaining=budget.get('remaining_candidates',0) if target is not None else 0
        if choice is not None:
            failure=None
        elif target is None:
            failure='no_visible_package'
        elif not remaining:
            failure='no_qualified_or_supported_candidates'
        else:
            failure='no_complete_approach'
        # Keep the legacy final files untouched, while retaining overwritten
        # per-target evidence (including failed targets) in an indexed archive.
        archive=task.cycle_dir/'source_target_attempts'/f'attempt_{len(history):02d}'
        archive.mkdir(parents=True,exist_ok=True)
        saved={}
        for path,stamp in artifacts().items():
            if previous.get(path)==stamp:continue
            destination=archive/path.name
            shutil.copyfile(path,destination)
            saved[path.name]=str(destination.relative_to(task.cycle_dir))
        history.append(dict(target=target,selected=choice is not None,
            candidate_count=remaining,failure=failure,wall_s=attempt_wall_s,artifacts=saved,
            selected_candidate=choice.get('candidate') if choice is not None else None))
        write_json(task.cycle_dir/'package_fallback.json',dict(
            policy='observed_height_then_next_visible_package',attempts=history,
            total_wall_s=time.perf_counter()-began,
            same_rgbd_frame=True,raw_poses_modified=False))
        if choice is not None:return choice
        if target is None or target in excluded:return None
        if getattr(task.args,'grasp_candidate_policy','highest-top50')=='historical-full':return None
        excluded.add(target)
        if len(excluded)>=len(task.assets):return None
        budget=getattr(task,'planning_pass_budget',None)
        if budget is not None and budget.exhausted(history):return None


def _select_with_piper_source(task,response,excluded_targets=()):
    task._source_attempt_target=None
    began=time.perf_counter()
    from .grasp_planning_frame_cache import load_frame,signature
    frame_preparation=load_frame(response['predictions'])
    poses,scores,candidate_masks,observation=(frame_preparation.poses,frame_preparation.scores,
        frame_preparation.masks,frame_preparation.observation)
    if not len(poses):return None
    if candidate_masks.shape!=(len(poses),):raise ValueError('Missing per-candidate instance binding')
    boxes=task.sync_world()
    from .grasp_scene_candidates import observed_candidate_contexts
    base_excluded=set(task.finished)|set(task.deferred)
    context_key=signature((boxes,base_excluded))
    contexts,mask_targets=frame_preparation.memo('instances',context_key,
        lambda:observed_candidate_contexts(candidate_masks,observation,boxes,base_excluded))
    contexts={name:context for name,context in contexts.items() if name not in excluded_targets}
    if not contexts:return None
    highest_name,top_indices=highest_package_top_indices(scores,candidate_masks,contexts,mask_targets)
    surface_report=None
    if getattr(task.args,'grasp_surface_mode','any')=='top-opposed':
        from collections import Counter
        from .grasp_top_surface import top_opposed_candidates
        instance_ids=np.flatnonzero([mask_targets.get(int(mask))==highest_name for mask in candidate_masks])
        up=task.frame()[:3,:3].T@np.asarray([0.,0.,1.])
        surface_key=signature((instance_ids,contexts[highest_name]['mask_indices'],up,
            task.args.max_grasp_width,GRASPGEN_DEPTH_M))
        allowed,evidence,reasons=frame_preparation.memo('surface',surface_key,
            lambda:top_opposed_candidates(poses[instance_ids],contexts[highest_name]['points'],
                up,task.args.max_grasp_width,depth_m=GRASPGEN_DEPTH_M))
        eligible=instance_ids[allowed]
        top_indices=eligible[raw_top_candidate_indices(scores[eligible])]
        surface_report=dict(mode='top-opposed',input_instance_candidates=len(instance_ids),
            qualified_candidates=len(eligible),reasons=dict(Counter(reasons)),geometry=evidence,
            selection_order='Highest observed package -> top/opposed filter -> raw score top50',
            side_grasp_fallback=False,poses_modified=False)
    historical=(getattr(task.args,'grasp_candidate_policy','highest-top50')=='historical-full' and
        surface_report is None)
    if historical and surface_report is None:
        highest_name=next(iter(contexts))
        top_indices=np.flatnonzero(np.isfinite(scores))
        top_indices=top_indices[np.argsort(-scores[top_indices],kind='stable')]
    target=contexts[highest_name]['target']
    task._source_attempt_target=highest_name
    for context in contexts.values():
        if getattr(task.args,'parcel_reposition',False):
            if task.reposition_workspace is None:
                raise RuntimeError('Repositioning has no frame-bound capture workspace')
            from .grasp_reposition import cache_reposition_observation
            cache_reposition_observation(task.reposition_observations,context['target']['index'],dict(
                target=context['target'],points=context['points'],capture_id=getattr(task,'reposition_capture_id',None),
                source_predictions=response['predictions'],workspace_bounds_robot_m=(
                    getattr(task,'reposition_workspace_nominal',None) or task.reposition_workspace),
                pixels=context['pixels'],reference_depth_m=context['reference_depth_m']))
    if task.pad_refiner is not None:task.pad_refiner.set_target(target)
    from .scene2_conveyor import scene2_static_cuboids_robot
    world=dict(boxes=boxes,static_boxes=scene2_static_cuboids_robot(),arm_q=task.q(),target=target,
        hand_joints_rad=task.robot.data.joint_pos[0,task.hand_ids].cpu().numpy(),
        robot_frame_world_m=task.frame(),robot_collision_model=task.planner.model_provenance,
        parcel_collision_boxes=task._planner_parcel_boxes if hasattr(task,'_planner_parcel_boxes') else boxes,
        perception_predictions=response['predictions'],selected_instance_rank=response['metadata']['selected_instance_rank'],
        observed_target_mask_indices={name:row['mask_indices'] for name,row in contexts.items()},
        all_instances_predicted=response['metadata'].get('all_instances_predicted',False))
    registry=getattr(task,'source_failed_extractions',FailedExtractionRegistry())
    world['source_retry_state']=dict(schema_version=1,finished_indices=sorted(task.finished),
        deferred_indices=sorted(task.deferred),failed_poses_robot_m=[np.asarray(p).tolist() for p in task.failed_poses],
        released_departure_obstacle=getattr(task.planner,'release_departure_obstacle',None),
        extraction_registry=dict(maximum_attempts=registry.maximum_attempts,tolerance_m=registry.tolerance_m,
            records=copy.deepcopy(registry.records)))
    write_json(task.cycle_dir/'planning_world.json',world)
    write_json(task.cycle_dir/f"planning_world_rank_{response['metadata']['selected_instance_rank']}.json",world)
    approach_clearance=jaw_approach_clearance(task)
    static_boxes=world['static_boxes']
    checks_started=time.perf_counter()
    def check_candidate(index):
        if not np.isfinite(poses[index]).all():return None,'invalid_pose'
        if source_contact_blacklisted(poses[index],task.failed_poses):return None,'previous_failed_contact'
        name=mask_targets.get(int(candidate_masks[index]))
        if name is None:return None,'no_live_instance_association'
        context=contexts[name];visible=context['visible']
        if historical:
            return LearnedCandidate(int(index),float(scores[index]),poses[index].copy(),
                name,visible,dict(supported=None),{},pregrasp_offset_m=approach_clearance,
                mask_indices=tuple(context['mask_indices'])),'deferred_to_source_reachability_then_quality'
        local=(context['points']-poses[index,:3,3])@poses[index,:3,:3]
        support=observed_sweep_support(local,task.jaw_gaps,task.pad_z_centers,task.pad_half_extents)
        if not support['supported']:return None,'unsupported_closing_envelope'
        # Prepared only; applied if the planner rejects the learned contact.
        # A parcel resting on another parcel is supported by it like a fixture.
        supports=static_boxes+[box for box in world['parcel_collision_boxes'] if box['name']!=name]
        backed,_=static_support_backoff(task,poses[index],context['points'],supports,
            maximum_backoff_m=approach_clearance)
        return LearnedCandidate(int(index),float(scores[index]),poses[index].copy(),
            name,visible,support,{},pregrasp_offset_m=approach_clearance,
            mask_indices=tuple(context['mask_indices']),fixture_backoff=backed),'passed'
    candidate_key=signature((context_key,static_boxes,world['parcel_collision_boxes'],
        task.failed_poses,approach_clearance,historical,task.args.max_grasp_width,
        getattr(task,'jaw_angles',None),getattr(task,'jaw_gaps',None),
        getattr(task,'pad_z_centers',None),getattr(task,'pad_half_extents',None)))
    def prepared_candidate(index):
        return frame_preparation.memo('candidate',(candidate_key,int(index)),
            lambda:check_candidate(index),mutable=True)
    checks=list(map(prepared_candidate,top_indices)) if historical else parallel_candidate_checks(top_indices,prepared_candidate)
    candidates=[candidate for candidate,_ in checks if candidate is not None]
    budget=dict(policy=f'highest_rgbd_package_raw_graspgen_top{RAW_CANDIDATE_LIMIT}_no_refill',raw_candidate_limit=RAW_CANDIDATE_LIMIT,
        top_surface_filter=surface_report,
        selected_package=highest_name,
        selected_package_height_q95_m=contexts[highest_name]['visible']['height_q95_m'],
        visible_package_heights_q95_m={name:row['visible']['height_q95_m'] for name,row in contexts.items()},
        cpu_check_workers=min(CPU_CHECK_WORKERS,len(top_indices)),
        gpu_collision_schedule='single_owner_curobo_batched_endpoints',
        raw_candidate_count=len(scores),selected_raw_ids=top_indices.tolist(),
        candidate_checks=[dict(candidate=int(index),score=float(scores[index]),result=result)
            for index,(_,result) in zip(top_indices,checks)],
        cpu_check_wall_s=time.perf_counter()-checks_started,
        frame_preparation=frame_preparation.statistics(),
        remaining_candidates=len(candidates),lower_rank_refill=False)
    if historical:
        budget.update(policy='historical_full_source_search_with_package_fallback',raw_candidate_limit=None,
            selected_package=None,cpu_check_workers=1,lower_rank_refill=True,
            scope='Historical-configuration compatibility, not a frozen historical code snapshot')
    write_json(task.cycle_dir/'raw_candidate_budget.json',budget)
    if not candidates:return None
    primary=contexts[target['name']]
    runner=JawPiperSelection(task,candidates,target,primary['points'],primary['visible'],contexts)
    write_json(task.cycle_dir/'source_planning_policy.json',dict(
        implementation='PiperSelectionRuntime',source_methods=SOURCE_METHOD_SHA256,
        tool_boundary_rewrites=TOOL_BOUNDARY_REWRITES,legacy_selector_used=False,
        raw_candidate_budget=budget,
        approach_dispatch='single_complete_piper_approach',
        candidate_frontier_size=5,same_frame_height_order_fallback=True,
        model_pose_or_score_modified=False,source_argument_defaults=SOURCE_ARGUMENT_DEFAULTS,
        effective_planning_configuration={key:getattr(runner.args,key) for key in SOURCE_ARGUMENT_DEFAULTS}))
    report_progress(task,'piper_source_candidate_transit',candidate_count=len(candidates),
        target=target['name'],observed_package_count=len(contexts),whole_frame_policy_call=True)
    response_future=Future();response_future.set_result(dict(response,ok=True))
    context=dict(cycle=getattr(task,'active_cycle',0),joint_names=PIPER_ARM_JOINT_NAMES,
        release_joints=task.q(),target=getattr(task.planner,'release_departure_obstacle',None))
    prefetched=dict(response_future=response_future,cycle_dir=task.cycle_dir,
        speculative_before_lift_validation=False,superseded_by_refresh=getattr(task,'planning_cancel',None))
    prepared=runner._prepare_next_pick(context,prefetched,task.boxes())
    write_json(task.cycle_dir/'jaw_tool_eligibility.json',runner.tool_records)
    write_json(task.cycle_dir/'jaw_native_proposal_proofs.json',runner.planner.proposal_reports)
    if runner.planner.proposal_paths:
        np.savez_compressed(task.cycle_dir/'jaw_native_proposal_paths.npz',**{
            f'{kind}_{index}':values for index,row in enumerate(runner.planner.proposal_paths)
            for kind,values in row.items()})
    selection=prepared['selected']
    candidate,_,_,approach,contact,attempts=selection
    if runner.approach_batch_reports:
        for attempt in attempts:
            if attempt.get('reason')!='suction_planning_profile':continue
            # These nested timings are inclusive. Subtracting every adapter
            # query from each source pass double-counted repeated selection.
            attempt['batch_approach_details']=copy.deepcopy(runner.approach_batch_reports)
            attempt['batch_approach_details_included_in_package_batch_pair_ik']=True
            attempt['counts']['trajopt_gpu_batch_calls']=sum(row['trajopt_batch_calls']
                for row in runner.approach_batch_reports)
            attempt['counts']['trajopt_gpu_batch_candidates']=sum(row.get('trajopt_candidates',0)
                for row in runner.approach_batch_reports)
    write_json(task.cycle_dir/f"candidate_plans_rank_{response['metadata']['selected_instance_rank']}.json",attempts)
    if candidate is None or approach is None or contact is None:return None
    context=contexts[candidate.target_name];target=context['target'];visible=context['visible']
    raw=poses[candidate.source_index]
    if candidate.insertion_backoff_m==0.:
        if not np.array_equal(candidate.pose,raw):
            raise RuntimeError('Source planner changed the raw learned pose')
    else:
        expected=raw.copy();expected[:3,3]-=candidate.insertion_backoff_m*raw[:3,2]
        if (not np.array_equal(candidate.learned_pose,raw) or
                not np.array_equal(candidate.pose[:3,:3],raw[:3,:3]) or
                not np.allclose(candidate.pose,expected,atol=1e-9)):
            raise RuntimeError('Insertion backoff changed more than the raw approach depth')
    write_json(task.cycle_dir/'candidate_plans.json',attempts)
    world['selection_wall_s']=time.perf_counter()-began
    world['target']=target;world['selected_target_mask_indices']=list(candidate.mask_indices)
    write_json(task.cycle_dir/'planning_world.json',world)
    selected_attempt=next((row for row in reversed(attempts) if row.get('selected') and
        int(row.get('candidate',-1))==candidate.source_index),{})
    delta=selected_attempt.get('planned_lift_delta_m')
    if delta is None:
        delta=candidate.normal*float(selected_attempt.get('planned_lift_height_m') or LIFT_HEIGHT_M)
    delta=np.asarray(delta,dtype=float)
    backoff=float(candidate.insertion_backoff_m)
    learned=candidate.pose if candidate.learned_pose is None else candidate.learned_pose
    policy_path=task.cycle_dir/'source_planning_policy.json'
    if backoff and policy_path.exists():
        policy=json.loads(policy_path.read_text())
        policy.update(model_pose_or_score_modified=True,
            selected_insertion_backoff_m=backoff,selected_insertion_backoff_reason=candidate.insertion_backoff_reason,
            insertion_backoff_policy='only_after_fixture_or_closing_sweep_strike')
        write_json(policy_path,policy)
    return dict(candidate=candidate.source_index,score=candidate.score,pose=candidate.pose,
        approach_corner_blend=getattr(approach,'corner_blend',None),
        learned_pose=learned.copy(),target=target,pregrasp=approach,contact=contact,
        width=candidate.geometry.get('contact_aperture_m',task.args.max_grasp_width),
        pregrasp_offset_m=candidate.pregrasp_offset_m,
        pregrasp_offset_mode=getattr(task.args,'jaw_pregrasp_mode','source'),
        target_mask_indices=list(candidate.mask_indices),
        original_prediction_preserved=backoff==0.,ranking_policy='learned',
        insertion_mode='original' if backoff==0. else f'backoff:{candidate.insertion_backoff_reason}',
        translation_change_from_learned_m=backoff,insertion_backoff_m=backoff,
        perception_predictions=response['predictions'],selection_score=candidate.score,
        predicted_pad_contact=candidate.geometry,planned_lift_rise_m=float(np.linalg.norm(delta)),
        planned_lift_delta_m=delta,
        candidate_source=dict(kind=('current_graspnet' if response['metadata'].get('model','').lower().startswith(
            'graspnet') else 'current_graspgen'),source_model=response['metadata'].get('model'),
            source_candidate=candidate.source_index,
            source_predictions=response['predictions']),
        loaded_transfer_preflight=(str(task.cycle_dir/'loaded_transfer_preflight.json')
            if runner.prepared is not None else None),
        observed_target_box=visible,
        planning_implementation='PiperSelectionRuntime')


def compile_actual_loaded_source(task,target,*,start=None,tool=None,obj=None,parameters=None,
                                 hand_angle=None,rise_m=None,label_prefix='',first_lift_only=False,lift_choice=None):
    """Actual closed-tool fallback uses the identical exported complete compiler."""
    began=time.perf_counter()
    if start is None:start=task.q();tool,obj,_=task.carried_pose()
    actual=dict(target,center=np.asarray(obj[:3,3]).tolist(),
        quaternion_wxyz=matrix_to_quat_wxyz(obj[:3,:3]).tolist())
    angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]]) if hand_angle is None else float(hand_angle)
    width=float(np.interp(angle,task.jaw_angles,task.jaw_gaps))
    candidate=LearnedCandidate(-1,0.,np.asarray(tool).copy(),target['name'],
        dict(name='held_payload'),dict(supported=True),dict(contact_aperture_m=width))
    runner=JawPiperSelection(task,[],actual,np.empty((0,3)),{})
    runner.actual_load_parameters=parameters
    runner.current_candidate=candidate
    runner.current_contact=SimpleNamespace(selected_goal=np.asarray(start))
    rise=float(task.args.lift_rise_m if rise_m is None else rise_m)
    delta=np.asarray([0.,0.,rise] if lift_choice is None else lift_choice['planned_lift_delta_m'],dtype=float)
    if delta.shape!=(3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)<=0.:
        raise ValueError('Selected source lift displacement must be a finite3D vector')
    original_pose=np.asarray(tool if lift_choice is None else lift_choice['pose'])
    hint=getattr(task,'source_loaded_hint',None)
    handoff=measured_piper_lift_handoff(runner,np.asarray(tool[:3,3]),original_pose[:3,3]+delta,
        delta,-original_pose[:3,2],hint,target['name'],task.cycle_dir)
    lift_position=handoff['lift_position']
    contract=runner._scene2_early_drop_contract(target['name'],actual,tool[:3,3],lift_position,None)
    with runner.loaded_query_scope(parameters),runner.closed_tool():
        if not contract['options']:
            preparation=None
            result=dict(ok=False,status='NO_LOAD_FEASIBLE_RELEASE_ENDPOINT')
            backend='tool_loaded_release_endpoint_batch'
        elif runner.args.piper_precommit_delivery:
            result=PiperSelectionRuntime.preflight_scene2_complete_route(runner,
                PIPER_ARM_JOINT_NAMES,start,target['name'],lift_position,candidate.orientations_wxyz[0],
                contract['options'],candidate.normal)
            preparation=None if not result['ok'] else result['prepared_route']['preparation']
            backend='PiperSelectionRuntime.preflight_scene2_complete_route'
        else:
            preparation=runner.prepare_scene2_attached_lift(PIPER_ARM_JOINT_NAMES,start,
                target['name'],lift_position,candidate.orientations_wxyz[0],
                runner.lift_contact_obstacle_names(),candidate.orientations_wxyz[0],contract['options'],
                lift_position_alternatives=handoff['lift_position_alternatives'],
                prepared_route=handoff['prepared_route'],prepared_route_future=handoff['prepared_route_future'],
                prepared_route_accepted=None if hint is None else hint.mark_consumed)
            result=dict(ok=preparation['success'],status=preparation['status'])
            backend='PiperSelectionRuntime.prepare_scene2_attached_lift'
    write_json(task.cycle_dir/f'{label_prefix}loaded_pair_search.json',dict(
        backend=backend,
        lift_corner_blend=(((preparation or {}).get('drop_plan_result') or {})
            .get('extraction_route_comparison') or {}).get('blend'),
        passed=result['ok'],status=result['status'],source_methods=SOURCE_METHOD_SHA256,
        before_physical_grip=task.attached is None,source_extra_staged_or_rotation_search=False,
        jaw_release_checks=runner.release_check_counts,tool_boundary_records=runner.tool_records,
        wall_s=time.perf_counter()-began))
    if not result['ok']:
        details={} if preparation is None else {key:preparation.get(key) for key in (
            'status','extraction_attempts','lift_endpoint_screen','cached_loaded_route_validation',
            'contact_escape_check','attach_profile','planning_duration_s','drop_planning_duration_s')}
        details.update(release_options=contract['options'],tool_boundary_records=runner.tool_records)
        write_json(task.cycle_dir/'source_loaded_failure_details.json',details)
        cuboids=list(task.planner._collision_cuboids.values())
        write_json(task.cycle_dir/'source_loaded_failure_world.json',dict(
            boxes=task.boxes(),static_boxes=[box for box in cuboids if not box['name'].startswith('parcel_')],
            parcel_collision_boxes=[box for box in cuboids if box['name'].startswith('parcel_')],
            target=actual,arm_q=np.asarray(start),hand_joints_rad=task.robot.data.joint_pos[0,task.hand_ids].cpu().numpy(),
            robot_frame_world_m=task.frame(),robot_collision_model=task.planner.model_provenance,
            lift_choice=None if lift_choice is None else {key:lift_choice[key] for key in (
                'pose','planned_lift_delta_m','perception_predictions','candidate')},
            dynamics_parameters=parameters,source_methods=SOURCE_METHOD_SHA256,
            scope='Frozen failed-query evidence only; not input to grasp generation'))
        return PlannedTrajectory(False,result['status'],tuple(PIPER_ARM_JOINT_NAMES))
    return split_preparation(preparation)
