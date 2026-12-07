"""Observed-cloud push proposals and a target-specific distal-contact guard."""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import matrix_to_quat_wxyz,quat_wxyz_to_matrix
from .grasp_asset import URDF,DRIVE_JOINT,PAD_LINKS,link_poses,origin_transform
from .contact_escape import obstacle_sphere_penetrations,validate_box_escape


def push_stroke_distances(values):
    distances=np.asarray(values,dtype=float)
    if (distances.ndim!=1 or not len(distances) or not np.isfinite(distances).all()
            or np.any(distances<.01) or np.any(distances>.10)):
        raise ValueError('Push stroke distances must be a nonempty finite list in [0.01,0.10] m')
    return tuple(map(float,distances))


def cache_reposition_observation(cache,index,observation):
    """Do not let a later SAM fragment replace a denser same-capture instance."""
    points=np.asarray(observation['points'])
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Finite nonempty observed instance points required')
    previous=cache.get(index)
    if (previous is not None and previous.get('capture_id')==observation.get('capture_id') and
            len(previous['points'])>=len(points)):
        return False
    cache[index]=observation
    return True


def refresh_reposition_from_camera(task):
    """Bind failed-contact recovery to a new RGB-D frame, not pre-grip points."""
    from .grasp_scene_candidates import observed_candidate_contexts
    directory=task.cycle_dir/'reposition_recapture'
    request=task.capture(task.active_cycle,cycle_dir=directory)
    future=task.executor.submit(task.worker.request,request)
    response,_,_=task.piper_runtime()._await_planner_while_rendering(
        future,'reposition_perception')
    with np.load(Path(response['predictions']).parent/'observed_instances.npz',allow_pickle=False) as saved:
        observation={key:saved[key].copy() for key in ('masks','pixels','points_robot_m','points_camera_m')}
    contexts,_=observed_candidate_contexts(np.arange(len(observation['masks'])),observation,
        task.sync_world(),set(task.finished))
    # Drop every old instance, including ones absent from this new view.
    task.reposition_observations.clear()
    for context in contexts.values():
        cache_reposition_observation(task.reposition_observations,context['target']['index'],dict(
            target=context['target'],points=context['points'],capture_id=request['id'],
            source_predictions=response['predictions'],workspace_bounds_robot_m=(
                request.get('nominal_workspace_bounds_robot_m') or request['workspace_bounds_robot_m']),
            pixels=context['pixels'],reference_depth_m=context['reference_depth_m']))
    return bool(contexts)


def calibrated_support_normal(boxes,name,gravity_up):
    """Use fixture calibration, not a parcel's simulator pose or semantic mask."""
    matches=[row for row in boxes if row['name']==name]
    gravity=np.asarray(gravity_up,dtype=float)
    if len(matches)!=1 or gravity.shape!=(3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity)<1e-9:
        raise ValueError('A unique calibrated support and finite gravity direction are required')
    normal=quat_wxyz_to_matrix(matches[0]['quaternion_wxyz'])[:,2]
    if np.dot(normal,gravity)<0.:normal=-normal
    return normal/np.linalg.norm(normal)


def push_collision_state(target,planner_parcels):
    """Use the same conservative named target and neighbor proxies as cuRobo."""
    matches=[box for box in planner_parcels if box['name']==target['name']]
    if len(matches)>1:
        raise ValueError('Push target needs a unique native collision identity')
    proxy=matches[0] if matches else target
    others=[box for box in planner_parcels if box.get('source_object',box['name'])!=target['name']]
    return proxy,others+[proxy]


def observed_reposition_change(reference_depth,current_depth,robot_excluded=None,threshold_m=.005):
    old=np.asarray(reference_depth,dtype=float);new=np.asarray(current_depth,dtype=float)
    excluded=np.zeros(old.shape,dtype=bool) if robot_excluded is None else np.asarray(robot_excluded,dtype=bool)
    if (old.ndim!=1 or not len(old) or new.shape!=old.shape or excluded.shape!=old.shape or
            not np.isfinite(threshold_m) or threshold_m<=0.):
        raise ValueError('Reposition verification requires corresponding observed depth samples')
    valid=np.isfinite(old)&np.isfinite(new)&(old>0.)&(new>0.)&~excluded
    fraction=float(valid.mean())
    eligible=int((~excluded).sum());count=int(valid.sum())
    quality=float(count/eligible) if eligible else 0.
    change=float(np.quantile(abs(old[valid]-new[valid]),.95)) if valid.any() else None
    return dict(changed=bool(count>=32 and quality>=.9 and change is not None and change>threshold_m),
        visible_fraction=fraction,depth_change_p95_m=change,threshold_m=threshold_m,
        valid_nonrobot_fraction=quality,valid_samples=count,eligible_nonrobot_samples=eligible,
        minimum_valid_samples=32,known_robot_occlusion_excluded_from_depth_quality=True,
        source='Fixed calibrated RGB-D pixels; measured-encoder robot exclusion; no object truth',
        scope='Observed geometry change only, not proof of a useful reorientation')


def push_target_collision_forecast(target,proposal,obstacles):
    direction=np.asarray(proposal['direction_robot'],dtype=float)
    distance=float(proposal['requested_object_shift_m'])
    if (direction.shape!=(3,) or not np.isfinite(direction).all() or
            not np.isclose(np.linalg.norm(direction),1.) or not np.isfinite(distance) or not 0.<distance<=.1):
        raise ValueError('Invalid bounded target translation forecast')
    travel=np.linspace(0.,distance,max(2,int(np.ceil(distance/.002))+1))
    centers=np.asarray(target['center'])+travel[:,None]*direction
    rotations=np.repeat(quat_wxyz_to_matrix(target['quaternion_wxyz'])[None],len(travel),axis=0)
    report=validate_box_escape(centers,rotations,target['dimensions'],
        [box for box in obstacles if box['name']!=target['name']],require_exit_clearance=False)
    return {**report,'scope':'Translation-only target OBB collision forecast; not a tipping prediction',
            'object_pose_used_for_collision_only':True}


def pad_push_geometry(angle=0.,side=1,*,distal_edge=False):
    if not np.isfinite(angle) or not 0.<=angle<=.725:
        raise ValueError('Pad pusher requires a valid measured hand angle')
    if side not in (-1,1):
        raise ValueError('Pad pusher side must select one actual distal pad')
    root=ET.parse(URDF).getroot();frames=link_poses(root,{DRIVE_JOINT:float(angle)})
    base=np.linalg.inv(frames['graspgen_base']);pads=[]
    for name in PAD_LINKS:
        collision=root.find(f'link[@name="{name}"]/collision')
        frame=base@frames[name]@origin_transform(collision.find('origin'))
        half=abs(frame[:3,:3])@(np.fromstring(collision.find('geometry/box').get('size'),sep=' ')/2)
        pads.append((name,frame[:3,3],half))
    name,center,half=max(pads,key=lambda row:side*row[1][0])
    # The outer side of one open distal finger pushes; the other jaw stays
    # behind it. Contact is below the visible top, with the palm above it.
    point=center+np.asarray([side*half[0],0.,half[2]*(1. if distal_edge else .5)])
    return dict(contact_point_grasp_m=point,
        pad_center_grasp_m=center,pad_half_extents_grasp_m=half,
        allowed_contact_links=([name.removesuffix('_pad'),name] if angle<.5 else
            [link for pad in PAD_LINKS for link in (pad.removesuffix('_pad'),pad)]),
        hand_angle_rad=float(angle),contact_axis='outer_face',pad_side=int(side),
        distal_edge_contact=bool(distal_edge),
        source='Unmodified URDF measured-angle pad box; outer-face pusher, not a grasp')


def open_pad_push_geometry():
    return pad_push_geometry()


def closed_tip_push_geometry(angle=.7):
    if not np.isfinite(angle) or not 0.<=angle<=.725:
        raise ValueError(f'Closed-tip geometry requires a measured valid hand angle: {angle}')
    root=ET.parse(URDF).getroot();frames=link_poses(root,{DRIVE_JOINT:float(angle)})
    base=np.linalg.inv(frames['graspgen_base']);pads=[]
    for name in PAD_LINKS:
        collision=root.find(f'link[@name="{name}"]/collision')
        frame=base@frames[name]@origin_transform(collision.find('origin'))
        half=abs(frame[:3,:3])@(np.fromstring(collision.find('geometry/box').get('size'),sep=' ')/2)
        pads.append((name,frame[:3,3],half))
    name,center,half=max(pads,key=lambda row:row[1][0])
    return dict(contact_point_grasp_m=center+[0.,0.,half[2]],pad_center_grasp_m=center,
        pad_half_extents_grasp_m=half,hand_angle_rad=float(angle),contact_axis='tip',
        allowed_contact_links=[link for pad in PAD_LINKS for link in (pad.removesuffix('_pad'),pad)],
        source='Unmodified URDF closed distal pad tip; horizontal pusher, not a grasp')


def spread_tip_drag_geometry(angle):
    """Two actual distal tips, centered rather than anchored to either jaw."""
    if not np.isfinite(angle) or not 0.<=angle<=.725:
        raise ValueError('Spread-tip geometry requires a valid measured hand angle')
    root=ET.parse(URDF).getroot();frames=link_poses(root,{DRIVE_JOINT:float(angle)})
    base=np.linalg.inv(frames['graspgen_base']);tips=[]
    for name in PAD_LINKS:
        collision=root.find(f'link[@name="{name}"]/collision')
        frame=base@frames[name]@origin_transform(collision.find('origin'))
        half=abs(frame[:3,:3])@(np.fromstring(collision.find('geometry/box').get('size'),sep=' ')/2)
        tips.append(frame[:3,3]+[0.,0.,half[2]])
    tips=np.asarray(tips)
    return dict(contact_point_grasp_m=tips.mean(axis=0),contact_points_grasp_m=tips,
        tip_span_m=float(np.linalg.norm(tips[0]-tips[1])),hand_angle_rad=float(angle),
        allowed_contact_links=[link for pad in PAD_LINKS for link in (pad.removesuffix('_pad'),pad)],
        source='Unmodified measured-angle URDF two distal pad tips; no attachment')


def pad_side_drag_geometry(angle=.7):
    """Use the exposed long Y-side of the unchanged closed rubber pads."""
    if not np.isfinite(angle) or not .65<=angle<=.725:
        raise ValueError('Long-side pad contact requires a measured closed hand')
    tips=spread_tip_drag_geometry(angle)
    half=np.asarray(pad_push_geometry(angle)['pad_half_extents_grasp_m'])
    centers=np.asarray(tips['contact_points_grasp_m'])-[0.,half[1],half[2]]
    patches=np.asarray([center+[0.,0.,offset] for center in centers for offset in (-.01,.01)])
    return dict(contact_point_grasp_m=centers.mean(0),contact_points_grasp_m=patches,
        contact_mode='pad-side',hand_angle_rad=float(angle),inboard_patch_distance_m=.015,
        allowed_contact_links=list(PAD_LINKS),pad_half_extents_grasp_m=half,
        contact_normal_grasp_m=[0.,-1.,0.],
        source='Unmodified URDF rubber pad long-side faces; metal and palm contact NOT exempt')


def loaded_tip_drag_geometry(angle=.7):
    if not np.isfinite(angle) or not .5<=angle<=.725:
        raise ValueError('Loaded two-tip contact requires a measured hand angle in [.5,.725]')
    result=spread_tip_drag_geometry(angle)
    return dict(result,contact_mode='loaded-tips',allowed_contact_links=list(PAD_LINKS),
        source='Unmodified URDF rubber tips; observed upper plane and bounded normal load')


def observed_push_proposals(points,up,hand_geometry,workspace_bounds,*,distance_m=.05,pitches_deg=(0.,),
        face_quantiles=(.5,),height_quantiles=(.85,),pre_distances_m=(.04,),directions_robot=None,
        contact_plane_point_robot=None,contact_height_m=None,face_rolls_deg=(0.,)):
    points=np.asarray(points,dtype=float);up=np.asarray(up,dtype=float)
    contact=np.asarray(hand_geometry['contact_point_grasp_m'],dtype=float)
    low=np.asarray(workspace_bounds['min'],dtype=float);high=np.asarray(workspace_bounds['max'],dtype=float)
    pitches=np.asarray(pitches_deg,dtype=float)
    rolls=np.asarray(face_rolls_deg,dtype=float)
    locations=np.asarray(face_quantiles,dtype=float)
    heights=np.asarray(height_quantiles,dtype=float)
    retreats=np.asarray(pre_distances_m,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<32 or up.shape!=(3,) or
            contact.shape!=(3,) or low.shape!=(3,) or high.shape!=(3,) or
            not all(np.isfinite(a).all() for a in (points,up,contact,low,high)) or
            np.linalg.norm(up)<1e-9 or np.any(low>=high) or
            not np.isfinite(distance_m) or not 0.<distance_m<=.10):
        raise ValueError('Push proposals need a finite observed cloud, frame, workspace and bounded stroke')
    if pitches.ndim!=1 or not len(pitches) or not np.isfinite(pitches).all() or np.max(abs(pitches))>60.:
        raise ValueError('Push pitch proposals must be finite and within60 degrees of downward')
    if rolls.ndim!=1 or not len(rolls) or not np.isfinite(rolls).all() or np.max(abs(rolls))>90.:
        raise ValueError('Push face rolls must be finite and within90 degrees')
    if (locations.ndim!=1 or not len(locations) or not np.isfinite(locations).all() or
            np.any(locations<0.) or np.any(locations>1.)):
        raise ValueError('Push contact locations must be observed face quantiles')
    if (heights.ndim!=1 or not len(heights) or not np.isfinite(heights).all() or
            np.any(heights<0.) or np.any(heights>1.)):
        raise ValueError('Push contact heights must be observed face quantiles')
    if (retreats.ndim!=1 or not len(retreats) or not np.isfinite(retreats).all() or
            np.any(retreats<.02) or np.any(retreats>.12)):
        raise ValueError('Push prepose distances must be finite bounded approach offsets')
    up=up/np.linalg.norm(up)
    if directions_robot is None:
        planar=points-np.outer(points@up,up)
        _,axes=np.linalg.eigh(np.cov(planar,rowvar=False))
        first=axes[:,-1]-up*np.dot(axes[:,-1],up)
        if np.linalg.norm(first)<1e-9:return []
        first/=np.linalg.norm(first);second=np.cross(up,first)
        directions=np.asarray([first,-first,second,-second])
    else:
        directions=np.asarray(directions_robot,dtype=float)
        if (directions.ndim!=2 or directions.shape[1]!=3 or not len(directions)
                or not np.isfinite(directions).all() or np.any(np.linalg.norm(directions,axis=1)<1e-9)):
            raise ValueError('Finite nonzero calibrated tangent directions required')
        directions=directions/np.linalg.norm(directions,axis=1)[:,None]
        if np.any(abs(directions@up)>1e-6):
            raise ValueError('Calibrated push direction must be tangent to the support')
    plane=None if contact_plane_point_robot is None else np.asarray(contact_plane_point_robot,dtype=float)
    if plane is not None and (plane.shape!=(3,) or not np.isfinite(plane).all()
            or contact_height_m is None or not np.isfinite(contact_height_m) or not .005<=contact_height_m<=.05):
        raise ValueError('Calibrated low contact requires a finite plane point and5-50mm height')
    if plane is None and contact_height_m is not None:
        raise ValueError('Contact height requires a calibrated plane point')
    rows=[]
    for direction in directions:
        if np.any(points+direction*distance_m<low) or np.any(points+direction*distance_m>high):
            continue
        depth=points@direction;near=float(np.quantile(depth,.02))
        band=points[depth<=near+.010]
        if len(band)<12:
            band=points[np.argsort(depth)[:min(32,len(points))]]
        tip=hand_geometry.get('contact_axis')=='tip'
        z=direction if tip else -up
        y=np.cross(z,up if tip else direction)
        side=1 if tip else hand_geometry.get('pad_side',1)
        if side not in (-1,1):
            raise ValueError('Invalid measured pad side')
        basis=np.column_stack([up if tip else side*direction,side*y,z])
        for location in locations:
            for height in heights:
                face=(direction*near+y*float(np.quantile(band@y,location))+
                    up*(float(np.quantile(band@up,height))-.010))
                if plane is not None:face+=up*(float((plane-face)@up)+float(contact_height_m))
                for pitch in pitches:
                    pitched=basis@Rotation.from_euler('y',pitch,degrees=True).as_matrix()
                    for roll in rolls:
                        # Rotate about the contact face normal, not an
                        # arbitrary grasp axis or a learned model prediction.
                        rotation=pitched@Rotation.from_euler('z' if tip else 'x',roll,degrees=True).as_matrix()
                        support=contact
                        if hand_geometry.get('distal_edge_contact',False):
                            down=rotation.T@(-up);forward=rotation.T@direction
                            down[abs(down)<1e-12]=0.;forward[abs(forward)<1e-12]=0.
                            signs=np.where(down!=0.,np.sign(down),np.sign(forward))
                            support=np.asarray(hand_geometry['pad_center_grasp_m'])+np.asarray(
                                hand_geometry['pad_half_extents_grasp_m'])*signs
                        elif pitch!=0.:
                            axis=rotation.T@direction
                            axis[abs(axis)<1e-12]=0.
                            support=np.asarray(hand_geometry['pad_center_grasp_m'])+np.asarray(
                                hand_geometry['pad_half_extents_grasp_m'])*np.sign(axis)
                        origin=face-rotation@support
                        for retreat in retreats:
                            rows.append(dict(direction_robot=direction,contact_point_robot_m=face,
                                contact_point_grasp_m=support,pitch_deg=float(pitch),face_roll_deg=float(roll),
                                face_quantile=float(location),height_quantile=float(height),pre_distance_m=float(retreat),
                                pre_position_robot_m=origin-direction*retreat,
                                start_position_robot_m=origin-direction*.02,
                                end_position_robot_m=origin+direction*distance_m,
                                quaternion_wxyz=matrix_to_quat_wxyz(rotation),stroke_m=distance_m+.02,
                                requested_object_shift_m=distance_m,
                                support_normal_robot=up,
                                hand_contact_axis='tip' if tip else 'outer_face',
                                distal_edge_contact=bool(hand_geometry.get('distal_edge_contact',False)),
                                calibrated_contact_height_m=None if plane is None else float(contact_height_m),
                                allowed_contact_links=list(hand_geometry['allowed_contact_links']),
                                source='Observed instance point cloud and calibrated workspace only',
                                physical_object_pose_used_for_proposal=False))
    return rows


def check_distal_target_contact(planner,joint_names,positions,target_name,allowed_contact_links):
    """Keep native limits/self/world checks; exempt only named tool/target pairs."""
    rows=np.atleast_2d(np.asarray(positions,dtype=float))
    if (rows.ndim!=2 or rows.shape[1]!=len(joint_names) or not len(rows) or
            not np.isfinite(rows).all() or not allowed_contact_links):
        raise ValueError('Invalid guarded contact path')
    with planner._motion_gen_lock:
        checker=planner.motion_gen.world_collision
        sizes,poses,enabled=[a[0].detach().cpu().numpy().copy() for a in checker._cube_tensor_list]
        names=list(checker._env_obbs_names[0])
        matches=[i for i,name in enumerate(names) if name==target_name]
        if len(matches)!=1 or not enabled[matches[0]]:
            return dict(passed=False,reason='missing_enabled_contact_target')
        index=matches[0];config=planner.motion_gen.kinematics.kinematics_config
        allowed={int(config.link_name_to_idx_map[name]) for name in allowed_contact_links}
        links=config.link_sphere_idx_map.detach().cpu().numpy()
        planner.set_obstacle_states([(target_name,False)])
        try:
            clear=np.asarray(planner.check_states(joint_names,rows),dtype=bool)
        finally:
            planner.set_obstacle_states([(target_name,bool(enabled[index]))])
        if not clear.all():
            return dict(passed=False,reason='other_world_self_or_joint_constraint',
                failed_sample_indices=np.flatnonzero(~clear).tolist())
        order=[joint_names.index(name) for name in planner.joint_names]
        state=planner.tensor_args.to_device(np.ascontiguousarray(rows[:,order]))
        spheres=planner.motion_gen.kinematics.get_state(state).get_link_spheres().detach().cpu().numpy()
        depths=obstacle_sphere_penetrations(spheres,poses[index],sizes[index])
        other=~np.isin(links,list(allowed))
        blocked=np.any(depths[:,other]>0.,axis=1)
        return dict(passed=not bool(np.any(blocked)),
            reason='checked_distal_target_contact' if not np.any(blocked) else 'non_distal_target_collision',
            target=target_name,allowed_contact_links=list(allowed_contact_links),
            other_world_self_and_joint_checked=True,non_distal_target_checked=True,
            failed_sample_indices=np.flatnonzero(blocked).tolist(),samples=len(rows),
            scope='Intentional distal-target contact only; native sphere buffer unchanged')


def execute_guarded_push(task,plan,target,allowed_contact_links,*,contact_joint_speed_limit_rad_s=.15,
        live_support_guard=None,contact_acquisition_force_n=None,hold_final_target=False,
        normal_force_normal_robot=None,unfiltered_force_guard=False,normal_force_aggregation='maximum',
        normal_contact_pivot_robot_m=None,normal_tip_span_robot_m=None,stop_after_two_tip_acquisition=False,
        stop_on_two_tip_loss=False,normal_force_target_n=3.,captured_contact_wrench_robot=None,
        reserve_gravity_effort=False):
    """Low-speed, force-guarded contact; no actor state writes or attachments."""
    import torch
    from .piper_asset import PIPER_ARM_JOINT_NAMES
    from .grasp_execution import write_json
    from .grasp_runtime_signals import raise_pending_interrupt

    if task.attached is not None or not plan.success:
        raise ValueError('A guarded push requires a checked path and an unloaded hand')
    if captured_contact_wrench_robot is not None and (
            normal_force_normal_robot is None or not getattr(task.args,'pusher_gravity_feedforward',False)):
        raise ValueError('Captured contact-load compensation requires normal control and model gravity feedforward')
    if reserve_gravity_effort and not getattr(task.args,'pusher_gravity_feedforward',False):
        raise ValueError('Shared gravity/PD budget requires gravity feedforward')
    if (stop_after_two_tip_acquisition or stop_on_two_tip_loss) and (
            normal_force_normal_robot is None or normal_contact_pivot_robot_m is None):
        raise ValueError('Acquisition-only execution requires force leveling about a contact pivot')
    if (not np.isfinite(contact_joint_speed_limit_rad_s) or
            not 0.<contact_joint_speed_limit_rad_s<=.15):
        raise ValueError('Guarded contact speed must be positive and no faster than original0.15rad/s')
    if contact_acquisition_force_n is not None and (
            not np.isfinite(contact_acquisition_force_n) or not 0.<contact_acquisition_force_n<30.):
        raise ValueError('Contact acquisition threshold must lie strictly below the unchanged30N guard')
    parameters=task.timing_parameters()
    previous_drive_limits=None;previous_effort_target=None;drive_limits_changed=False;feedforward_limits=None
    shared_budget=bool(captured_contact_wrench_robot is not None or reserve_gravity_effort)
    if shared_budget:
        previous_drive_limits=task.robot.data.joint_effort_limits[:,task.arm_ids].clone()
        previous_effort_target=task.robot.data.joint_effort_target[:,task.arm_ids].clone()
        feedforward_limits=np.minimum(np.asarray(parameters['effort_limits_nm'],dtype=float),
            previous_drive_limits[0].cpu().numpy())
    if normal_force_normal_robot is not None:
        from .grasp_normal_admittance import normal_velocity_budgets
        nominal_limits,command_limits=normal_velocity_budgets(parameters['velocity_limits_rad_s'],
            contact_joint_speed_limit_rad_s)
    else:
        command_limits=np.minimum(parameters['velocity_limits_rad_s'],contact_joint_speed_limit_rad_s)
        nominal_limits=command_limits
    parameters['velocity_limits_rad_s']=nominal_limits.tolist()
    if stop_after_two_tip_acquisition:
        from .grasp_normal_admittance import StationaryContactReference
        curve=StationaryContactReference(plan.positions[0])
        rows=task.dynamics.static_reports([curve.joints],plan.joint_names,parameters)
        if len(rows)!=1 or rows[0].get('passed') is not True:
            raise RuntimeError('Stationary contact reference exceeds unchanged unloaded gravity budget')
        timing=dict(duration_s=4.,stationary_contact_reference=True,static_report=rows[0],
            corrected_feedback_dynamics_certified=False,source='Unloaded model static hold; not a timed motion path')
    else:curve,timing=task.dynamics.compute(plan.positions,plan.joint_names,parameters)
    samples=(curve.collision_samples(maximum_joint_step_rad=.005) if live_support_guard is not None
        else curve.collision_samples())
    proof=check_distal_target_contact(task.planner,plan.joint_names,samples,target['name'],allowed_contact_links)
    write_json(task.cycle_dir/'push_collision_proof.json',proof)
    write_json(task.cycle_dir/'push_timing.json',timing)
    if not proof['passed']:
        return dict(executed=False,reason='retimed_push_collision',collision_proof=proof)
    dt=task.args.physics_dt;duration=float(curve.times[-1]);trace=[];contact=False
    normal_control=None;normal_trace=[];normal_report=None;lost_contact_s=0.;normal_inputs=[];normal_executed=[]
    contact_geometry=[]
    load_trace=[];load_executed=[];load_report=None
    tip_acquisition=None;tip_retention=None;source_t=0.;finger_body_names=None
    whole_hand_guard=bool(unfiltered_force_guard or normal_force_normal_robot is not None)
    if whole_hand_guard:
        initial_forces=task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy()
        if initial_forces.shape!=(2,3) or not np.isfinite(initial_forces).all():
            raise ValueError('Expected finite unfiltered contact resultants for both fingers')
    if normal_force_normal_robot is not None:
        from .grasp_normal_admittance import NormalAdmittance
        normal_control=NormalAdmittance(curve.sample(0.)[0],normal_force_normal_robot,
            command_limits,parameters.get('joint_acceleration_limits_rad_s2'),
            force_aggregation=normal_force_aggregation,contact_pivot=normal_contact_pivot_robot_m,
            tip_span=normal_tip_span_robot_m,target_force_n=normal_force_target_n)
        if normal_contact_pivot_robot_m is not None:
            from .grasp_normal_admittance import TwoTipContactAcquisition,left_right_finger_forces
            finger_body_names=task.scene['finger_contacts'].body_names
            left_right_finger_forces(initial_forces,finger_body_names)
            tip_acquisition=TwoTipContactAcquisition(normal_force_target_n,normal_force_aggregation)
            if stop_on_two_tip_loss:
                from .grasp_normal_admittance import TwoTipContactRetention
                tip_retention=TwoTipContactRetention()
        normal_times=(np.asarray([0.,duration]) if stop_after_two_tip_acquisition else
            np.r_[np.arange(0.,duration,.01),duration])
        normal_states=np.asarray([curve.sample(float(t))[0] for t in normal_times])
        normal_kinematics=task.dynamics.tool_kinematics(normal_states,plan.joint_names,parameters)
        normal_jacobians=normal_kinematics['jacobians_base']
        force_rotation=np.asarray(task.frame()[:3,:3])
        write_json(task.cycle_dir/'normal_following_settings.json',dict(normal_control.settings(),
            nominal_velocity_limits_rad_s=nominal_limits.tolist(),
            nominal_velocity_budget_fraction=2./3.))
    gravity=None
    if getattr(task.args,'pusher_gravity_feedforward',False):
        from .grasp_arm_feedforward import GravityFeedforward
        gravity=GravityFeedforward(task.dynamics,curve,plan.joint_names,parameters)
    reason='completed';force_limit_n=30.;live_proof=proof;support_proof=None;contact_samples=0
    last_command=None
    try:
        maximum_duration=duration+(4. if tip_acquisition is not None else 0.)
        for index,t in enumerate(np.arange(dt,maximum_duration+dt,dt)):
            raise_pending_interrupt()
            if tip_acquisition is None or tip_acquisition.ready:
                source_t=min(source_t+dt,duration)
            q,v,_=curve.sample(source_t)
            if normal_control is not None:
                source_forces=task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy().copy()
                if finger_body_names is not None:
                    source_forces=left_right_finger_forces(source_forces,finger_body_names)
                segment=int(np.clip(np.searchsorted(normal_times,source_t,side='right')-1,
                    0,len(normal_times)-2))
                blend=(source_t-normal_times[segment])/(normal_times[segment+1]-normal_times[segment])
                jacobian=(1.-blend)*normal_jacobians[segment]+blend*normal_jacobians[segment+1]
                q,v,normal_report=normal_control.step(q,jacobian,source_forces@force_rotation,dt)
                if normal_report['stop_reason']:
                    reason=normal_report['stop_reason'];break
                if tip_acquisition is not None and not tip_acquisition.ready:
                    stop=tip_acquisition.update(normal_report['per_finger_normal_force_n'],dt)
                    if stop:reason=stop;break
                normal_trace.append([t]+[normal_report[key] for key in (
                    'normal_offset_m','normal_force_n','filtered_normal_force_n',
                    'maximum_command_velocity_rad_s','maximum_command_acceleration_rad_s2',
                    'tangential_reference_error_m','angular_reference_error_rad','maximum_joint_reference_error_rad',
                    'tilt_offset_rad')])
                normal_inputs.append(source_forces)
                normal_executed.append(False)
            last_command=q.copy()
            synchronize=index%max(1,round(.01/dt))==0
            if synchronize:
                # Truth poses synchronize collision obstacles only. They do
                # not generate the pusher point, direction or target stroke.
                task.planner.update_obstacle_poses(task.collision_boxes(task.boxes()))
                task.hand.set_angle(float(task.robot.data.joint_pos[0,task.drive_ids[0]]))
            if synchronize or normal_control is not None:
                ahead=(normal_control.q if normal_control is not None else curve.sample(min(float(t)+.01,duration))[0])
                live_proof=check_distal_target_contact(task.planner,plan.joint_names,
                    np.vstack([task.q(),q,ahead]),target['name'],allowed_contact_links)
                if not live_proof['passed']:
                    reason='live_collision_guard';break
                if live_support_guard is not None and synchronize:
                    support_proof=live_support_guard()
                    if not support_proof['passed']:
                        reason='live_support_guard';break
            effort=None
            if gravity is not None:
                effort=gravity.sample(source_t)
            if shared_budget:
                from .grasp_contact_feedforward import compensated_feedforward
                wrench=(captured_contact_wrench_robot if captured_contact_wrench_robot is not None else np.zeros(6))
                budget_jacobian=(jacobian if normal_control is not None else np.zeros((6,len(q))))
                load_report=compensated_feedforward(effort,budget_jacobian,wrench,
                    feedforward_limits)
                if not load_report['feasible']:
                    reason='captured_contact_load_effort_budget';break
                load_trace.append(np.r_[t,effort,load_report['external_contact_torque_nm'],load_report['effort_nm']])
                load_executed.append(False);effort=load_report['effort_nm']
                task.robot.write_joint_effort_limit_to_sim(torch.tensor(
                    load_report['native_drive_reserve_nm'][None],dtype=torch.float32),joint_ids=task.arm_ids)
                drive_limits_changed=True
            task.robot.set_joint_position_target(torch.tensor(q[None],dtype=torch.float32),joint_ids=task.arm_ids)
            task.robot.set_joint_velocity_target(torch.tensor(v[None],dtype=torch.float32),joint_ids=task.arm_ids)
            if effort is not None:
                task.robot.set_joint_effort_target(torch.tensor(effort[None],dtype=torch.float32),joint_ids=task.arm_ids)
            task.update_hand_force_limit();task.conveyor.before_step()
            task.scene.write_data_to_sim()
            task.sim.step(render=(not getattr(task.args,'headless',True) and
                task.sim.current_time_step_index%max(1,round(.02/dt))==0))
            task.scene.update(dt);task.after_physics_step()
            if normal_control is not None:normal_executed[-1]=True
            if load_executed:load_executed[-1]=True
            forces=np.asarray([task.scene[f'{side}_parcel_contacts'].data.force_matrix_w[
                0,0,target['index']].cpu().numpy() for side in ('left','right')])
            actual=task.q();trace.append(np.r_[t,q,v,actual,forces.ravel()])
            if not np.isfinite(forces).all() or not np.isfinite(actual).all():
                reason='nonfinite_contact_or_joint_state';break
            maximum_force=float(np.linalg.norm(forces,axis=1).max())
            contact|=maximum_force>.1
            if (normal_control is not None and getattr(task.args,'contact_wrench_audit',False) and
                    (index%max(1,round(.01/dt))==0 or maximum_force>10.)):
                from .grasp_asset import physical_pad_collision_boxes
                frames,half=physical_pad_collision_boxes(task.robot)
                contact_geometry.append(dict(time_s=float(t),
                    hand_joint_positions_rad=task.robot.data.joint_pos[0,task.hand_ids].cpu().numpy().copy(),
                    target_pose_world_m=np.r_[task.parcels.data.object_link_pos_w[0,target['index']].cpu().numpy(),
                        task.parcels.data.object_link_quat_w[0,target['index']].cpu().numpy()],
                    contact_positions_world_m=np.asarray([task.scene[f'{side}_parcel_contacts'].data.contact_pos_w[
                        0,0,target['index']].cpu().numpy().copy() for side in ('left','right')]),
                    pad_collision_frames_world=frames,pad_half_extents_m=half,
                    finger_normal_forces_world_n=forces.copy(),
                    finger_friction_forces_world_n=np.asarray([
                        task.scene[f'{side}_parcel_contacts'].data.friction_forces_w[
                            0,0,target['index']].cpu().numpy().copy() for side in ('left','right')])))
            if whole_hand_guard:
                unfiltered=task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy()
                if unfiltered.shape!=(2,3) or not np.isfinite(unfiltered).all():
                    reason='nonfinite_contact_or_joint_state';break
                maximum_force=max(maximum_force,float(np.linalg.norm(unfiltered,axis=1).max()))
            if maximum_force>force_limit_n:
                reason='contact_force_guard';break
            if normal_control is not None:
                lost_contact_s=lost_contact_s+dt if maximum_force<.1 else 0.
                if lost_contact_s>=.1:
                    reason='normal_contact_lost';break
            if np.max(abs(actual-q))>.08:
                reason='tracking_guard';break
            if contact_acquisition_force_n is not None:
                contact_samples=contact_samples+1 if maximum_force>=contact_acquisition_force_n else 0
                if contact_samples>=3:
                    reason='contact_acquired';break
            if stop_after_two_tip_acquisition and tip_acquisition.ready:
                current=left_right_finger_forces(
                    task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy(),finger_body_names)
                loads=np.abs((current@force_rotation)@normal_control.normal)
                if tip_acquisition.loads_ready(loads):
                    reason='two_tip_contact_acquired';break
                tip_acquisition.ready=False;tip_acquisition.stable=0.
            if tip_retention is not None and tip_acquisition.ready:
                current=left_right_finger_forces(
                    task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy(),finger_body_names)
                if tip_retention.update(np.abs((current@force_rotation)@normal_control.normal),dt):
                    reason='two_tip_contact_lost';break
            if source_t>=duration:break
    finally:
        if drive_limits_changed:
            task.robot.set_joint_effort_target(previous_effort_target,joint_ids=task.arm_ids)
            task.robot.write_joint_effort_limit_to_sim(previous_drive_limits,joint_ids=task.arm_ids)
        completely_unloaded=bool(tip_retention is not None and tip_retention.both_unloaded)
        preserve_target=bool(hold_final_target and reason in (
            'completed','contact_acquired','two_tip_contact_acquired','two_tip_contact_lost') and not completely_unloaded)
        if np.isfinite(task.q()).all():
            if preserve_target:
                task.hold_arm_target()
            else:task.stop_arm()
        else:
            task.robot.set_joint_velocity_target(torch.zeros((1,len(task.arm_ids))),joint_ids=task.arm_ids)
        np.savez(task.cycle_dir/'push_trace.npz',trace=np.asarray(trace),source=plan.positions)
        if normal_control is not None:
            np.savez(task.cycle_dir/'normal_following_trace.npz',trace=np.asarray(normal_trace),
                input_finger_forces_world_n=np.asarray(normal_inputs),
                command_executed=np.asarray(normal_executed,dtype=bool),
                columns=np.asarray(['time_s','normal_offset_m','normal_force_n','filtered_normal_force_n',
                    'command_peak_velocity_rad_s','command_peak_acceleration_rad_s2','tangential_error_m',
                    'angular_error_rad','joint_reference_error_rad','intentional_tilt_rad']))
        if contact_geometry:
            np.savez(task.cycle_dir/'normal_contact_geometry.npz',
                **{key:np.asarray([row[key] for row in contact_geometry]) for key in contact_geometry[0]},
                used_for_control_or_acceptance=False,
                scope='Measured native geometry for root-cause audit only; target truth never feeds the controller')
        if load_trace:
            np.savez(task.cycle_dir/'captured_contact_feedforward.npz',trace=np.asarray(load_trace),
                command_executed=np.asarray(load_executed),
                captured_wrench_robot=(np.zeros(6) if captured_contact_wrench_robot is None else captured_contact_wrench_robot),
                measured_contact_wrench_used=captured_contact_wrench_robot is not None,
                columns=np.asarray(['time_s']+[f'{kind}_j{i}_nm' for kind in
                    ('gravity','external_contact','command_feedforward') for i in range(1,len(task.arm_ids)+1)]))
    if (reason=='completed' and normal_control is not None and normal_report is not None
            and normal_report['maximum_joint_reference_error_rad']>.001):
        reason='normal_reference_incomplete'
    report=dict(executed=bool(trace),reason=reason,observed_target_contact=bool(contact),
        pusher_gravity_feedforward=gravity is not None,
        elapsed_sim_s=float(trace[-1][0]) if trace else 0.,planned_sim_s=duration,
        contact_joint_speed_limit_rad_s=float(contact_joint_speed_limit_rad_s),contact_force_guard_n=force_limit_n,
        contact_acquisition_force_n=contact_acquisition_force_n,continuous_contact_samples=contact_samples,
        two_tip_acquisition=None if tip_acquisition is None else tip_acquisition.report(),
        two_tip_retention=None if tip_retention is None else tip_retention.report(),
        source_path_progress_s=source_t,
        captured_contact_load_feedforward=captured_contact_wrench_robot is not None,
        gravity_feedforward_shares_drive_budget=shared_budget,
        captured_contact_wrench_robot=captured_contact_wrench_robot,contact_load_final=load_report,
        contact_feedforward_shared_effort_budget=(
            'Native drive reserve = physical limit - abs(feedforward); restored after segment' if
            shared_budget else None),
        final_command_joints_rad=last_command,
        final_target_preserved=preserve_target,
        measured_hold_after_complete_contact_loss=completely_unloaded,
        acquisition_only=bool(stop_after_two_tip_acquisition),
        limits_scope='Task-specific guarded contact settings, not manufacturer maxima',
        free_motion_robot_limits_unchanged=True,live_collision_proof=live_proof,
        live_support_proof=support_proof,
        physical_attachment_used=False,runtime_actor_pose_override=False,
        external_contact_load_torque_feasibility_certified=False,
        normal_force_following=normal_control is not None,normal_following_final=normal_report,
        contact_guard_includes_all_finger_contacts=whole_hand_guard,
        normal_feedback_source=('Unfiltered finger contact normal resultants; no object labels' if normal_control is not None else None),
        nominal_timing_certifies_corrected_path=False if normal_control is not None else None,
        nominal_velocity_limits_rad_s=nominal_limits.tolist(),
        corrected_commands_collision_checked_each_tick=normal_control is not None,
        source='Free-hand dynamics timing, physical actuator limits and measured contact guard')
    write_json(task.cycle_dir/'push_execution.json',report)
    if reason in ('nonfinite_contact_or_joint_state','tracking_guard'):
        raise RuntimeError(f'Guarded push stopped on unsafe state: {reason}')
    return report
