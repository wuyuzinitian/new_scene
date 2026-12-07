"""Real, force-guarded top dragging toward a supported chute edge."""
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import quat_wxyz_to_matrix
from .curobo_planner import PlannedTrajectory
from .dynamics_client import source_cubic_collision_samples
from .grasp_edge_access import (observed_top_drag_proposals,edge_support_screen,
    calibrated_edge_frame,EDGE_STOP_OVERHANG_M)
from .grasp_reposition import (closed_tip_push_geometry,push_collision_state,
    push_target_collision_forecast,check_distal_target_contact,execute_guarded_push,spread_tip_drag_geometry)
from .grasp_reposition import pad_side_drag_geometry,loaded_tip_drag_geometry
from .piper_asset import PIPER_ARM_JOINT_NAMES


def live_edge_guard(task,target,support,up,direction,initial_rotation,*,during_motion=True,
        orientation_policy='full-rotation'):
    if orientation_policy not in ('full-rotation','supported-yaw'):
        raise ValueError('Unknown edge motion orientation policy')
    boxes=task.boxes();current=next(box for box in boxes if box['index']==target['index'])
    proxy,_=push_collision_state(current,task.collision_boxes(boxes))
    report=edge_support_screen(proxy,support,up,direction,0.,
        allow_end_overhang=orientation_policy=='supported-yaw')
    current_rotation=quat_wxyz_to_matrix(proxy['quaternion_wxyz'])
    relative=current_rotation@initial_rotation.T
    angle=float(Rotation.from_matrix(relative).magnitude())
    normal=quat_wxyz_to_matrix(support['quaternion_wxyz'])[:,2]
    tilt=float(np.arccos(np.clip(normal@relative@normal,-1.,1.)))
    quaternion=Rotation.from_matrix(relative).as_quat()
    if quaternion[3]<0.:quaternion=-quaternion
    twist=float(2*np.arctan2(quaternion[:3]@normal,quaternion[3]))
    report.update(rotation_from_initial_rad=angle,maximum_rotation_rad=float(np.deg2rad(5.)),
        tilt_from_initial_rad=tilt,twist_about_support_normal_rad=twist,
        orientation_policy=orientation_policy,maximum_tilt_rad=float(np.deg2rad(5.)),
        initial_collision_rotation=initial_rotation,current_collision_rotation=current_rotation,
        object_truth_used_only_for_collision_and_guard=True,during_commanded_motion=bool(during_motion),
        motion_stop_overhang_m=EDGE_STOP_OVERHANG_M)
    orientation_valid=(tilt if orientation_policy=='supported-yaw' else angle)<=np.deg2rad(5.)
    report['passed']=bool(report['passed'] and (not during_motion or (
        orientation_valid and report['maximum_overhang_m']<EDGE_STOP_OVERHANG_M)))
    return report


def actual_mesh_edge_exposure(task,index,support,up):
    """Post-action simulation success metric; NEVER a proposal or perception input."""
    import trimesh
    asset=task.assets[index]
    vertices=np.asarray(trimesh.load_mesh(asset.obj_path).vertices)*.001*np.asarray(asset.dimension_scale)
    vertices-=asset.mesh_center_m
    if not np.allclose(np.ptp(vertices,axis=0),asset.dimensions_m,atol=1e-6,rtol=0.):
        raise ValueError('Success metric mesh differs from the physical asset')
    box=next(row for row in task.boxes() if row['index']==index)
    actual=vertices@quat_wxyz_to_matrix(box['quaternion_wxyz']).T+np.asarray(box['center'])
    edge=calibrated_edge_frame(support,up)
    return dict(index=index,actual_source_mesh_overhang_m=float((actual@edge['outward']).max()-edge['edge_projection']),
        source='Actual mesh/pose post-action simulation success metric only; never action generation or GraspGen input')


def execute_top_drag_phase(task,label,plan,target,links,**kwargs):
    directory=task.cycle_dir
    task.cycle_dir=directory/label;task.cycle_dir.mkdir(parents=True,exist_ok=True)
    try:
        return execute_guarded_push(task,plan,target,links,**kwargs)
    finally:
        task.cycle_dir=directory


def measured_tip_reference(task):
    measured=task.q()
    position,quaternion=task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,measured)
    rotation=quat_wxyz_to_matrix(quaternion)
    angle=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
    geometry=spread_tip_drag_geometry(angle)
    points=np.asarray(geometry['contact_points_grasp_m'])
    feedback=dict(normal_force_normal_robot=-rotation[:,2],
        normal_contact_pivot_robot_m=rotation@geometry['contact_point_grasp_m'],
        normal_tip_span_robot_m=rotation@(points[0]-points[1]))
    return dict(joints=measured,position=np.asarray(position),quaternion=quaternion,hand_angle=angle,
        center=np.asarray(position)+feedback['normal_contact_pivot_robot_m'],feedback=feedback)


def rebase_two_tip_drag(task,proposal,target,acquisition,*,goal_contact_center=None):
    """Reset the local reference from encoders, never from target object truth."""
    from .grasp_execution import write_json
    if (acquisition.get('reason')!='two_tip_contact_acquired' or
            not acquisition.get('two_tip_acquisition',{}).get('ready') or
            acquisition.get('source_path_progress_s')!=0. or not acquisition.get('final_target_preserved')):
        raise ValueError('Rebasing requires verified stationary two-tip acquisition and a held endpoint')
    state=measured_tip_reference(task)
    measured=state['joints'];position=state['position'];quaternion=state['quaternion'];feedback=state['feedback']
    direction=np.asarray(proposal['direction_robot'])
    distance=(proposal['requested_object_shift_m'] if goal_contact_center is None else
        float((np.asarray(goal_contact_center)-state['center'])@direction))
    if not np.isfinite(distance) or not .002<=distance<=min(.1,proposal['requested_object_shift_m']+.005):
        raise ValueError('Remaining contact stroke must stay within the original observed bounded goal')
    end=position+direction*distance;attempts=[]
    task.sync_world();task.planner.enable_obstacle(target['name'],False)
    try:
        distances=sorted({distance,distance*.5,min(distance,.02),min(distance,.01)},reverse=True)
        for selected in distances:
            if selected<.002:continue
            end=position+direction*selected
            plan=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,measured,end,quaternion,
                minimum_duration_s=.02,maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
            attempts.append(dict(distance_m=selected,status=str(plan.status)))
            if plan.success:break
    finally:task.planner.enable_obstacle(target['name'],True)
    write_json(task.cycle_dir/'two_tip_drag_rebase.json',dict(
        measured_joints_rad=measured,previous_command_joints_rad=acquisition['final_command_joints_rad'],
        measured_tcp_position_robot_m=position,measured_tcp_quaternion_wxyz=quaternion,
        measured_hand_angle_rad=state['hand_angle'],end_position_robot_m=end,feedback=feedback,
        remaining_stroke_m=distance,attempts=attempts,fixed_contact_center_goal_robot_m=goal_contact_center,
        source_status=str(plan.status),new_feedback_offsets_zero=True,
        source='Measured robot encoders/TCP and original observed stroke; object truth only synchronizes collisions',
        physical_attachment_used=False,runtime_actor_pose_override=False))
    return plan,np.asarray(position),feedback


def execute_leveled_contact_drag(task,proposal,target,guard,event):
    """Reacquire, rebase and resume a bounded observed stroke after tip loss."""
    from .grasp_progress import report_progress
    root=task.cycle_dir;cycles=[];goal=None;first_center=None;travel=0.;no_progress=0
    last=dict(executed=False,reason='two_tip_recontact_budget_exhausted',observed_target_contact=False)
    aggregation=getattr(task.args,'top_drag_force_aggregation','maximum')
    loaded_tips=proposal.get('contact_mode')=='loaded-tips'
    force_target=(float(event['normal_target_n']) if loaded_tips else
        getattr(task.args,'top_drag_normal_target_n',3.))
    direction=np.asarray(proposal['direction_robot'])
    try:
        for index in range(8):
            task.cycle_dir=root/f'contact_{index:02d}';task.cycle_dir.mkdir(parents=True,exist_ok=True)
            state=measured_tip_reference(task)
            row=dict(cycle=index,measured_start_joints_rad=state['joints']);cycles.append(row)
            angle=float(np.arccos(np.clip(state['feedback']['normal_force_normal_robot']@
                np.asarray(proposal['contact_normal_robot']),-1.,1.)))
            row['surface_reference_change_rad']=angle
            if angle>np.deg2rad(5.):
                last=dict(last,reason='two_tip_surface_reference_changed');break
            report_progress(task,'two_tip_acquiring_contact',contact_cycle=index)
            hold=PlannedTrajectory(True,'MEASURED_STATIONARY_CONTACT_REFERENCE',PIPER_ARM_JOINT_NAMES,
                positions=np.vstack([state['joints'],state['joints']]))
            level_load={}
            if loaded_tips and getattr(task.args,'top_drag_contact_load_feedforward',False):
                from .grasp_contact_feedforward import capture_contact_load
                row['level_captured_load']=capture_contact_load(task,state,allow_unloaded=True)
                if not row['level_captured_load'].get('measured_unloaded',False):
                    level_load['captured_contact_wrench_robot']=row['level_captured_load']['wrench_robot']
            level=execute_top_drag_phase(task,'level',hold,target,proposal['allowed_contact_links'],
                contact_joint_speed_limit_rad_s=.03,live_support_guard=guard,hold_final_target=True,
                stop_after_two_tip_acquisition=True,normal_force_aggregation=aggregation,
                normal_force_target_n=force_target,reserve_gravity_effort=loaded_tips,
                **state['feedback'],**level_load)
            row['level']=level;last=level
            if level['reason']!='two_tip_contact_acquired':break
            report_progress(task,'two_tip_contact_ready',contact_cycle=index,elapsed_sim_s=level.get('elapsed_sim_s'))
            state=measured_tip_reference(task)
            if goal is None:
                first_center=state['center'];goal=first_center+direction*proposal['requested_object_shift_m']
            remaining=float((goal-state['center'])@direction)
            row['remaining_stroke_m']=remaining
            if remaining<=.002:
                last=dict(level,reason='observed_contact_stroke_completed');break
            drag,start,feedback=rebase_two_tip_drag(task,proposal,target,level,goal_contact_center=goal)
            row['rebased_drag_status']=str(drag.status)
            if not drag.success:
                last=dict(executed=False,reason='two_tip_rebased_drag_source_failed',source_status=str(drag.status),
                    observed_target_contact=level['observed_target_contact']);break
            load={}
            if getattr(task.args,'top_drag_contact_load_feedforward',False):
                from .grasp_contact_feedforward import capture_contact_load
                row['captured_contact_load']=capture_contact_load(task,state)
                load['captured_contact_wrench_robot']=row['captured_contact_load']['wrench_robot']
            before=state['center']
            last=execute_top_drag_phase(task,'drag',drag,target,proposal['allowed_contact_links'],
                contact_joint_speed_limit_rad_s=.03,live_support_guard=guard,hold_final_target=True,
                stop_on_two_tip_loss=True,normal_force_aggregation=aggregation,
                normal_force_target_n=force_target,reserve_gravity_effort=loaded_tips,**feedback,**load)
            row['drag']=last
            report_progress(task,'two_tip_drag_stopped',contact_cycle=index,reason=last['reason'],
                source_progress_s=last.get('source_path_progress_s'))
            after=measured_tip_reference(task)['center']
            progress=float((after-before)@direction);travel=float((after-first_center)@direction)
            row.update(contact_center_progress_m=progress,total_contact_center_progress_m=travel)
            if last['reason']=='completed' and float((goal-after)@direction)<=.002:break
            if last['reason'] not in ('completed','two_tip_contact_lost'):break
            no_progress=no_progress+1 if progress<.0005 else 0
            if no_progress>=3:
                last=dict(last,reason='two_tip_recontact_no_progress');break
        else:last=dict(last,reason='two_tip_recontact_budget_exhausted')
    except BaseException as error:
        last=dict(last,reason='two_tip_contact_exception',error=str(error),error_type=type(error).__name__)
        raise
    finally:
        task.cycle_dir=root
        event.update(contact_cycles=cycles,execution=last,outward_tool_travel_m=travel,
            contact_center_goal_robot_m=goal,
            stroke_progress_source='Robot encoders and measured tool geometry, not object truth')


def observed_edge_motion_verified(event):
    return bool(event.get('observed_change',{}).get('changed') and
        event.get('outward_tool_travel_m',0.)>=.005 and event.get('final_support',{}).get('passed'))


def edge_retry_after_stroke(event):
    if not observed_edge_motion_verified(event):return False
    if event.get('contact_mode') in ('pad-side','loaded-tips'):
        return not event.get('proposal',{}).get('edge_access',{}).get('partial_observed_stroke',True)
    return True


def edge_reposition_outcome(event):
    supported=bool(event.get('final_support',{}).get('passed'))
    changed=observed_edge_motion_verified(event)
    exposed=bool(changed and event.get('edge_exposure_success_metric',{}).get('actual_source_mesh_overhang_m',-np.inf)>=.015)
    contact=bool(event.get('execution',{}).get('observed_target_contact') or
        event.get('press_execution',{}).get('observed_target_contact'))
    # Contact can move/rotate a carton while the arm occludes depth verification.
    # Refresh conservatively; reserve success for positive exposure evidence.
    refresh=bool(supported and (contact or event.get('observed_change',{}).get('changed')))
    return dict(requires_fresh_rgbd=refresh,edge_exposure_verified=exposed)


def refresh_deferred_edge_observations(task,index,*,target_index=None):
    """Diagnostic rounds reuse normal fresh perception, never old contact clouds."""
    task.reposition_observations={}
    task.cycle_dir=task.out/f'cycle_{index:03d}'
    task.cycle_dir.mkdir(parents=True,exist_ok=True)
    choice=task.acquire_choice(index,0)
    if choice is not None and target_index is not None and choice['target']['index']!=target_index:
        raise RuntimeError('Edge fixture selected a different parcel')
    if target_index is not None:
        task.reposition_observations={key:value for key,value in task.reposition_observations.items()
            if key==target_index}
    return dict(cached_observed_parcels=sorted(task.reposition_observations),direct_choice=choice)


def try_observed_top_drag(task):
    from .grasp_execution import write_json
    from .scene2_conveyor import scene2_static_cuboids_robot

    source_dir=task.cycle_dir;up=task.frame()[:3,:3].T@np.array([0.,0.,1.])
    static=scene2_static_cuboids_robot();support=next(box for box in static if box['name']=='feed_slope')
    records=[]
    mode=getattr(task.args,'edge_contact_mode','tips')
    pad_side=mode=='pad-side';loaded_tips=mode=='loaded-tips';guarded_surface=pad_side or loaded_tips
    angle=float(getattr(task.args,'top_drag_hand_angle_rad',.7))
    geometry=(pad_side_drag_geometry if pad_side else loaded_tip_drag_geometry if loaded_tips else
        spread_tip_drag_geometry if angle<.65 else closed_tip_push_geometry)
    goals=(.025,.015,.010) if guarded_surface else (.015,.010) if angle<.65 else (.015,)
    requests=[(goal,None) for goal in goals]+(
        [(goal,.05) for goal in goals] if guarded_surface else [(.015,.02),(.015,.01)] if angle<.65 else [])
    force_following=bool(guarded_surface or getattr(task.args,'top_drag_normal_force_following',False))
    force_leveling=bool(getattr(task.args,'top_drag_force_leveling',False))
    force_target=(float(getattr(task.args,'edge_pad_normal_force_n',8.)) if guarded_surface else
        float(getattr(task.args,'top_drag_normal_target_n',3.)))
    orientation_policy=('supported-yaw' if guarded_surface or (getattr(task.args,'top_drag_supported_yaw',False)
        and angle<.65) else 'full-rotation')
    try:
        for observation in task.reposition_observations.values():
            index=observation['target']['index']
            if index in task.finished or task.reposition_counts.get(index,0)>=4:continue
            # The request decides the goal from visible geometry before any
            # object truth is consulted for collision/support acceptance.
            proposals=[proposal for goal,cap in requests for proposal in observed_top_drag_proposals(observation['points'],support,
                observation['workspace_bounds_robot_m'],up,geometry(angle),goal_overhang_m=goal,stroke_limit_m=cap)
                if cap is None or proposal['edge_access']['partial_observed_stroke']]
            if not proposals:continue
            task.collision_target_index=index;task.sync_world()
            if not task.prepare_empty_pusher_hand(f'edge_top_drag_{index:02d}'):continue
            task.position_empty_hand(angle,f'edge_top_drag_close_{index:02d}',
                allow_checked_intermediate=angle<.65 or loaded_tips)
            actual=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
            proposals=[proposal for goal,cap in requests for proposal in observed_top_drag_proposals(observation['points'],support,
                observation['workspace_bounds_robot_m'],up,geometry(actual),goal_overhang_m=goal,stroke_limit_m=cap)
                if cap is None or proposal['edge_access']['partial_observed_stroke']]
            boxes=task.sync_world();target=next(box for box in boxes if box['index']==index)
            proxy,others=push_collision_state(target,task.collision_boxes(boxes))
            initial_rotation=quat_wxyz_to_matrix(proxy['quaternion_wxyz'])
            safe=[]
            for p in proposals:
                screen=edge_support_screen(proxy,support,up,p['direction_robot'],p['requested_object_shift_m'])
                collision=push_target_collision_forecast(proxy,p,static+others)
                records.append(dict(index=index,proposal=p,support_screen=screen,target_swept_collision=collision))
                if screen['passed'] and collision['passed']:safe.append(p)
            if not safe:continue
            spread=angle<.65
            if spread:task.planner.enable_obstacle(target['name'],False)
            try:
                groups=task.planner.analytic_batch_goal_candidates(PIPER_ARM_JOINT_NAMES,task.q(),
                    [p['pre_position_robot_m'] for p in safe],[p['quaternion_wxyz'] for p in safe])
            finally:
                if spread:task.planner.enable_obstacle(target['name'],True)
            if spread:
                groups=[[branch for branch in group if check_distal_target_contact(task.planner,
                    PIPER_ARM_JOINT_NAMES,np.asarray(branch['joint_positions'])[None],target['name'],
                    p['allowed_contact_links'])['passed']] for p,group in zip(safe,groups)]
            records.append(dict(stage='batch_top_drag_prepose_ik',index=index,boxes=boxes,
                collision_target=proxy,static_boxes=static,robot_frame_world_m=task.frame(),
                robot_collision_model=task.planner.model_provenance,hand_angle_rad=actual,
                arm_q=task.q(),valid_branches=[len(group) for group in groups],proposals=safe))
            for proposal,branches in zip(safe,groups):
                for branch in branches[:3]:
                    if task.reposition_counts.get(index,0)>=4:break
                    if spread:task.planner.enable_obstacle(target['name'],False)
                    try:approach=task.joint_path(task.q(),np.asarray(branch['joint_positions']))
                    finally:
                        if spread:task.planner.enable_obstacle(target['name'],True)
                    row=dict(index=index,proposal=proposal,approach_status=str(approach.status));records.append(row)
                    if not approach.success:continue
                    task.planner.enable_obstacle(target['name'],False)
                    try:
                        press=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                            approach.positions[-1],proposal['press_position_robot_m'],proposal['quaternion_wxyz'],
                            minimum_duration_s=.02,maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
                        drag=(task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                            press.positions[-1],proposal['end_position_robot_m'],proposal['quaternion_wxyz'],
                            minimum_duration_s=.02,maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
                            if press.success and not force_leveling else None)
                    finally:task.planner.enable_obstacle(target['name'],True)
                    row.update(press_status=str(press.status),drag_status=None if drag is None else str(drag.status))
                    if not press.success or (not force_leveling and (drag is None or not drag.success)):continue
                    values=np.vstack(([approach.positions] if spread else [])+[press.positions]+
                        ([drag.positions[1:]] if drag is not None else []))
                    proof=check_distal_target_contact(task.planner,PIPER_ARM_JOINT_NAMES,
                        source_cubic_collision_samples(values,maximum_joint_step_rad=.005,interpolation='natural'),
                        target['name'],proposal['allowed_contact_links'])
                    row['source_proof']=proof
                    if not proof['passed']:continue
                    number=len(task.reposition_events);task.cycle_dir=source_dir/f'reposition_{number:02d}'
                    task.cycle_dir.mkdir(parents=True,exist_ok=True)
                    event=dict(kind='observed_top_drag_edge_access',target=target['name'],index=index,proposal=proposal,
                        source_predictions=observation['source_predictions'],physical_attachment_used=False,
                        runtime_actor_pose_override=False,sorting_pick=False,hand_angle_rad=actual,
                        contact_mode=mode,normal_target_n=force_target,
                        material_and_force_calibrated=False)
                    task.reposition_events.append(event);task.reposition_counts[index]=task.reposition_counts.get(index,0)+1
                    camera_guard=None
                    if getattr(task.args,'top_drag_camera_clearance',False):
                        from .grasp_camera_clearance import make_reposition_camera_guard
                        camera_guard=make_reposition_camera_guard(task,observation,proposal)
                    recovery_options={'endpoint_preference':camera_guard} if camera_guard is not None else {}
                    before=task.parcels.data.object_link_pos_w[0,index].cpu().numpy().copy()
                    try:
                        if spread:
                            entry=execute_top_drag_phase(task,'entry',approach,target,proposal['allowed_contact_links'],
                                live_support_guard=lambda:live_edge_guard(task,target,support,up,
                                    proposal['direction_robot'],initial_rotation,orientation_policy=orientation_policy),
                                hold_final_target=True,unfiltered_force_guard=force_following)
                            event['entry_execution']=entry
                            if entry['reason']!='completed':
                                event['execution']=entry
                                task.recover_failed_grasp(open_after=True,**recovery_options)
                                if camera_guard is not None:
                                    event['recovery_camera_clearance']=camera_guard(task.q())
                                event['final_support']=live_edge_guard(task,target,support,up,
                                    proposal['direction_robot'],initial_rotation,during_motion=False,
                                    orientation_policy=orientation_policy)
                                if not event['final_support']['passed']:
                                    raise RuntimeError('Top-drag entry stopped outside static support screen')
                                event.update(requires_fresh_rgbd=True,edge_exposure_verified=False,
                                    refresh_reason='Entry guard stopped; discard stale contact geometry')
                                return True
                        else:task.execute(approach,'edge_top_drag_approach')
                        task.sync_world();task.planner.enable_obstacle(target['name'],False)
                        try:
                            press=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                                task.q(),proposal['press_position_robot_m'],proposal['quaternion_wxyz'],
                                minimum_duration_s=.02,maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
                            drag=(task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                                press.positions[-1],proposal['end_position_robot_m'],proposal['quaternion_wxyz'],
                                minimum_duration_s=.02,maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
                                if press.success and not force_leveling else None)
                        finally:task.planner.enable_obstacle(target['name'],True)
                        if not press.success or (not force_leveling and (drag is None or not drag.success)):
                            event['execution']=dict(executed=False,reason='actual_guarded_source_failed')
                        else:
                            guard=lambda:live_edge_guard(task,target,support,up,proposal['direction_robot'],initial_rotation,
                                orientation_policy=orientation_policy)
                            event['press_execution']=execute_top_drag_phase(task,'press',press,target,proposal['allowed_contact_links'],
                                contact_joint_speed_limit_rad_s=.03,live_support_guard=guard,
                                contact_acquisition_force_n=force_target if guarded_surface else 3.,hold_final_target=True,
                                unfiltered_force_guard=force_following,reserve_gravity_effort=guarded_surface)
                            event['execution']=event['press_execution']
                            if event['press_execution']['reason']=='contact_acquired':
                                if force_leveling:
                                    if loaded_tips:
                                        from .grasp_surface_alignment import align_loaded_tip_source
                                        aligned=align_loaded_tip_source(task,proposal,target,guard,event)
                                        event['surface_alignment_execution']=aligned
                                        event['execution']=aligned
                                        if aligned['reason']=='completed':
                                            execute_leveled_contact_drag(task,proposal,target,guard,event)
                                    else:execute_leveled_contact_drag(task,proposal,target,guard,event)
                                else:
                                    reference=np.asarray(event['press_execution']['final_command_joints_rad'])
                                    contact_position,contact_quat=task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,reference)
                                    end=np.asarray(contact_position)+proposal['direction_robot']*proposal['requested_object_shift_m']
                                    task.sync_world();task.planner.enable_obstacle(target['name'],False)
                                    try:
                                        drag=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,
                                            reference,end,contact_quat,minimum_duration_s=.02,
                                            maximum_joint_speed_rad_s=.03,sample_spacing_m=.002)
                                    finally:task.planner.enable_obstacle(target['name'],True)
                                    event['measured_contact_drag_status']=str(drag.status)
                                    if drag.success:
                                        event['execution']=execute_top_drag_phase(task,'drag',drag,target,proposal['allowed_contact_links'],
                                            contact_joint_speed_limit_rad_s=.03,live_support_guard=guard,
                                            normal_force_normal_robot=(proposal['contact_normal_robot'] if force_following else None),
                                            normal_force_aggregation=getattr(task.args,'top_drag_force_aggregation','maximum'),
                                            normal_force_target_n=force_target,reserve_gravity_effort=guarded_surface)
                                        actual_position,_=task.planner.tcp_pose(PIPER_ARM_JOINT_NAMES,task.q())
                                        event['outward_tool_travel_m']=float((np.asarray(actual_position)-contact_position)@
                                            proposal['direction_robot'])
                        event['diagnostic_object_shift_world_m']=task.parcels.data.object_link_pos_w[0,index].cpu().numpy()-before
                        task.recover_failed_grasp(open_after=True,**recovery_options)
                        if camera_guard is not None:
                            event['recovery_camera_clearance']=camera_guard(task.q())
                        event['observed_change']=task.observe_reposition_result(observation,
                            event['execution'].get('observed_target_contact',False))
                        event['final_support']=live_edge_guard(task,target,support,up,proposal['direction_robot'],
                            initial_rotation,during_motion=False,orientation_policy=orientation_policy)
                        event['edge_exposure_success_metric']=actual_mesh_edge_exposure(task,index,support,up)
                        if not event['final_support']['passed']:
                            raise RuntimeError('Top drag finished outside its supported edge/rotation screen')
                        event.update(edge_reposition_outcome(event))
                        event['observed_motion_verified']=observed_edge_motion_verified(event)
                        if event['requires_fresh_rgbd']:
                            task.open_empty_hand('post_edge_top_drag_open')
                            if camera_guard is not None:
                                event['open_hand_camera_clearance']=camera_guard(task.q())
                            if edge_retry_after_stroke(event):
                                task.deferred.discard(index);task.deferred_retried.discard(index)
                                task.local_probe_retries.pop(index,None);task.contact_refinements.pop(index,None)
                            return True
                        break
                    finally:
                        write_json(task.out/'reposition_events.json',task.reposition_events)
                        write_json(task.cycle_dir/'reposition_result.json',event)
                        task.cycle_dir=source_dir
        return False
    finally:
        task.cycle_dir=source_dir
        write_json(source_dir/'edge_top_drag_checks.json',records)
