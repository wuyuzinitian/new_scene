"""Bounded tactile alignment of the unchanged rubber tips about their centre."""
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import quat_wxyz_to_matrix,matrix_to_quat_wxyz


def surface_alignment_goal(position,quaternion,pivot,forces_robot):
    position=np.asarray(position,dtype=float);pivot=np.asarray(pivot,dtype=float)
    forces=np.asarray(forces_robot,dtype=float);rotation=quat_wxyz_to_matrix(quaternion)
    if (position.shape!=(3,) or pivot.shape!=(3,) or forces.shape!=(2,3) or
            not np.isfinite([position,pivot]).all() or not np.isfinite(forces).all()):
        raise ValueError('Finite robot TCP, measured pad pivot and two finger normal forces required')
    force=forces.sum(0);magnitude=float(np.linalg.norm(force))
    if magnitude<.5:raise ValueError('No measured surface contact normal')
    normal=force/magnitude;outward=-rotation[:,2]
    angle=float(np.arccos(np.clip(outward@normal,-1.,1.)))
    if angle>np.deg2rad(5.):raise ValueError('Contact normal inconsistent with observed upper surface')
    selected=min(angle,float(np.deg2rad(2.)))
    axis=np.cross(outward,normal);length=float(np.linalg.norm(axis))
    correction=Rotation.from_rotvec(axis*(selected/length if length>1.e-10 else 0.)).as_matrix()
    target=correction@rotation;center=position+rotation@pivot
    return dict(position=center-target@pivot,quaternion_wxyz=matrix_to_quat_wxyz(target),
        contact_center_robot_m=center,measured_normal_robot=normal,
        measured_misalignment_rad=angle,commanded_rotation_rad=selected,
        maximum_rotation_rad=float(np.deg2rad(2.)),
        source='Measured robot encoders, source pad geometry and unfiltered finger normal forces; no object pose')


def align_loaded_tip_source(task,proposal,target,guard,event):
    from .grasp_top_drag import measured_tip_reference,execute_top_drag_phase
    from .grasp_reposition import spread_tip_drag_geometry
    from .piper_asset import PIPER_ARM_JOINT_NAMES
    state=measured_tip_reference(task)
    geometry=spread_tip_drag_geometry(state['hand_angle'])
    forces=task.scene['finger_contacts'].data.net_forces_w[0].cpu().numpy()@task.frame()[:3,:3]
    try:
        goal=surface_alignment_goal(state['position'],state['quaternion'],
            geometry['contact_point_grasp_m'],forces)
    except ValueError as error:
        return dict(executed=False,reason='surface_alignment_observation_rejected',error=str(error))
    event['tactile_source_alignment']=goal
    if goal['commanded_rotation_rad']<1.e-5:
        return dict(executed=False,reason='completed',alignment_not_needed=True)
    task.sync_world();task.planner.enable_obstacle(target['name'],False)
    try:
        plan=task.planner.plan_cartesian_line_interpolated(PIPER_ARM_JOINT_NAMES,state['joints'],
            goal['position'],goal['quaternion_wxyz'],minimum_duration_s=.02,
            maximum_joint_speed_rad_s=.03,sample_spacing_m=.0005)
    finally:task.planner.enable_obstacle(target['name'],True)
    if not plan.success:
        return dict(executed=False,reason='surface_alignment_source_failed',source_status=str(plan.status))
    load={}
    if getattr(task.args,'top_drag_contact_load_feedforward',False):
        from .grasp_contact_feedforward import capture_contact_load
        event['surface_alignment_captured_load']=capture_contact_load(task,state)
        load['captured_contact_wrench_robot']=event['surface_alignment_captured_load']['wrench_robot']
    return execute_top_drag_phase(task,'surface_align',plan,target,proposal['allowed_contact_links'],
        contact_joint_speed_limit_rad_s=.03,live_support_guard=guard,hold_final_target=True,
        normal_force_normal_robot=goal['measured_normal_robot'],normal_force_aggregation='mean',
        normal_force_target_n=float(event['normal_target_n']),reserve_gravity_effort=True,**load)
