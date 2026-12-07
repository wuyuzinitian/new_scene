"""RGB-D edge-lift proposals for physical reorientation, never learned grasps."""
import numpy as np

from .geometry import matrix_to_quat_wxyz
from .grasp_edge_access import calibrated_edge_frame,observed_upper_plane,MAX_EDGE_OVERHANG_M


def observed_edge_lift_proposal(points,support,gravity_up,hand_geometry,*,angle_step_rad=.05,
        entry_pitch_rad=0.,diagnostics=None):
    """Propose a pad-under-lip arc; execution and payload clearance are unproved."""
    points=np.asarray(points,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<32 or not np.isfinite(points).all()
            or not np.isfinite(angle_step_rad) or not 0.<angle_step_rad<=.05):
        raise ValueError('Finite observed point cloud and bounded angular sampling required')
    if not np.isfinite(entry_pitch_rad) or abs(entry_pitch_rad)>np.pi/3+1e-12:
        raise ValueError('Outer-pad contact needs at least one-half upward normal component')
    side=hand_geometry.get('pad_side')
    if (hand_geometry.get('contact_axis')!='outer_face' or side not in (-1,1)
            or not hand_geometry.get('distal_edge_contact') or hand_geometry.get('hand_angle_rad',0.)<.65):
        raise ValueError('Edge lift needs the actual closed upper distal pad geometry')
    contact=np.asarray(hand_geometry['contact_point_grasp_m'],dtype=float)
    if contact.shape!=(3,) or not np.isfinite(contact).all():raise ValueError('Finite source pad point required')
    if side*contact[0]<=0.:raise ValueError('Contact point does not belong to the selected outer pad face')
    frame=calibrated_edge_frame(support,gravity_up)
    normal=frame['rotation'][:,2];outward=frame['outward']
    plane=observed_upper_plane(points,normal)
    if plane is None:
        if diagnostics is not None:diagnostics['reason']='no_observed_upper_plane'
        return None
    top_points=points[abs((points-plane['center'])@plane['normal'])<=.002]
    if len(top_points)<32:
        if diagnostics is not None:diagnostics['reason']='insufficient_upper_surface_points'
        return None
    # The fitted upper plane can be inset from an observed side/bottom lip.
    # Use the entire observed silhouette for exposure, never hidden mesh extent.
    low,front=np.quantile(points@outward,[.02,.98])
    width=float(front-low)
    overhang=float(front-frame['edge_projection'])
    height=float((plane['center']-frame['top'])@normal)
    if diagnostics is not None:
        diagnostics.update(observed_top_width_m=width,observed_overhang_m=overhang,
            observed_height_above_support_m=height,
            extent_source='All observed instance RGB-D points, not only the upper plane')
    if not (.01<=overhang<=MAX_EDGE_OVERHANG_M and .025<=width<=.35 and .015<=height<=.30):
        if diagnostics is not None:diagnostics['reason']='outside_observed_edge_lift_geometry_bounds'
        return None
    if diagnostics is not None:diagnostics['reason']='proposal_only_not_execution_proof'
    inward=-outward
    closing=side*normal
    rotation=np.column_stack((closing,np.cross(inward,closing),inward))
    from scipy.spatial.transform import Rotation
    rotation=rotation@Rotation.from_euler('y',entry_pitch_rad).as_matrix()
    transverse=rotation[:,1]
    # The support plane, not an invented hidden bottom surface, determines
    # insertion height. Contact with the parcel must be established physically.
    point=frame['top'].copy()
    point+=(frame['edge_projection']+.5*overhang-point@outward)*outward
    point+=(np.median(top_points@transverse)-point@transverse)*transverse
    angle=min(np.deg2rad(85.),np.arctan2(width,height)+np.deg2rad(10.))
    theta=np.linspace(0.,angle,max(2,int(np.ceil(angle/angle_step_rad))+1))
    contacts=(point[None]+width*(1.-np.cos(theta))[:,None]*inward+
        width*np.sin(theta)[:,None]*normal)
    bases=contacts-contact@rotation.T
    pre=bases[0]-.04*rotation[:,2]
    return dict(kind='observed_edge_lift_reorientation',source='Observed upper plane, silhouette and calibrated support',
        object_truth_used_for_action=False,learned_grasp_pose_modified=False,
        contact_point_grasp_m=contact,contact_points_robot_m=contacts,positions_robot_m=bases,
        pre_position_robot_m=pre,quaternion_wxyz=matrix_to_quat_wxyz(rotation),
        allowed_contact_links=list(hand_geometry['allowed_contact_links']),hand_angle_rad=float(hand_geometry['hand_angle_rad']),
        observed_top_width_m=width,observed_height_above_support_m=height,observed_overhang_m=overhang,
        commanded_arc_angle_rad=float(angle),arc_angles_rad=theta,
        entry_pitch_rad=float(entry_pitch_rad),outer_pad_upward_normal_cosine=float(np.cos(entry_pitch_rad)),
        hidden_bottom_observed=False,parcel_motion_prescribed=False,
        support_plane_insertion_is_not_contact_proof=True,
        full_robot_and_rotating_payload_collision_checks_required=True,
        actual_contact_and_fresh_rgbd_reorientation_verification_required=True,
        physical_execution_verified=False,sorting_task_verified=False)
