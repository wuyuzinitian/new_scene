"""Belt release centers that leave room for an unconstrained gravity landing."""
import numpy as np


def settled_release_proposal(box,robot_frame_world,belt_top_world_m):
    """Future proposal only; full actual-world handoff proof stays mandatory."""
    import copy
    from .geometry import quat_wxyz_to_matrix
    frame=np.asarray(robot_frame_world,dtype=float)
    if (frame.shape!=(4,4) or not np.isfinite(frame).all() or
            not np.allclose(frame[:3,:3].T@frame[:3,:3],np.eye(3),atol=1e-7) or
            not np.isfinite(belt_top_world_m)):
        raise ValueError('Finite rigid base frame and world belt height required')
    center=frame[:3,:3]@np.asarray(box['center'])+frame[:3,3]
    rotation=frame[:3,:3]@quat_wxyz_to_matrix(box['quaternion_wxyz'])
    half_z=float(abs(rotation[2])@(np.asarray(box['dimensions'])/2))
    fall=max(0.,float(center[2]-belt_top_world_m-half_z))
    center[2]-=fall
    proposal=copy.deepcopy(box)
    proposal['center']=(frame[:3,:3].T@(center-frame[:3,3])).tolist()
    return proposal,dict(mode='settled_release_proposal',fall_distance_world_m=fall,
        nominal_free_fall_s=float(np.sqrt(2*fall/9.81)),belt_travel_m=0.,
        gravity_frame='world',actual_world_recheck_required=True,
        execution_authorized=False,forced_wait_s=0.,
        scope='Candidate generation only; not a time-indexed execution collision proof')


def release_joint_margin(joints):
    """Soft ranking of valid Piper release solutions, not a new limit gate."""
    from .piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_JOINT_LIMITS
    q=np.asarray(joints,dtype=float)
    bounds=np.asarray([PIPER_JOINT_LIMITS[name] for name in PIPER_ARM_JOINT_NAMES])
    if q.shape!=(6,) or not np.isfinite(q).all():
        raise ValueError('Finite six-joint release solution required')
    return float(np.minimum(q-bounds[:,0],bounds[:,1]-q).min())


def release_option_rank(option):
    return (not option['exact_release_analytic_ik'],
        not option.get('predrop_camera_clear',False),
        -float(option.get('release_joint_limit_margin_rad',-np.inf)),
        float(option.get('cached_predrop_height_m',np.inf)),int(option['drop_roll_index']))


def forecast_jaw_release(box,angle_rad,velocity_limit_rad_s,belt_top_z_m):
    """Tool-actuation forecast only, never a command to move the real parcel."""
    from .lookahead import forecast_released_collision_box
    if (not np.isfinite([angle_rad,velocity_limit_rad_s]).all() or velocity_limit_rad_s<=0.):
        raise ValueError('Finite jaw encoder and positive physical velocity limit required')
    horizon=abs(float(angle_rad))/float(velocity_limit_rad_s)
    predicted,report=forecast_released_collision_box(box,horizon,belt_top_z_m,np.zeros(3),0.)
    report.update(source='measured_jaw_angle_and_actuator_velocity_limit',
        angle_rad=float(angle_rad),velocity_limit_rad_s=float(velocity_limit_rad_s),
        fixed_dwell_s=0.,prediction_is_not_execution_authority=True,
        assumption='Nominal gravity separation while fingers open; actual-state binding remains mandatory')
    return predicted,report


def release_center_is_safe(center,dimensions,oriented_half_extents,belt_top_z,belt_width):
    center=np.asarray(center,dtype=float);dimensions=np.asarray(dimensions,dtype=float)
    half=np.asarray(oriented_half_extents,dtype=float)
    if (any(value.shape!=(3,) or not np.isfinite(value).all() for value in (center,dimensions,half)) or
            np.any(dimensions<=0.) or np.any(half<=0.)):
        return False
    radius=float(np.linalg.norm(dimensions)/2)
    return bool(center[0]-radius>=.10 and abs(center[1])+radius+.04<=belt_width/2 and
        center[2]-half[2]>=belt_top_z)


def release_centers_world(dimensions,oriented_half_extents,belt_top_z,belt_width):
    dimensions=np.asarray(dimensions,dtype=float);half=np.asarray(oriented_half_extents,dtype=float)
    if (dimensions.shape!=(3,) or half.shape!=(3,) or not np.isfinite(dimensions).all()
            or not np.isfinite(half).all() or np.any(dimensions<=0) or np.any(half<=0)):
        raise ValueError('Invalid parcel release geometry')
    # After opening, gravity may change attitude. A circumscribed sphere
    # bounds every orientation; clearance also leaves room for opening drift.
    result=[]
    for x in (.30,.34,.38,.42):
        for y in (-.16,-.12,-.08,0.,.08):
            for clearance in (.035,.075):
                center=np.asarray([x,y,belt_top_z+half[2]+clearance])
                if release_center_is_safe(center,dimensions,half,belt_top_z,belt_width):
                    result.append(center)
    return result
