"""Bounded gripper motor commands; no change to arm control or contact physics."""
import math
from .grasp_asset import grasp_force_torque_limit,jaw_force_geometry

GRIPPER_CONTROLLERS=('position','force','hybrid')


def aperture_motor_speed_limit(aperture_speed_m_s):
    """Convert a requested aperture rate using this URDF, not an arm limit."""
    if not math.isfinite(aperture_speed_m_s) or not 0.<aperture_speed_m_s<=.25:
        raise ValueError('2F-140 aperture-rate experiment requires a positive rate at most0.25m/s')
    _,derivative=jaw_force_geometry()
    # The margin covers finite-difference lookup error, not an arm slowdown.
    slope=max(abs(float(value)) for value in derivative)*1.001
    return min(2.,aperture_speed_m_s/slope)


def empty_hand_actuation_timeout(start,target,aperture_speed_m_s=None):
    """Retain the original settling allowance after the selected motor travel."""
    if not all(math.isfinite(value) and -.02<=value<=.725 for value in (start,target)):
        raise ValueError('Finite physical motor endpoints required')
    if aperture_speed_m_s is None:return .6
    speed=aperture_motor_speed_limit(aperture_speed_m_s)
    allowance=.6-.7/2.
    return max(.6,abs(target-start)/speed+allowance)


def native_motor_observation(robot,joint_id):
    """Read simulator inputs and encoders; actuation input is not measured torque."""
    view=robot.root_physx_view
    getters=dict(native_motor_q_rad='get_dof_positions',native_motor_dq_rad_s='get_dof_velocities',
        native_motor_actuation_input_nm='get_dof_actuation_forces',
        native_motor_stiffness='get_dof_stiffnesses',native_motor_damping='get_dof_dampings',
        native_motor_drive_limit_nm='get_dof_max_forces',
        native_motor_position_target_rad='get_dof_position_targets',
        native_motor_velocity_target_rad_s='get_dof_velocity_targets')
    result={name:float(getattr(view,method)()[0,joint_id]) for name,method in getters.items()}
    if not all(math.isfinite(value) for value in result.values()):
        raise RuntimeError('Nonfinite native motor diagnostic')
    return result


def motor_command(angle,target,requested_force_n,mode='position',force_model='legacy-combined'):
    if mode not in GRIPPER_CONTROLLERS:
        raise ValueError('Unknown gripper motor controller')
    if not all(math.isfinite(value) for value in (angle,target)) or not -.02<=target<=.725:
        raise ValueError('Invalid gripper motor state/target')
    limit=grasp_force_torque_limit(angle,requested_force_n,force_model)
    closing=bool(mode in ('force','hybrid') and target>=.699)
    return dict(controller=mode,force_model=force_model,torque_limit_nm=limit,closing_force_control=closing,
        stiffness=0. if closing else 40.,damping=0. if closing else 1.,
        feedforward_effort_nm=limit if closing else 0.)


def apply_motor_command(robot,joint_ids,requested_force_n,mode='position',force_model='legacy-combined'):
    mode=getattr(robot,'_grasp_motor_mode_override',mode)
    angle=float(robot.data.joint_pos[0,joint_ids[0]])
    target=float(robot.data.joint_pos_target[0,joint_ids[0]])
    command=motor_command(angle,target,requested_force_n,mode,force_model)
    actuator=robot.actuators['fingers']
    if not actuator.is_implicit_model:
        raise RuntimeError('Opening requires the validated implicit gripper drive')
    # Native writes do not update the actuator-model clamp (IsaacLab issue128).
    actuator.effort_limit.fill_(command['torque_limit_nm'])
    values=robot.data.joint_pos.new_tensor
    aperture_speed=getattr(robot,'_grasp_aperture_speed_m_s',None)
    cached_limit=getattr(robot,'_grasp_applied_motor_velocity_limit_rad_s',None)
    if aperture_speed is not None:
        limit=aperture_motor_speed_limit(aperture_speed)
        command['aperture_speed_limit_m_s']=float(aperture_speed)
        command['motor_velocity_limit_rad_s']=limit
        if getattr(robot,'_grasp_applied_motor_velocity_limit_rad_s',None)!=limit:
            robot.write_joint_velocity_limit_to_sim(values([[limit]]),joint_ids=joint_ids)
            actuator.velocity_limit.fill_(limit)
            robot._grasp_applied_motor_velocity_limit_rad_s=limit
    elif cached_limit is not None:
        robot.write_joint_velocity_limit_to_sim(values([[2.]]),joint_ids=joint_ids)
        actuator.velocity_limit.fill_(2.)
        del robot._grasp_applied_motor_velocity_limit_rad_s
    for key,write in (('stiffness',robot.write_joint_stiffness_to_sim),
                      ('damping',robot.write_joint_damping_to_sim)):
        current=getattr(actuator,key)
        if float(current[0,0])!=command[key]:
            # Closing: zero native PD plus bounded torque. Opening: original
            # native PD plus zero torque. Never add two independent budgets.
            write(values([[command[key]]]),joint_ids=joint_ids)
            current.fill_(command[key])
    robot.set_joint_effort_target(values([[command['feedforward_effort_nm']]]),joint_ids=joint_ids)
    robot.write_joint_effort_limit_to_sim(values([[command['torque_limit_nm']]]),joint_ids=joint_ids)
    return command
