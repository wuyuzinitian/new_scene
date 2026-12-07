"""Shared ER7 simulation reference limits for planning and execution."""

import math
import os


ARM_VELOCITY_RAD_S = 5.
ARM_ACCELERATION_RAD_S2 = float(os.environ.get('P1_ARM_ACCELERATION_RAD_S2', '30'))
if not math.isfinite(ARM_ACCELERATION_RAD_S2) or ARM_ACCELERATION_RAD_S2 <= 0.:
    raise ValueError('P1_ARM_ACCELERATION_RAD_S2 must be finite and positive')


def quintic_motion_ticks(max_joint_displacement_rad, dt):
    velocity_time = 1.875 * max_joint_displacement_rad / ARM_VELOCITY_RAD_S
    acceleration_time = math.sqrt(5.774 * max_joint_displacement_rad / ARM_ACCELERATION_RAD_S2)
    return max(1, math.ceil(max(velocity_time, acceleration_time) / dt))
