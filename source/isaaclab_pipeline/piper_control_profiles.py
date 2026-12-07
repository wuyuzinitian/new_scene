"""User-provided interface constraints for the Piper simulation comparison."""
from copy import deepcopy


def control_parameters(parameters, mode):
    if mode not in {"acceleration", "mit"}:
        raise ValueError("Piper control mode must be acceleration or mit")
    result = deepcopy(parameters)
    result["control_mode"] = mode
    result["effort_limits_nm"] = [16.0] * 6
    result["robot_gravity_enabled"] = True
    result["joint_acceleration_limits_rad_s2"] = (
        [5.0] * 6 if mode == "acceleration" else None
    )
    result["interface_limits_source"] = "User-provided 2026-10-23: 5 rad/s^2 acceleration interface, 16 Nm MIT input"
    result["actuator_ceiling_scope"] = "16 Nm applied to both simulations for comparison; acceleration-mode motor maximum is unverified"
    return result
