"""Unpromoted same-call FK experiment; negligible recorded-state benefit."""
import numpy as np


def _check_start_state_from_native_state(motion_gen, state):
    """Keep cuRobo's diagnostic order, borrowing FK only within this call."""
    from curobo.wrap.reacher.motion_gen import MotionGenStatus

    rollout = motion_gen.rollout_fn
    world, self_collision = rollout.primitive_collision_constraint, rollout.robot_self_collision_constraint
    enabled_before = world.enabled, self_collision.enabled
    def feasible():
        metrics = rollout.constraint_fn(state, use_batch_env=False)
        return bool(metrics.feasible.squeeze(1).item())
    try:
        valid = feasible()
        if valid:
            return True, None
        world.disable_cost()
        self_collision.disable_cost()
        within_limits = feasible()
        world.enable_cost()
        if not within_limits:
            self_collision.enable_cost()
            return False, MotionGenStatus.INVALID_START_STATE_JOINT_LIMITS
        if not feasible():
            return False, MotionGenStatus.INVALID_START_STATE_WORLD_COLLISION
        self_collision.enable_cost()
        if not feasible():
            return False, MotionGenStatus.INVALID_START_STATE_SELF_COLLISION
        return False, MotionGenStatus.INVALID_START_STATE_UNKNOWN_ISSUE
    finally:
        for cost, enabled in zip((world, self_collision), enabled_before):
            if cost.enabled != enabled:
                (cost.enable_cost if enabled else cost.disable_cost)()


def check_start_state(planner, joint_names, joint_positions, *, enabled=True):
    """Offline experiment only; never keep FK across requests."""
    with planner._motion_gen_lock:
        if not enabled:
            return planner.check_state(joint_names, joint_positions)
        missing = object()
        previous = getattr(planner, 'share_native_kinematics', missing)
        planner.share_native_kinematics = True
        try:
            native = planner._native_constraint_state(joint_names, joint_positions)
        finally:
            if previous is missing:
                del planner.share_native_kinematics
            else:
                planner.share_native_kinematics = previous
        if native is None:
            return planner.check_state(joint_names, joint_positions)
        valid, status = _check_start_state_from_native_state(planner.motion_gen, native)
        if not valid:
            planner.last_invalid_state = dict(joint_names=list(joint_names),
                joint_positions=np.asarray(joint_positions).tolist(), status=str(status))
        return bool(valid), None if status is None else str(status)

