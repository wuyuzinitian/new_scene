"""Cheap loaded self-collision rejection before expensive approach search."""
import math


def predicted_payload_self_clearance(planner, hand, names, joints, target,
                                     angle, restore_angle):
    with planner._motion_gen_lock:
        try:
            hand.set_angle(angle)
            if not planner.attach_object(names, joints, target['name']):
                return dict(passed=False, reason='predicted_payload_attach_failed')
            position = planner.joint_state(names, joints).position
            spheres = planner.motion_gen.kinematics.get_state(position).get_link_spheres()
            cost = planner.motion_gen.rollout_fn.robot_self_collision_constraint
            if not cost.enabled:
                raise RuntimeError('Payload screening requires enabled native self collision')
            value = float(cost.forward(spheres[:, None]).detach().cpu().max())
            if not math.isfinite(value):
                raise RuntimeError('Nonfinite predicted payload collision cost')
            return dict(passed=value == 0., native_self_collision_cost=value,
                        reason='clear' if value == 0. else 'predicted_payload_self_collision',
                        prediction_only=True, world_and_full_path_checks_still_required=True)
        finally:
            planner.detach_object()
            hand.set_angle(restore_angle)
            planner.enable_obstacle(target['name'], True)
