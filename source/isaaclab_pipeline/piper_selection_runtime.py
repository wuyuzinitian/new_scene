"""Mechanically exported Piper planning policy; do not edit by hand."""
import copy
from dataclasses import asdict
import math
import json
import time
import numpy as np
from .curobo_planner import PlannedTrajectory,tcp_path_needs_quality_fallback
from .geometry import (box_fits_xy_bounds,choose_drop_target,pose_matrix,
    invert_transform,quat_wxyz_to_matrix)
from .scene2_conveyor import (SCENE2_TRANSFER_MIN_B as DROP_INTERIOR_MIN_B,
    SCENE2_TRANSFER_MAX_B as DROP_INTERIOR_MAX_B,SCENE2_BELT_TOP_Z_M,
    SCENE2_ROBOT_ROTATION_W,SCENE2_CONVEYOR_ADVANCE_SPEED_M_S,SCENE2_ROBOT_BASE_W,
    SCENE2_RELEASE_RETREAT_TCP_Z_M,scene2_conveyor_parking_x)
from .scene2_conveyor import scene2_static_cuboids_robot as ACTIVE_STATIC_WORLD_CUBOIDS
from .piper_asset import PIPER_JOINT_SPEED_LIMITS_RAD_S
from .motion_profiles import joint_model_trajectory_timing
from .grasp_runtime_io import write_json
ACTIVE_SCENE_NAME='conveyor'
# The jaw has no SurfaceGripper axial spring. This is a tool dimension only.
PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M=0.

SOURCE_ARGUMENT_DEFAULTS={'disable_perception_transit': False, 'perception_transit_seconds': 0.0, 'execution_label_collection': False, 'execution_label_candidates': 64, 'release_lower_duration': 0.44, 'release_retreat_duration': 0.4, 'lift_min_duration': 0.58, 'record_dynamics': False, 'drop_plan_attempts': 2, 'drop_plan_timeout': 2.0, 'drop_plan_total_timeout': 4.0, 'suction_plan_total_timeout': 10.0, 'return_home_between_picks': False, 'piper_control_mode': 'acceleration', 'piper_dynamics_interpolation': 'natural', 'piper_precommit_delivery': False, 'piper_refine_precommit': False, 'piper_loaded_route_hints': True, 'piper_early_refresh': False}
SOURCE_METHOD_SHA256={'select_plan': '0aa41fe19ba5ab907bde012e7b0258a36cf39616c312e2fbf99dc15bc0285082', '_candidate_transit': '1b6eaab03c1b9b655d23cc2592744506f4b76ffb0e1ed58f560f689506b49cbb', 'validate_transit_extraction': '7de6d0c7a5319d034ac63fe068ba8a1ed30e37d534f5fb04e702a1d2990a33ad', '_select_plan_after_checked_release_departure': 'b9284d9eb96e3cc4f1671719684443b80be980b875e1a7c3a79e1812a2a909dc', 'preflight_scene2_complete_route': '2d8da4e5d839f174341dcec91fcd390163610abfd54d231f9f45ea813d298c94', '_concatenate_trajectories': 'd9f7c17d2a09e909400690a125a54f46b6fc8991ea6d7887474d30c500fa7c1c', '_prepare_next_pick': 'b33dcde5c7b37e56a4cbe854a923c16a49f60e3849cb2f0b54428ae77bc1b7bf', '_submit_next_pick_if_ready': '8121cf3c37b3fc3190c6b164f469be62e98a950d1b9047cdba981f44d177cf83', 'contact_approach_obstacle_names': '95c41216a01bf0347f679dd4cd6c7db4bede2438f9a4f70663c5d7eebee9f2d9', 'lift_contact_obstacle_names': '813c920cf486e32ade688079826b43eee63d0bba18aab3e168b01ca8eb420aa2', 'transport_contact_obstacle_names': '3e7e48cda23a2e53b39f5c2a4ca248fb6aeebb208a48d2daa4a680f07454db52', 'prepare_scene2_attached_lift': '6fa76d1a15a55adfce46924e6853d56f2b74e31c4f893af00fcc0829aee7ae0d', 'prepare_scene2_loaded_route_hint': '78e10543630249530df121a66b625066b5bc138dd823b6e97d40972fad0c33aa', 'nominal_loaded_ranking_clock': '60162939e6962ba1d588f5eec93d44fc1b3b201db62c69daee9dab7d2ff1197a', '_check_loaded_dynamics_geometry': '3587fb457780ce884ffa2c906fac470256718f3754063b49528d032c5eac8554', '_check_loaded_dynamics_geometry_batch': '2b651bf2fb90a9bfe615b7f2e6795a394203f95d1ee1383cebf6a47662e97c12', '_plan_drop_from_actual_lift': '2394af9942f2df7460dfac458faa1110d8265b04923d38261f8b09b6ad026990', '_plan_drop_from_predicted_lift': '45a865f82a691fb317be446c4997ee015af0dae02e2643e898ab95cf1bd4e121', '_plan_release_egress': '2ab60c95ed14b1d7d871c78f75dadd09b3ebf1439531e56f0d929e0e6f40d78e', '_plan_release_segment': 'ae695b7b05566c1dc8e9ebf776cc842f33de58d9a5aaaf58b27e9d48af289ebf', '_try_overhead_conveyor_corridor': 'ae463ee19188fc4ba9879a0f9b58bc1e5cbe4f9ca65136c7fba8b49ac24f2c14', 'piper_short_lift_displacement_candidates': '15d08b2bee3478c16af48a5971c4605c5ef71807b3f1f32e4d15303e3c6387bb', 'drop_plan_is_trackable': '0c6f72ea71a47af7db954a02f47fc13513339b5c25e19dc6a8d2dd5d42cc74ba', 'measured_piper_lift_handoff': '4fcbc3945e33a340e55f9d1334defaedb05c41072a154398d8779dc89f2f3ae0'}
TOOL_BOUNDARY_REWRITES={'tool_fixed_drop_option': 5, 'tool_lift_displacement_candidates': 6, 'tool_short_lift_query': 2, 'tool_associate_candidate': 6, 'tool_candidate_quality': 3, 'tool_rank_candidates': 2, 'tool_batch_approach_ready': 1, 'tool_contact_goal': 5, 'instance_ik_arguments': 3, 'tool_admitted_candidate_ids': 1, 'tool_pregrasp_path_acceptable': 1, 'tool_release_orientations': 4, 'tool_transport_rule_preflight': 1, 'tool_prepare_contact': 2, 'tool_defer_loaded_preflight': 1, 'tool_release_goal_clear': 2, 'tool_required_rigid_lift': 2, 'tool_release_pose_convention': 1, 'tool_learned_candidates': 1, 'tool_unloaded_dynamics_parameters': 2, 'tool_load_observation': 1, 'tool_submit_snapshot': 1, 'tool_delivery_roll': 1, 'no_vacuum_axial_roll_for_jaw': 1, 'jaw_opening_goal_check': 2, 'jaw_transport_tool_axis': 1, 'jaw_fallback_release_goal_check': 1}
SCENE2_TOP_FACING_NORMAL_Z = 0.85
SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M = 0.050
SCENE2_LIFT_STARTUP_PHASE_BLEND = 0.35
SCENE2_LIFT_COLLISION_SAMPLE_COUNT = 8
LIFT_HEIGHT_M = 0.18
MIN_PHYSICAL_LIFT_M = 0.10
PIPER_LIFT_CLEARANCE_MARGIN_M = 0.010
TRANSPORT_CLEARANCE_TCP_Z_M = 0.74
ROBOT_JOINT_SPEED_LIMITS_RAD_S = PIPER_JOINT_SPEED_LIMITS_RAD_S
SCENE2_PREGRASP_OFFSET_M = 0.015
CONTACT_APPROACH_MIN_DURATION_S = 0.30
PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD = 0.40
PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD = 1.25
MAX_OVERLAP_TRANSIT_TCP_PATH_M = 1.25
MAX_PREGRASP_TCP_PATH_M = 1.50
MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY = 2.25
SCENE2_PACKAGE_FALLBACK_LIMIT = 3

def piper_short_lift_displacement_candidates(normal, clearance_margin_m=PIPER_LIFT_CLEARANCE_MARGIN_M, transport_direction=None):
    """Try delivery-leading lifts when requested, retaining normal/escape routes."""
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    stroke_z = PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * max(float(normal[2]), 0.0)
    minimum_height = (MIN_PHYSICAL_LIFT_M + clearance_margin_m + stroke_z) / max(float(normal[2]), 1e-06)
    heights = []
    for value in (minimum_height, 0.13, 0.15, LIFT_HEIGHT_M):
        if minimum_height > LIFT_HEIGHT_M:
            break
        value = float(np.clip(value, minimum_height, LIFT_HEIGHT_M))
        if not any((math.isclose(value, item, abs_tol=1e-06) for item in heights)):
            heights.append(value)
    minimum_vertical_lift = MIN_PHYSICAL_LIFT_M + clearance_margin_m + stroke_z
    result = []
    if heights and transport_direction is not None:
        direction = np.asarray(transport_direction, dtype=np.float64).copy()
        direction[2] = 0.0
        length = float(np.linalg.norm(direction))
        if np.isfinite(direction).all() and length > 1e-06:
            for ratio in (1.0, 0.5):
                delta = normal * heights[0]
                delta[:2] += direction[:2] / length * min(minimum_vertical_lift * ratio, length * 0.35)
                result.append(('transport_lead_extraction', delta))
    result.extend((('surface_normal', normal * height) for height in heights))
    workspace_escapes = [np.asarray([0.0, 0.0, height], dtype=np.float64) for height in (minimum_vertical_lift, 0.15, LIFT_HEIGHT_M) if height >= minimum_vertical_lift]
    workspace_escapes.extend((np.asarray([dx, dy, LIFT_HEIGHT_M], dtype=np.float64) for (dx, dy) in ((0.04, 0.0), (0.04, -0.025), (0.0, -0.04))))
    result.extend((('workspace_escape', delta) for delta in workspace_escapes))
    result.extend((('diagonal_singularity_escape', np.asarray([dx, dy, minimum_vertical_lift], dtype=np.float64)) for (dx, dy) in ((-0.04, 0.0), (-0.04, -0.015), (-0.05, -0.025), (-0.09, -0.05), (-0.1, -0.04))))
    return result

def drop_plan_is_trackable(plan_result):
    """Accept ordinary paths or an explicitly validated overhead corridor."""
    if not plan_result or plan_result.get('trajectory') is None:
        return False
    if not str(plan_result.get('status', '')).startswith('HIGH_CURVATURE_FALLBACK:'):
        return True
    for attempt in plan_result.get('attempts', []):
        corridor = attempt.get('overhead_corridor') or {}
        leg_statuses = corridor.get('leg_statuses', [])
        if corridor.get('selected') and leg_statuses and all((status == 'INTERPOLATED_COLLISION_FREE' for status in leg_statuses)):
            return True
    return False

def measured_piper_lift_handoff(self, measured_contact_tcp, lift_position, planned_lift_delta_m, lift_direction, speculative_route_future, target_name, cycle_dir):
    measured_lift_alternatives = []
    prepared_loaded_route = None
    pending_loaded_route_future = None
    planned_lift_height_m = float(np.linalg.norm(planned_lift_delta_m))
    predicted_lift_position = lift_position.copy()
    lift_position = measured_contact_tcp + planned_lift_delta_m
    stroke_z = PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * max(float(lift_direction[2]), 0.0)
    minimum_distance = (MIN_PHYSICAL_LIFT_M + PIPER_LIFT_CLEARANCE_MARGIN_M + stroke_z) / max(float(lift_direction[2]), 1e-06)
    normal_lift_delta = lift_direction * planned_lift_height_m
    is_normal_lift = bool(np.linalg.norm(planned_lift_delta_m - normal_lift_delta) <= 1e-06)
    if is_normal_lift:
        measured_lift_alternatives = [measured_contact_tcp + lift_direction * distance for distance in sorted({0.15, 0.13, 0.115, minimum_distance}, reverse=True) if minimum_distance <= distance < planned_lift_height_m - 1e-06]
    drop = self.tool_fixed_drop_option({'release_position': measured_contact_tcp, 'predrop_position': measured_contact_tcp})
    for (_, delta) in self.tool_lift_displacement_candidates(lift_direction, transport_direction=np.asarray(drop['release_position']) - measured_contact_tcp):
        position = measured_contact_tcp + delta
        if not any((np.allclose(position, other, atol=1e-06, rtol=0.0) for other in [lift_position, *measured_lift_alternatives])):
            measured_lift_alternatives.append(position)
    route_hint = None
    hint_ready = bool(speculative_route_future is not None and speculative_route_future.done())
    if hint_ready:
        route_hint = speculative_route_future.result()
        if route_hint.get('target') != target_name:
            route_hint = None
        else:
            route_hint = dict(route_hint)
            prepared_loaded_route = route_hint.pop('prepared_route', None)
    if not hint_ready:
        pending_loaded_route_future = speculative_route_future
    elif route_hint is not None and route_hint.get('hint_stage') == 'initial':
        pending_loaded_route_future = getattr(speculative_route_future, 'final_future', None)
    from isaaclab_pipeline.extraction_routes import loaded_route_hint_target
    (lift_position, measured_lift_alternatives, hint_applied) = loaded_route_hint_target(route_hint, measured_contact_tcp, lift_position, measured_lift_alternatives, minimum_lift_m=MIN_PHYSICAL_LIFT_M + stroke_z)
    write_json(cycle_dir / 'speculative_loaded_route.json', {'observed_at_contact': time.time(), 'ready_at_contact': hint_ready, 'applied_as_hint': hint_applied, 'result': route_hint, 'waited_for_hint': False, 'actual_collision_validation_required': True})
    write_json(cycle_dir / 'lift_target_geometry.json', {'source': 'measured_robot_fk_after_vacuum_close', 'measured_contact_tcp_m': measured_contact_tcp, 'predicted_lift_target_m': predicted_lift_position, 'lift_target_m': lift_position, 'lift_direction': lift_direction, 'planned_lift_delta_m': planned_lift_delta_m, 'path_mode': 'surface_normal' if is_normal_lift else 'diagonal_singularity_escape', 'planned_distance_m': planned_lift_height_m})
    return dict(lift_position=lift_position, lift_position_alternatives=measured_lift_alternatives, prepared_route=prepared_loaded_route, prepared_route_future=pending_loaded_route_future)

class PiperSelectionRuntime:
    def select_plan(self, candidates, boxes, joint_names, joint_positions, preferred_candidate_source_index=None, preferred_roll_index=None):
        attempts = []
        planning_started = time.perf_counter()
        planning_budget_recorded = False
        label_collection = bool(self.args.execution_label_collection)
        piper_analytic_only = bool(self.planner.robot_family == 'piper' and self.args.suction_ik_solver == 'analytic')
        label_candidate_limit = int(self.args.execution_label_candidates)
        evaluated_label_candidates = set()
        best_validated_plan = None
        profile_timings = {}
        profile_counts = {'input_candidates': len(candidates), 'visible_boxes': len(boxes)}

        def add_profile_time(name, started):
            profile_timings[name] = profile_timings.get(name, 0.0) + (time.perf_counter() - started)

        def increment_profile_count(name, amount=1):
            profile_counts[name] = profile_counts.get(name, 0) + int(amount)

        def profile_call(name, function, *args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                add_profile_time(name, started)
                increment_profile_count(f'{name}_calls')

        def plan_piper_short_lift(start_joint_names, start_joint_positions, contact_position, normal, quaternion, cartesian_profile_name, displacement_candidates=None):
            """Require a continuous analytic line while clearing the stack."""
            last_plan = PlannedTrajectory(False, 'PIPER_IKFAST_NO_REACHABLE_LIFT_HEIGHT', tuple(start_joint_names))
            contact_position = np.asarray(contact_position, dtype=np.float64)
            drop = self.tool_fixed_drop_option({'release_position': contact_position, 'predrop_position': contact_position})
            candidates_to_check = self.tool_lift_displacement_candidates(normal, transport_direction=np.asarray(drop['release_position']) - contact_position) if displacement_candidates is None else displacement_candidates
            endpoint_mask = None
            endpoint_screen = getattr(self.planner, 'cartesian_line_endpoint_mask', None)
            for (index, (path_mode, delta)) in enumerate(candidates_to_check):
                if index == 1 and getattr(self.planner, 'robot_family', None) == 'piper' and callable(endpoint_screen):
                    endpoint_mask = profile_call('short_lift_endpoint_screen', endpoint_screen, start_joint_names, start_joint_positions, [contact_position + item[1] for item in candidates_to_check[1:]], quaternion)
                    increment_profile_count('short_lift_unreachable_endpoints', sum((not value for value in endpoint_mask)))
                if index > 0 and endpoint_mask is not None and (not endpoint_mask[index - 1]):
                    last_plan = PlannedTrajectory(False, 'CARTESIAN_LINE:ANALYTIC_CARTESIAN_IK_FAIL', self.planner.joint_names)
                    continue
                position = contact_position + delta
                last_plan = profile_call(cartesian_profile_name, self.tool_short_lift_query, start_joint_names, start_joint_positions, position, quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                if last_plan.success:
                    positions = np.asarray(last_plan.positions, dtype=np.float64)
                    endpoint_delta = float(np.max(np.abs(positions[-1] - positions[0])))
                    if endpoint_delta > PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD:
                        last_plan = PlannedTrajectory(False, 'PIPER_IKFAST_SHORT_LIFT_BRANCH_DISCONTINUITY', tuple(start_joint_names))
                        continue
                    return (last_plan, float(np.linalg.norm(delta)), position, delta, path_mode)
            return (last_plan, None, None, None, None)

        def set_obstacles(names, enabled):
            unique_names = tuple(dict.fromkeys((str(name) for name in names)))
            if not unique_names:
                return 0
            increment_profile_count('obstacle_state_update_items', len(unique_names))
            return profile_call('obstacle_state_updates', self.planner.set_obstacle_states, [(name, enabled) for name in unique_names])

        def set_obstacle(name, enabled):
            return set_obstacles((name,), enabled)

        def finish_profile(candidate=None, target_name=None, quaternion=None, trajectory=None, contact_trajectory=None):
            total_wall = time.perf_counter() - planning_started
            attributed = sum(profile_timings.values())
            profile_timings['unattributed_python_and_control'] = max(0.0, total_wall - attributed)
            profile_timings['total'] = total_wall
            profile_counts['attempt_records'] = len(attempts)
            attempts.append({'reason': 'suction_planning_profile', 'schema_version': 1, 'timing_seconds': dict(profile_timings), 'counts': dict(profile_counts), 'selected_candidate': int(candidate.source_index) if candidate is not None else None, 'selected_target': target_name})
            return (candidate, target_name, quaternion, trajectory, contact_trajectory, attempts)

        def planning_budget_exhausted():
            if label_collection:
                return False
            return bool(ACTIVE_SCENE_NAME == 'conveyor' and time.perf_counter() - planning_started >= self.args.suction_plan_total_timeout)

        def record_planning_budget():
            nonlocal planning_budget_recorded
            if planning_budget_recorded:
                return
            planning_budget_recorded = True
            attempts.append({'reason': 'suction_planning_budget_exhausted', 'budget_s': self.args.suction_plan_total_timeout, 'elapsed_s': time.perf_counter() - planning_started})
        scene_snapshot_started = time.perf_counter()
        actual_boxes = self.parcel_boxes() if ACTIVE_SCENE_NAME == 'conveyor' else []
        target_actual_boxes = [box for box in actual_boxes if box['name'] not in self.robot_released_parcels]
        visible_boxes_by_name = {box['name']: box for box in boxes}
        boxes_by_name = {box['name']: box for box in (*boxes, *actual_boxes)}
        collision_names = dict(getattr(self, 'planner_world_collision_names', {})) if ACTIVE_SCENE_NAME == 'conveyor' else {}
        if ACTIVE_SCENE_NAME == 'conveyor' and set(collision_names) != {box['name'] for box in actual_boxes}:
            collision_names = self.scene2_collision_name_map(actual_boxes)
        if ACTIVE_SCENE_NAME == 'conveyor':
            for actual in actual_boxes:
                collision_name = collision_names[actual['name']]
                boxes_by_name[collision_name] = {**actual, 'name': collision_name}
        add_profile_time('scene_state_snapshot', scene_snapshot_started)
        profile_counts['live_actual_boxes'] = len(actual_boxes)
        profile_counts['eligible_actual_boxes'] = len(target_actual_boxes)

        def associate(candidate):
            (target_name, surface_distance) = self.tool_associate_candidate(candidate, boxes, max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M if ACTIVE_SCENE_NAME == 'conveyor' else 0.02)
            actual_target = None
            actual_distance = None
            if ACTIVE_SCENE_NAME == 'conveyor':
                (actual_target, actual_distance) = self.tool_associate_candidate(candidate, target_actual_boxes, max_surface_distance_m=0.07 if not boxes else 0.06)
                if actual_target is not None:
                    return (collision_names[actual_target], actual_distance)
                return (None, actual_distance)
            if target_name is not None:
                return (target_name, surface_distance)
            return (None, surface_distance)
        if ACTIVE_SCENE_NAME == 'conveyor':
            ranking_candidates = candidates
            if piper_analytic_only and (not label_collection) and (preferred_candidate_source_index is not None) and (preferred_roll_index is not None):
                ranking_candidates = [candidate for candidate in candidates if int(candidate.source_index) == int(preferred_candidate_source_index)]
                profile_counts['committed_screening_candidates'] = len(ranking_candidates)
            if self.planner.robot_family == 'piper' and (not label_collection):
                from isaaclab_pipeline.candidate_reachability import reachable_candidate_ids
                reachable_ids = profile_call('analytic_endpoint_screening', reachable_candidate_ids, ranking_candidates, joint_positions)
                ranking_candidates = [candidate for candidate in ranking_candidates if candidate.source_index in reachable_ids and self.tool_candidate_quality(candidate)]
                attempts.append({'reason': 'analytic_screen_before_score_truncation', 'input_candidates': len(candidates), 'endpoint_reachable_candidates': len(ranking_candidates), 'path_and_collision_checks_required': True})
            candidate_ranking = profile_call('candidate_ranking', self.tool_rank_candidates, ranking_candidates, boxes, target_actual_boxes, len(boxes) if label_collection or self.planner.robot_family == 'piper' else SCENE2_PACKAGE_FALLBACK_LIMIT, max(5, math.ceil(label_candidate_limit / max(len(boxes), 1))) if label_collection else len(ranking_candidates) if self.planner.robot_family == 'piper' else 5, retain_angled_fallback=self.planner.robot_family == 'piper')
            ordered_candidates = candidate_ranking['ordered_candidates']
            required_target_by_candidate = candidate_ranking['required_target_by_candidate']
            target_plan_order = candidate_ranking['target_plan_order']
            if boxes:
                attempts.append({'selection_policy': 'highest_visible_rgbd_package_then_fallback', 'target_plan_order': target_plan_order, 'planning_candidate_limit': label_candidate_limit if label_collection else 5, 'execution_label_collection': label_collection, 'planning_candidate_count': len(ordered_candidates), 'visible_package_count': candidate_ranking['visible_package_count'], 'ignored_no_candidate_targets': candidate_ranking['ignored_no_candidate_targets'], 'package_fallback_limit': len(boxes) if label_collection or self.planner.robot_family == 'piper' else SCENE2_PACKAGE_FALLBACK_LIMIT, 'planning_budget_s': self.args.suction_plan_total_timeout})
                if not ordered_candidates:
                    attempts.append({'selection_policy': 'highest_visible_rgbd_package_then_fallback', 'reason': 'no_visible_package_has_suction_candidate'})
                    return finish_profile()
            else:
                attempts.append({'selection_policy': 'highest_visible_rgbd_package_then_fallback', 'reason': 'no_separable_rgbd_package_instances'})
                return finish_profile()
        else:
            ordered_candidates = candidates
            target_plan_order = []
        if ACTIVE_SCENE_NAME == 'conveyor' and preferred_candidate_source_index is not None:
            committed_target = required_target_by_candidate.get(preferred_candidate_source_index)
            if committed_target is None:
                preferred = next((item for item in candidates if int(item.source_index) == int(preferred_candidate_source_index)), None)
                if preferred is not None:
                    (committed_target, _) = self.tool_associate_candidate(preferred, boxes, max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M)
            ordered_candidates = [item for item in ordered_candidates if committed_target is not None and required_target_by_candidate.get(item.source_index) == committed_target]
            if preferred_roll_index is not None:
                ordered_candidates = [item for item in ordered_candidates if int(item.source_index) == int(preferred_candidate_source_index)]
            ordered_candidates = sorted(ordered_candidates, key=lambda item: (int(item.source_index) != int(preferred_candidate_source_index),))
            attempts.append({'selection_policy': 'committed_package_before_final_approach', 'committed_point_and_roll': preferred_roll_index is not None, 'committed_target': committed_target, 'preferred_candidate_source_index': int(preferred_candidate_source_index), 'preferred_roll_index': int(preferred_roll_index) if preferred_roll_index is not None else None})
        rule_transport_boxes = [visible_boxes_by_name[item['target']] for item in target_plan_order if item['target'] in visible_boxes_by_name]
        profile_counts['ordered_candidates'] = len(ordered_candidates)
        short_lift_validation_count = 0
        short_lift_validation_limit = label_candidate_limit if label_collection else 6
        transport_preflight_count = 0
        transport_preflight_limit = max(12, label_candidate_limit) if label_collection else 12
        dls_raycast_fallback = None
        transport_unverified_fallback = None
        deferred_quality_plan = None
        active_package_target = None
        active_package_planning_started = planning_started
        package_budget_recorded = set()
        package_reachability_cache = {}
        package_admitted_candidates = {}
        from isaaclab_pipeline.candidate_reachability import group_by_execution_target
        execution_candidate_groups = group_by_execution_target(ordered_candidates, associate)
        package_planning_budget_s = min(3.0, float(self.args.suction_plan_total_timeout))

        def package_planning_budget_exhausted():
            if label_collection:
                return False
            return bool(ACTIVE_SCENE_NAME == 'conveyor' and time.perf_counter() - active_package_planning_started >= package_planning_budget_s) and (not getattr(self, 'tool_batch_approach_ready', lambda : False)())

        def record_package_planning_budget():
            if active_package_target in package_budget_recorded:
                return
            package_budget_recorded.add(active_package_target)
            attempts.append({'reason': 'package_planning_budget_exhausted', 'target': active_package_target, 'budget_s': package_planning_budget_s, 'elapsed_s': time.perf_counter() - active_package_planning_started})
        for candidate in ordered_candidates:
            superseded = getattr(self, 'lookahead_search_superseded', None)
            if superseded is not None and superseded():
                attempts.append({'reason': 'superseded_by_fresh_rgbd', 'motion_authorized': False})
                return finish_profile()
            if label_collection and len(evaluated_label_candidates) >= label_candidate_limit and (best_validated_plan is not None):
                selected_attempt = best_validated_plan[-1]
                selected_attempt['selected'] = True
                selected_attempt['selected_after_label_collection'] = True
                return finish_profile(*best_validated_plan[:-1])
            increment_profile_count('candidates_examined')
            evaluated_label_candidates.add(int(candidate.source_index))
            candidate_package_target = required_target_by_candidate.get(candidate.source_index) if ACTIVE_SCENE_NAME == 'conveyor' else None
            if candidate_package_target != active_package_target:
                active_package_target = candidate_package_target
                active_package_planning_started = time.perf_counter()
            if package_planning_budget_exhausted():
                record_package_planning_budget()
                continue
            if planning_budget_exhausted():
                record_planning_budget()
                break
            if ACTIVE_SCENE_NAME == 'conveyor' and (not self.tool_candidate_quality(candidate)):
                attempts.append({'candidate': candidate.source_index, 'score': candidate.score, 'reason': 'low_normal_quality', 'normal_quality': candidate.normal_quality})
                continue
            (target_name, surface_distance) = profile_call('candidate_association', associate, candidate)
            if target_name is None:
                attempts.append({'candidate': candidate.source_index, 'reason': 'no_target_association', 'surface_distance_m': surface_distance})
                continue
            visible_target_name = None
            if ACTIVE_SCENE_NAME == 'conveyor':
                (visible_target_name, _) = profile_call('candidate_association', self.tool_associate_candidate, candidate, boxes, max_surface_distance_m=SCENE2_OBB_ASSOCIATION_MAX_SURFACE_DISTANCE_M)
            if ACTIVE_SCENE_NAME == 'conveyor' and visible_target_name != required_target_by_candidate.get(candidate.source_index):
                attempts.append({'candidate': candidate.source_index, 'target': target_name, 'visible_target': visible_target_name, 'required_target': required_target_by_candidate.get(candidate.source_index), 'reason': 'package_association_mismatch', 'surface_distance_m': surface_distance})
                continue
            if self.failed_extractions.blocked(boxes_by_name[target_name]):
                attempts.append({'candidate': candidate.source_index, 'target': target_name, 'reason': 'repeated_extraction_failure_same_geometry'})
                continue
            if not box_fits_xy_bounds(boxes_by_name[target_name], DROP_INTERIOR_MIN_B, DROP_INTERIOR_MAX_B):
                attempts.append({'candidate': candidate.source_index, 'target': target_name, 'reason': 'target_footprint_exceeds_drop_bin', 'surface_distance_m': surface_distance})
                continue
            if ACTIVE_SCENE_NAME == 'conveyor':
                reachability_key = target_name
                if reachability_key not in package_reachability_cache:
                    package_candidates = execution_candidate_groups[target_name]
                    package_reachability_cache[reachability_key] = {}
                    profile_counts['batch_ik_candidates_available'] = profile_counts.get('batch_ik_candidates_available', 0) + len(package_candidates)
                    package_pair_goals = [(item, roll_index, quaternion, self.tool_contact_goal(item)) for item in package_candidates for (roll_index, quaternion) in enumerate(item.orientations_wxyz)]
                    profile_counts['package_batch_pair_ik_poses'] = profile_counts.get('package_batch_pair_ik_poses', 0) + len(package_pair_goals)
                    pair_prefilter_obstacles = (target_name, *self.contact_approach_obstacle_names())
                    set_obstacles(pair_prefilter_obstacles, False)
                    try:
                        pair_ik_solver = self.planner.analytic_batch_continuous_goal_pairs if self.args.suction_ik_solver == 'analytic' else self.planner.batch_continuous_goal_pairs
                        package_pair_records = profile_call('package_batch_pair_ik', pair_ik_solver, joint_names, joint_positions, [item.pregrasp_m for (item, _, _, _) in package_pair_goals], [quaternion for (_, _, quaternion, _) in package_pair_goals], [standoff for (_, _, _, standoff) in package_pair_goals], [quaternion for (_, _, quaternion, _) in package_pair_goals])
                    except Exception as exc:
                        package_pair_records = []
                        attempts.append({'target': target_name, 'reason': 'package_batch_pair_ik_unavailable', 'candidate_count': len(package_candidates), 'pose_count': len(package_pair_goals), 'error': f'{type(exc).__name__}: {exc}'})
                    finally:
                        set_obstacles(pair_prefilter_obstacles, True)
                    for (goal_index, (item, roll_index, _, _)) in enumerate(package_pair_goals):
                        record = package_pair_records[goal_index] if goal_index < len(package_pair_records) else {'success': False, 'joint_positions': None, 'contact_joint_positions': None, 'solution_count': 0, 'continuity_cost': float('inf'), 'continuation_cost': float('inf'), 'ik_score': float('inf')}
                        package_reachability_cache[reachability_key][item.source_index, roll_index] = record
                    attempts.append({'target': target_name, 'reason': 'package_batch_pair_ik', 'candidate_count': len(package_candidates), 'pose_count': len(package_pair_goals), 'feasible_pose_count': sum((bool(record.get('success')) for record in package_pair_records)), 'ik_solver': self.args.suction_ik_solver, 'numeric_fallback_count': sum((bool(record.get('numeric_fallback')) for record in package_pair_records)), 'analytic_endpoint_solution_counts': [{'candidate': item.source_index, 'roll_index': roll_index, 'pregrasp_raw': record.get('analytic_solution_count'), 'contact_raw': record.get('analytic_continuation_solution_count'), 'pregrasp_collision_free': record.get('solution_count'), 'contact_collision_free': record.get('continuation_solution_count')} for ((item, roll_index, _, _), record) in zip(package_pair_goals, package_pair_records)], 'roll_policy': 'joint_continuity_ranked_axial_rolls'})
            if self.planner.robot_family == 'piper' and ACTIVE_SCENE_NAME == 'conveyor' and (not label_collection):
                from isaaclab_pipeline.candidate_reachability import admitted_candidate_ids
                if target_name not in package_admitted_candidates:
                    package_admitted_candidates[target_name] = self.tool_admitted_candidate_ids(execution_candidate_groups[target_name], package_reachability_cache[target_name])
                    attempts.append({'reason': 'top_five_after_collision_pair_screening', 'target': target_name, 'admitted_candidate_ids': sorted(package_admitted_candidates[target_name])})
                if candidate.source_index not in package_admitted_candidates[target_name]:
                    continue
            roll_order = list(enumerate(candidate.orientations_wxyz))
            if preferred_roll_index is not None:
                roll_order = [item for item in roll_order if item[0] == preferred_roll_index]
            if ACTIVE_SCENE_NAME == 'conveyor':
                contact_standoff_position = self.tool_contact_goal(candidate)
                reachability_key = target_name
                missing_rolls = [(roll_index, quaternion) for (roll_index, quaternion) in roll_order if (candidate.source_index, roll_index) not in package_reachability_cache[reachability_key]]
                if missing_rolls:
                    profile_counts['batch_pair_ik_cache_repair_poses'] = profile_counts.get('batch_pair_ik_cache_repair_poses', 0) + len(missing_rolls)
                    pair_prefilter_obstacles = (target_name, *self.contact_approach_obstacle_names())
                    set_obstacles(pair_prefilter_obstacles, False)
                    try:
                        pair_ik_solver = self.planner.analytic_batch_continuous_goal_pairs if self.args.suction_ik_solver == 'analytic' else self.planner.batch_continuous_goal_pairs
                        batch_records = profile_call('batch_pair_ik_cache_repair', pair_ik_solver, joint_names, joint_positions, [candidate.pregrasp_m] * len(missing_rolls), [item[1] for item in missing_rolls], [contact_standoff_position] * len(missing_rolls), [item[1] for item in missing_rolls])
                        for ((roll_index, _), record) in zip(missing_rolls, batch_records):
                            package_reachability_cache[reachability_key][candidate.source_index, roll_index] = record
                    except Exception as exc:
                        attempts.append({'target': target_name, 'candidate': candidate.source_index, 'reason': 'batch_pair_ik_unavailable', 'error': f'{type(exc).__name__}: {exc}'})
                        for (roll_index, _) in missing_rolls:
                            package_reachability_cache[reachability_key][candidate.source_index, roll_index] = {'success': False, 'joint_positions': None, 'contact_joint_positions': None, 'solution_count': 0, 'continuity_cost': float('inf'), 'continuation_cost': float('inf'), 'ik_score': float('inf')}
                    finally:
                        set_obstacles(pair_prefilter_obstacles, True)
                roll_order.sort(key=lambda item: (not package_reachability_cache[reachability_key][candidate.source_index, item[0]]['success'], not (preferred_roll_index is not None and int(candidate.source_index) == int(preferred_candidate_source_index) and (int(item[0]) == int(preferred_roll_index))), package_reachability_cache[reachability_key][candidate.source_index, item[0]].get('execution_time_score', package_reachability_cache[reachability_key][candidate.source_index, item[0]]['ik_score']), item[0]))
                attempts.append({'target': target_name, 'candidate': candidate.source_index, 'reason': 'axial_roll_ik_ranking', 'roll_order': [int(item[0]) for item in roll_order], 'ik_scores': {str(index): package_reachability_cache[reachability_key][candidate.source_index, index]['ik_score'] for (index, _) in roll_order}})
            feasible_rolls = []
            for (roll_index, quaternion) in roll_order:
                superseded = getattr(self, 'lookahead_search_superseded', None)
                if superseded is not None and superseded():
                    attempts.append({'reason': 'superseded_by_fresh_rgbd', 'motion_authorized': False})
                    return finish_profile()
                increment_profile_count('rolls_examined')
                if package_planning_budget_exhausted():
                    record_package_planning_budget()
                    break
                if planning_budget_exhausted():
                    record_planning_budget()
                    break
                reachability_record = None
                if ACTIVE_SCENE_NAME == 'conveyor':
                    reachability_key = target_name
                    reachability_record = package_reachability_cache[reachability_key].get((candidate.source_index, roll_index))
                    if reachability_record is None:
                        attempts.append({'target': target_name, 'candidate': candidate.source_index, 'roll_index': roll_index, 'reason': 'package_batch_pair_ik_cache_miss'})
                        continue
                if reachability_record is not None and (not reachability_record['success']):
                    increment_profile_count('rolls_rejected_by_lazy_pair_ik')
                    attempts.append({'candidate': candidate.source_index, 'score': candidate.score, 'target': target_name, 'surface_distance_m': surface_distance, 'roll_index': roll_index, 'planner_mode': 'lazy_pair_ik_prefilter', 'planner_success': False, 'planner_status': 'PAIR_IK_UNREACHABLE'})
                    continue
                reused_pregrasp_goal = reachability_record.get('joint_positions') if reachability_record is not None else None
                reused_contact_goal = reachability_record.get('contact_joint_positions') if reachability_record is not None else None
                attempt = {'candidate': candidate.source_index, 'score': candidate.score, 'target': target_name, 'surface_distance_m': surface_distance, 'roll_index': roll_index}
                set_obstacle(target_name, False)
                try:
                    pair_candidates = reachability_record.get('pair_candidates', []) if reachability_record is not None else []
                    if piper_analytic_only and pair_candidates:
                        trajectory = profile_call('pregrasp_interpolated_planning', self.planner.plan_joint_goal_candidates_interpolated, joint_names, joint_positions, [item['joint_positions'] for item in pair_candidates], minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                        selected_pair_index = next((int(item['selected_candidate_index']) for item in trajectory.ik_candidates or [] if 'selected_candidate_index' in item), None)
                        if selected_pair_index is not None:
                            selected_pair = pair_candidates[selected_pair_index]
                            reused_pregrasp_goal = selected_pair['joint_positions']
                            reused_contact_goal = selected_pair['contact_joint_positions']
                        planner_mode = 'ikfast_branch_batch_interpolated'
                    else:
                        trajectory = profile_call('pregrasp_interpolated_planning', self.planner.plan_pose_interpolated, joint_names, joint_positions, candidate.pregrasp_m, quaternion, candidate.tcp_contact_m, quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, selected_goal_positions=reused_pregrasp_goal)
                        planner_mode = 'interpolated_collision_checked'
                    interpolated_path_geometry = profile_call('pregrasp_path_metrics', self.planner.trajectory_tcp_path_geometry, trajectory) if trajectory.success else None
                    interpolated_efficiency = float(interpolated_path_geometry['efficiency']) if interpolated_path_geometry is not None else None
                    quality_fallback_requested = bool(interpolated_path_geometry is not None and tcp_path_needs_quality_fallback(interpolated_path_geometry['path_length_m'], interpolated_path_geometry['chord_length_m']))
                    quality_fallback_deferred = bool(quality_fallback_requested and piper_analytic_only and trajectory.success)
                    quality_fallback = bool(quality_fallback_requested and (not quality_fallback_deferred))
                    if not trajectory.success or quality_fallback:
                        increment_profile_count('pregrasp_trajopt_fallbacks')
                        checked_trajectory = trajectory
                        checked_contact_goal = reused_contact_goal
                        checked_planner_mode = planner_mode
                        reused_contact_goal = None
                        trajectory = profile_call('pregrasp_trajopt_fallback', self.planner.plan_pose_continuous, joint_names, joint_positions, candidate.pregrasp_m, quaternion, continuation_position=candidate.tcp_contact_m, continuation_quaternion_wxyz=quaternion)
                        planner_mode = 'ikfast_goal_trajopt_quality_fallback' if quality_fallback else 'ikfast_goal_trajopt_fallback' if piper_analytic_only else 'trajopt_fallback'
                        if quality_fallback and (not trajectory.success):
                            attempt['quality_optimization_failure'] = str(trajectory.status)
                            trajectory = checked_trajectory
                            reused_contact_goal = checked_contact_goal
                            planner_mode = checked_planner_mode
                finally:
                    set_obstacle(target_name, True)
                attempt.update({'planner_mode': planner_mode, 'planner_success': trajectory.success, 'planner_status': trajectory.status, 'interpolated_tcp_path_efficiency': interpolated_efficiency, 'interpolated_tcp_path_geometry': interpolated_path_geometry, 'trajopt_quality_fallback': quality_fallback, 'pregrasp_quality_fallback_requested': quality_fallback_requested, 'pregrasp_quality_fallback_deferred': quality_fallback_deferred, 'pregrasp_pair_ik_solution_reused': bool(reused_pregrasp_goal is not None), 'contact_pair_ik_solution_reused': bool(reused_contact_goal is not None)})
                if not trajectory.success:
                    attempts.append(attempt)
                    continue
                final_pregrasp_geometry = profile_call('final_pregrasp_path_metrics', self.planner.trajectory_tcp_path_geometry, trajectory)
                attempt['final_pregrasp_tcp_path_geometry'] = final_pregrasp_geometry
                if not self.tool_pregrasp_path_acceptable(final_pregrasp_geometry):
                    attempt.update({'planner_success': False, 'planner_status': 'REJECTED_INDIRECT_IK_BRANCH', 'reason': 'pregrasp_tcp_path_too_long', 'maximum_tcp_path_m': MAX_PREGRASP_TCP_PATH_M})
                    increment_profile_count('pregrasp_indirect_branches_rejected')
                    attempts.append(attempt)
                    continue
                contact_trajectory = None
                if ACTIVE_SCENE_NAME == 'conveyor':
                    contact_support_obstacles = self.contact_approach_obstacle_names()
                    contact_disabled_obstacles = (target_name, *contact_support_obstacles)
                    set_obstacles(contact_disabled_obstacles, False)
                    try:
                        contact_standoff_position = self.tool_contact_goal(candidate)
                        contact_trajectory = profile_call('contact_standoff_planning', self.planner.plan_cartesian_line_interpolated, trajectory.joint_names, trajectory.selected_goal, contact_standoff_position, quaternion, minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S, maximum_joint_speed_rad_s=min(0.65, self.args.interpolated_joint_speed), sample_spacing_m=0.005)
                        contact_endpoint_delta_rad = float(np.max(np.abs(np.asarray(reused_contact_goal, dtype=np.float64) - np.asarray(trajectory.selected_goal, dtype=np.float64)))) if reused_contact_goal is not None and trajectory.selected_goal is not None else None
                        if piper_analytic_only and (not contact_trajectory.success) and (reused_contact_goal is not None) and (contact_endpoint_delta_rad <= PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD):
                            contact_trajectory = profile_call('contact_analytic_endpoint_planning', self.planner.plan_pose_interpolated, trajectory.joint_names, trajectory.selected_goal, contact_standoff_position, quaternion, minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S, maximum_joint_speed_rad_s=min(0.65, self.args.interpolated_joint_speed), collision_sample_count=24, selected_goal_positions=reused_contact_goal)
                    finally:
                        set_obstacles(contact_disabled_obstacles, True)
                    attempt.update({'contact_planner_success': contact_trajectory.success, 'contact_planner_status': contact_trajectory.status, 'contact_standoff_position_m': contact_standoff_position, 'contact_pair_max_joint_delta_rad': contact_endpoint_delta_rad, 'contact_endpoint_fallback_rejected': bool(piper_analytic_only and (not contact_trajectory.success) and (contact_endpoint_delta_rad is not None) and (contact_endpoint_delta_rad > PIPER_MAX_CONTACT_ENDPOINT_DELTA_RAD))})
                    if not contact_trajectory.success:
                        attempt['contact_execution_mode'] = 'analytic_contact_unavailable' if piper_analytic_only else 'dls_raycast_fallback'
                        attempt['selected'] = False
                        attempts.append(attempt)
                        fallback_cost = -float(candidate.selection_score) + 0.02 * float(roll_index)
                        if not piper_analytic_only and (dls_raycast_fallback is None or fallback_cost < dls_raycast_fallback[0]):
                            dls_raycast_fallback = (fallback_cost, candidate, target_name, quaternion, trajectory, attempt)
                        continue
                    if transport_preflight_count >= transport_preflight_limit:
                        attempt.update({'transport_preflight_success': False, 'transport_preflight_status': 'BUDGET_EXHAUSTED'})
                        attempts.append(attempt)
                        continue
                    if not self.tool_prepare_contact(candidate, target_name, contact_trajectory, attempt):
                        attempts.append(attempt)
                        continue
                    if self.tool_defer_loaded_preflight(candidate, target_name, contact_trajectory, attempt):
                        attempts.append(attempt)
                        return finish_profile(candidate, target_name, quaternion, trajectory, contact_trajectory)
                    transport_preflight_count += 1
                    transport_preflight_started = time.perf_counter()
                    piper_lift_preflight = None
                    if piper_analytic_only:
                        disabled = (target_name, *self.lift_contact_obstacle_names())
                        set_obstacles(disabled, False)
                        try:
                            piper_lift_preflight = plan_piper_short_lift(contact_trajectory.joint_names, contact_trajectory.selected_goal, candidate.tcp_contact_m, candidate.normal, quaternion, 'short_lift_before_transport_preflight')
                        finally:
                            set_obstacles(disabled, True)
                        if not piper_lift_preflight[0].success:
                            attempt.update({'short_lift_validation_success': False, 'short_lift_validation_status': piper_lift_preflight[0].status})
                            attempts.append(attempt)
                            continue
                    drop_geometry_started = time.perf_counter()
                    predicted_transport_position = np.asarray(candidate.tcp_contact_m, dtype=np.float64) + np.asarray(candidate.normal, dtype=np.float64) * LIFT_HEIGHT_M
                    predicted_transport_position[2] = max(float(predicted_transport_position[2]), self.transport_clearance_tcp_z)
                    predicted_transport_position[0] = min(float(predicted_transport_position[0]), 0.68)
                    if piper_lift_preflight is not None:
                        predicted_transport_position = np.asarray(piper_lift_preflight[2]).copy()
                        attempt['planned_lift_height_m'] = piper_lift_preflight[1]
                        attempt['planned_lift_delta_m'] = piper_lift_preflight[3]
                        attempt['transport_pose_source'] = 'validated_analytic_lift_endpoint'
                    predicted_target_box = dict(boxes_by_name[target_name])
                    predicted_target_box['center'] = (np.asarray(predicted_target_box['center'], dtype=np.float64) + predicted_transport_position - np.asarray(candidate.tcp_contact_m, dtype=np.float64)).tolist()
                    planner_boxes = [boxes_by_name[name] for name in sorted(set(collision_names.values())) if name != target_name and name in boxes_by_name]
                    planner_boxes.append(predicted_target_box)
                    try:
                        if piper_analytic_only:
                            contract = self._scene2_early_drop_contract(target_name, boxes_by_name[target_name], candidate.tcp_contact_m, predicted_transport_position, self.tool_release_orientations([0.0, 0.0, 1.0])[0])
                            predicted_drop_target = contract['target']
                            predicted_drop_options = contract['options']
                            attempt['drop_geometry_contract'] = 'execution_fixed_conveyor'
                        else:
                            predicted_drop_target = choose_drop_target(planner_boxes, target_name, predicted_transport_position, DROP_INTERIOR_MIN_B, DROP_INTERIOR_MAX_B, predrop_clearance_m=self.drop_predrop_clearance, minimum_release_tcp_z=SCENE2_BELT_TOP_Z_M + 0.01, support_floor_z=SCENE2_BELT_TOP_Z_M)
                            ranked_predicted_drop_options = sorted(predicted_drop_target['alternatives'], key=lambda option: float(np.linalg.norm(np.asarray(option['predrop_position'][:2], dtype=np.float64))))
                            predicted_drop_options = self._scene2_cached_drop_options(self.tool_fixed_drop_option(ranked_predicted_drop_options[0]))
                    except Exception as exc:
                        predicted_drop_options = []
                        attempt['transport_preflight_exception'] = f'{type(exc).__name__}: {exc}'
                    add_profile_time('drop_target_geometry', drop_geometry_started)
                    rule_started = time.perf_counter()
                    if predicted_drop_options:
                        visible_rule_target = visible_boxes_by_name[visible_target_name]
                        short_lift_position = np.asarray(candidate.tcp_contact_m, dtype=np.float64) + np.asarray(candidate.normal, dtype=np.float64) * LIFT_HEIGHT_M
                        if piper_lift_preflight is not None:
                            short_lift_position = np.asarray(piper_lift_preflight[2]).copy()
                        rule_preflight = self.tool_transport_rule_preflight(candidate.tcp_contact_m, candidate.normal, short_lift_position, predicted_transport_position, visible_rule_target, rule_transport_boxes, predicted_drop_options[0], DROP_INTERIOR_MIN_B, DROP_INTERIOR_MAX_B, SCENE2_BELT_TOP_Z_M, minimum_normal_z=SCENE2_TOP_FACING_NORMAL_Z, minimum_short_lift_z_m=MIN_PHYSICAL_LIFT_M, direct_release=piper_analytic_only, require_highest=not piper_analytic_only)
                    else:
                        rule_preflight = {'success': False, 'status': 'RULE_NO_DROP_OPTION', 'failed_checks': ['drop_option']}
                    add_profile_time('rule_transport_preflight', rule_started)
                    attempt['rule_transport_preflight'] = rule_preflight
                    attempt['visible_rule_target'] = visible_target_name
                    attempt['collision_target'] = target_name
                    if rule_preflight['success'] and (not label_collection):
                        if piper_analytic_only:
                            lift_validation_disabled_obstacles = (target_name, *self.lift_contact_obstacle_names())
                            set_obstacles(lift_validation_disabled_obstacles, False)
                            try:
                                (lift_validation, planned_lift_height_m, short_lift_position, planned_lift_delta_m, planned_lift_mode) = piper_lift_preflight
                            finally:
                                set_obstacles(lift_validation_disabled_obstacles, True)
                            attempt.update({'short_lift_validation_success': lift_validation.success, 'short_lift_validation_status': lift_validation.status, 'short_lift_ik_solver': 'piper_ikfast', 'planned_lift_height_m': planned_lift_height_m, 'planned_lift_delta_m': planned_lift_delta_m, 'planned_lift_mode': planned_lift_mode})
                            if not lift_validation.success:
                                attempts.append(attempt)
                                continue
                            if self.args.piper_precommit_delivery:
                                complete = profile_call('complete_loaded_route_preflight', self.preflight_scene2_complete_route, contact_trajectory.joint_names, contact_trajectory.selected_goal, target_name, short_lift_position, quaternion, predicted_drop_options, candidate.normal)
                                attempt['complete_loaded_route_preflight'] = {key: value for (key, value) in complete.items() if key != 'prepared_route'}
                                if not complete['ok']:
                                    attempts.append(attempt)
                                    continue
                                contact_trajectory.prepared_loaded_route = complete
                                planned_lift_delta_m = np.asarray(complete['lift_delta_m'])
                                planned_lift_height_m = float(np.linalg.norm(planned_lift_delta_m))
                                attempt.update(planned_lift_delta_m=planned_lift_delta_m, planned_lift_height_m=planned_lift_height_m)
                            else:
                                from isaaclab_pipeline.extraction_routes import attached_lift_probe
                                probe = profile_call('rule_attached_lift_probe', attached_lift_probe, self.planner, contact_trajectory.joint_names, contact_trajectory.selected_goal, short_lift_position, quaternion, target_name, self.args.interpolated_joint_speed, disabled_obstacles=self.lift_contact_obstacle_names())
                                fallbacks = []
                                retries = [item for item in self.tool_lift_displacement_candidates(candidate.normal) if item[0] != 'surface_normal'][:4]
                                while not probe['success'] and retries:
                                    set_obstacles(lift_validation_disabled_obstacles, False)
                                    try:
                                        alternate = plan_piper_short_lift(contact_trajectory.joint_names, contact_trajectory.selected_goal, candidate.tcp_contact_m, candidate.normal, quaternion, 'short_lift_payload_fallback', displacement_candidates=retries)
                                    finally:
                                        set_obstacles(lift_validation_disabled_obstacles, True)
                                    if not alternate[0].success:
                                        break
                                    alternate_probe = profile_call('rule_attached_lift_probe_fallback', attached_lift_probe, self.planner, contact_trajectory.joint_names, contact_trajectory.selected_goal, alternate[2], quaternion, target_name, self.args.interpolated_joint_speed, disabled_obstacles=self.lift_contact_obstacle_names())
                                    fallbacks.append({'mode': alternate[4], 'delta_m': alternate[3], **alternate_probe})
                                    retries = [item for item in retries if not np.allclose(np.asarray(item[1]), alternate[3], atol=1e-06)]
                                    if alternate_probe['success']:
                                        probe = alternate_probe
                                        (lift_validation, planned_lift_height_m, short_lift_position, planned_lift_delta_m, planned_lift_mode) = alternate
                                        attempt.update(short_lift_validation_status=lift_validation.status, planned_lift_height_m=planned_lift_height_m, planned_lift_delta_m=planned_lift_delta_m, planned_lift_mode=planned_lift_mode)
                                attempt['rule_attached_lift_probe'] = probe
                                attempt['rule_attached_lift_probe_fallbacks'] = fallbacks
                                if not probe['success']:
                                    attempts.append(attempt)
                                    continue
                        increment_profile_count('rule_transport_fast_path_accepts')
                        final_efficiency = profile_call('final_path_metrics', self.planner.trajectory_tcp_path_efficiency, trajectory)
                        selection_scoring_started = time.perf_counter()
                        selected_goal = trajectory.selected_goal
                        joint_travel = float(np.linalg.norm(np.asarray(selected_goal, dtype=np.float64) - np.asarray(joint_positions, dtype=np.float64))) if selected_goal is not None else float('inf')
                        ik_records = trajectory.ik_candidates or []
                        minimum_margin = float(ik_records[0].get('minimum_joint_limit_margin_rad', 0.0)) if ik_records else 0.0
                        canonical_roll_distance = min(roll_index, len(candidate.orientations_wxyz) - roll_index)
                        roll_preference_penalty = 0.02 * canonical_roll_distance
                        roll_cost = float(final_efficiency) + 0.03 * joint_travel + 0.2 * max(0.0, 0.12 - minimum_margin) + roll_preference_penalty
                        add_profile_time('selection_scoring', selection_scoring_started)
                        attempt.update({'transport_preflight_success': True, 'transport_preflight_status': 'RULE_CLEARANCE_FAST_PATH', 'transport_preflight_target_tcp_m': predicted_transport_position, 'transport_ik_skipped': True, 'predrop_ik_skipped': True, 'short_lift_validation_success': True, 'short_lift_validation_status': lift_validation.status if piper_analytic_only else 'RULE_HIGHEST_TOP_FACING_VERTICAL_CLEARANCE', 'attached_transport_preflight': bool(piper_analytic_only and self.args.piper_precommit_delivery), 'attached_transport_preflight_status': 'COMPLETE_ROUTE_RECHECK_AT_MEASURED_STATE' if piper_analytic_only and self.args.piper_precommit_delivery else 'DEFERRED_TO_MEASURED_ATTACHED_STATE', 'contact_execution_mode': 'rule_clearance_then_actual_state_collision_check', 'final_tcp_path_efficiency': float(final_efficiency), 'joint_travel_rad': joint_travel, 'minimum_joint_limit_margin_rad': minimum_margin, 'canonical_roll_distance': canonical_roll_distance, 'roll_preference_penalty': roll_preference_penalty, 'roll_selection_cost': roll_cost, 'selected': True, 'early_accept_rule_transport_fast_path': True})
                        attempts.append(attempt)
                        return finish_profile(candidate, target_name, quaternion, trajectory, contact_trajectory)
                    transport_preflight_records = []
                    transport_preflight_pairs = []
                    transport_drop_quaternions = [tuple(option['drop_quaternion_wxyz']) for option in predicted_drop_options] if piper_analytic_only else self.tool_release_orientations([0.0, 0.0, 1.0])[:1]
                    for (drop_roll_index, drop_quaternion) in enumerate(transport_drop_quaternions):
                        if piper_lift_preflight is not None:
                            transport_joints = self.planner.torch.as_tensor(np.asarray(piper_lift_preflight[0].selected_goal)[None], device=self.planner.tensor_args.device)
                            transport_records = [{'source': 'validated_analytic_lift_endpoint'}]
                        else:
                            (_, transport_joints, transport_records) = profile_call('transport_ik', self.planner.solve_continuous_goal, contact_trajectory.joint_names, contact_trajectory.selected_goal, predicted_transport_position, drop_quaternion)
                        if transport_joints is None:
                            transport_preflight_records.append({'drop_roll_index': drop_roll_index, 'transport_ik_success': False, 'transport_ik_candidates': len(transport_records)})
                            continue
                        transport_joint_values = transport_joints[0].detach().cpu().numpy().astype(float)
                        transport_joint_travel = float(np.linalg.norm(transport_joint_values - np.asarray(contact_trajectory.selected_goal, dtype=np.float64)))
                        for (option_index, option) in enumerate(predicted_drop_options):
                            if piper_analytic_only and option_index != drop_roll_index:
                                continue
                            (_, predrop_joints, predrop_records) = profile_call('predrop_ik', self.planner.solve_continuous_goal, contact_trajectory.joint_names, transport_joint_values, option['predrop_position'], drop_quaternion, **{'continuation_position': option['release_position'], 'continuation_quaternion_wxyz': drop_quaternion} if piper_analytic_only else {})
                            record = {'drop_roll_index': drop_roll_index, 'drop_option_index': option_index, 'transport_ik_success': True, 'transport_ik_candidates': len(transport_records), 'predrop_ik_success': predrop_joints is not None, 'predrop_ik_candidates': len(predrop_records), 'transport_joint_travel_rad': transport_joint_travel}
                            if predrop_joints is not None:
                                predrop_joint_values = predrop_joints[0].detach().cpu().numpy().astype(float)
                                predrop_joint_travel = float(np.linalg.norm(predrop_joint_values - transport_joint_values))
                                pair_cost = transport_joint_travel + predrop_joint_travel
                                record['predrop_joint_travel_rad'] = predrop_joint_travel
                                record['transport_predrop_joint_cost_rad'] = pair_cost
                                transport_preflight_pairs.append((pair_cost, option_index, drop_roll_index, tuple(drop_quaternion), transport_joint_values.tolist(), predrop_joint_values.tolist()))
                            transport_preflight_records.append(record)
                    transport_preflight_success = bool(transport_preflight_pairs)
                    selected_transport_pairs = sorted(transport_preflight_pairs, key=lambda item: (not predicted_drop_options[item[1]].get('predrop_camera_clear', False), item[0]))
                    if not piper_analytic_only:
                        selected_transport_pairs = selected_transport_pairs[:1]
                    attempt.update({'transport_preflight_success': transport_preflight_success, 'transport_preflight_wall_s': time.perf_counter() - transport_preflight_started, 'transport_preflight_target_tcp_m': predicted_transport_position, 'transport_preflight_records': transport_preflight_records, 'transport_preflight_selected_pairs': [{'joint_cost_rad': pair_cost, 'drop_option_index': option_index, 'drop_roll_index': drop_roll_index} for (pair_cost, option_index, drop_roll_index, _, _, _) in selected_transport_pairs]})
                    if not transport_preflight_success:
                        attempt['contact_execution_mode'] = 'actual_state_transport_replan'
                        fallback_cost = -float(candidate.selection_score) + 0.02 * float(roll_index)
                        if not piper_analytic_only and (transport_unverified_fallback is None or fallback_cost < transport_unverified_fallback[0]):
                            transport_unverified_fallback = (fallback_cost, candidate, target_name, quaternion, trajectory, contact_trajectory, attempt)
                        attempts.append(attempt)
                        continue
                    if short_lift_validation_count >= short_lift_validation_limit:
                        attempt.update({'short_lift_validation_success': False, 'short_lift_validation_status': 'BUDGET_EXHAUSTED'})
                        attempts.append(attempt)
                        continue
                    short_lift_validation_count += 1
                    lift_validation_obstacles = self.lift_contact_obstacle_names()
                    lift_validation_disabled_obstacles = (*lift_validation_obstacles, target_name)
                    set_obstacles(lift_validation_disabled_obstacles, False)
                    short_lift_validation_started = time.perf_counter()
                    try:
                        if piper_analytic_only:
                            (lift_validation, planned_lift_height_m, candidate_lift_position, planned_lift_delta_m, _) = piper_lift_preflight
                        else:
                            planned_lift_height_m = LIFT_HEIGHT_M
                            candidate_lift_position = np.asarray(candidate.tcp_contact_m, dtype=np.float64) + np.asarray(candidate.normal, dtype=np.float64) * planned_lift_height_m
                            planned_lift_delta_m = candidate_lift_position - np.asarray(candidate.tcp_contact_m, dtype=np.float64)
                            lift_validation = profile_call('short_lift_planning', self.planner.plan_pose_interpolated, contact_trajectory.joint_names, contact_trajectory.selected_goal, candidate_lift_position, quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=min(0.55, self.args.interpolated_joint_speed), collision_sample_count=24)
                    finally:
                        set_obstacles(lift_validation_disabled_obstacles, True)
                    attempt.update({'short_lift_validation_success': lift_validation.success, 'short_lift_validation_status': lift_validation.status, 'short_lift_validation_wall_s': time.perf_counter() - short_lift_validation_started, 'planned_lift_height_m': planned_lift_height_m, 'planned_lift_delta_m': planned_lift_delta_m})
                    if not lift_validation.success:
                        attempts.append(attempt)
                        continue
                    attached_preflight = False
                    attached_drop_plan = None
                    attached_preflight_started = time.perf_counter()
                    attached_drop_options = [{**predicted_drop_options[option_index], 'drop_roll_index': drop_roll_index, 'drop_quaternion_wxyz': tuple(drop_quaternion)} for (_, option_index, drop_roll_index, drop_quaternion, transport_joint_values, predrop_joint_values) in selected_transport_pairs]
                    for (option, pair) in zip(attached_drop_options, selected_transport_pairs):
                        option['transport_joint_positions'] = pair[4]
                        option['predrop_joint_positions'] = pair[5]
                    lift_preflight_obstacles = [name for name in self.lift_contact_obstacle_names() if name != target_name]
                    set_obstacles(lift_preflight_obstacles, False)
                    try:
                        attached_preflight = profile_call('attach_object', self.planner.attach_object, contact_trajectory.joint_names, contact_trajectory.selected_goal, target_name)
                        if attached_preflight:
                            set_obstacle(target_name, False)
                            if piper_analytic_only:
                                extraction = profile_call('attached_extraction_preflight', self.planner.plan_contact_escape_interpolated, contact_trajectory.joint_names, contact_trajectory.selected_goal, candidate_lift_position, quaternion, target_name=target_name, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                                attempt['attached_extraction_status'] = extraction.status
                                attempt['contact_escape_check'] = self.planner.last_contact_escape_report
                                if not extraction.success:
                                    from isaaclab_pipeline.extraction_routes import workspace_lift_displacements
                                    (extraction_start, _) = self.planner.tcp_pose(contact_trajectory.joint_names, contact_trajectory.selected_goal)
                                    fallback_records = []
                                    for delta in [np.array([0.0, 0.0, 0.12]), *workspace_lift_displacements(extraction_start)]:
                                        alternate = np.asarray(extraction_start) + delta
                                        extraction = profile_call('attached_extraction_preflight', self.planner.plan_contact_escape_interpolated, contact_trajectory.joint_names, contact_trajectory.selected_goal, alternate, quaternion, target_name=target_name, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                                        fallback_records.append({'delta_m': delta.tolist(), 'status': extraction.status, 'contact_escape_check': self.planner.last_contact_escape_report})
                                        if extraction.success:
                                            candidate_lift_position = alternate
                                            predicted_transport_position = alternate
                                            attempt.update(planned_lift_delta_m=delta.tolist(), planned_lift_height_m=float(np.linalg.norm(delta)), attached_extraction_status=extraction.status, contact_escape_check=self.planner.last_contact_escape_report)
                                            break
                                    attempt['extraction_direction_fallbacks'] = fallback_records
                                if not extraction.success:
                                    attempts.append(attempt)
                                    continue
                                lift_validation = extraction
                            set_obstacles(lift_preflight_obstacles, True)
                            attached_drop_plan = profile_call('attached_drop_planning', self._plan_drop_from_predicted_lift, contact_trajectory.joint_names, contact_trajectory.selected_goal, predicted_transport_position, quaternion, tuple(self.tool_release_orientations([0.0, 0.0, 1.0])[0]), attached_drop_options, predicted_lift_joint_positions=lift_validation.selected_goal)
                    finally:
                        if attached_preflight:
                            profile_call('detach_object', self.planner.detach_object)
                        set_obstacles((target_name, *lift_preflight_obstacles), True)
                    attached_preflight_success = drop_plan_is_trackable(attached_drop_plan)
                    attempt.update({'attached_transport_preflight': True, 'attached_transport_preflight_wall_s': time.perf_counter() - attached_preflight_started, 'attached_transport_preflight_attach_success': attached_preflight, 'neighbor_collisions_restored_after_extraction': True, 'attached_transport_preflight_success': attached_preflight_success, 'attached_transport_preflight_status': attached_drop_plan['status'] if attached_drop_plan is not None else 'ATTACH_FAILED', 'attached_transport_preflight_attempts': attached_drop_plan['attempts'] if attached_drop_plan is not None else [], 'attached_drop_planning_profile': attached_drop_plan.get('planning_profile') if attached_drop_plan is not None else None})
                    if not attached_preflight_success:
                        high_curvature_preflight = bool(attached_drop_plan and str(attached_drop_plan['status']).startswith('HIGH_CURVATURE_FALLBACK:'))
                        attempt['high_curvature_preflight_rejected'] = high_curvature_preflight
                        if not high_curvature_preflight:
                            attempt['contact_execution_mode'] = 'actual_state_transport_replan'
                            fallback_cost = -float(candidate.selection_score) + 0.02 * float(roll_index)
                            if not piper_analytic_only and (transport_unverified_fallback is None or fallback_cost < transport_unverified_fallback[0]):
                                transport_unverified_fallback = (fallback_cost, candidate, target_name, quaternion, trajectory, contact_trajectory, attempt)
                        attempts.append(attempt)
                        continue
                final_efficiency = profile_call('final_path_metrics', self.planner.trajectory_tcp_path_efficiency, trajectory)
                selection_scoring_started = time.perf_counter()
                selected_goal = trajectory.selected_goal
                joint_travel = float(np.linalg.norm(np.asarray(selected_goal, dtype=np.float64) - np.asarray(joint_positions, dtype=np.float64))) if selected_goal is not None else float('inf')
                ik_records = trajectory.ik_candidates or []
                minimum_margin = float(ik_records[0].get('minimum_joint_limit_margin_rad', 0.0)) if ik_records else 0.0
                roll_cost = float(final_efficiency) + 0.03 * joint_travel + 0.2 * max(0.0, 0.12 - minimum_margin)
                canonical_roll_distance = min(roll_index, len(candidate.orientations_wxyz) - roll_index)
                roll_preference_penalty = 0.02 * canonical_roll_distance
                roll_cost += roll_preference_penalty
                add_profile_time('selection_scoring', selection_scoring_started)
                attempt.update({'final_tcp_path_efficiency': float(final_efficiency), 'joint_travel_rad': joint_travel, 'minimum_joint_limit_margin_rad': minimum_margin, 'canonical_roll_distance': canonical_roll_distance, 'roll_preference_penalty': roll_preference_penalty, 'roll_selection_cost': roll_cost, 'selected': False})
                attempts.append(attempt)
                feasible_rolls.append((roll_cost, quaternion, trajectory, contact_trajectory, attempt))
                if ACTIVE_SCENE_NAME == 'conveyor':
                    attempt['early_accept_first_fully_validated_roll'] = True
                    break
                if minimum_margin >= 0.25 and (final_efficiency <= 1.15 or (roll_index == 0 and final_efficiency <= 2.1)):
                    attempt['early_accept_quality_solution'] = True
                    break
            if feasible_rolls:
                (selected_roll_cost, quaternion, trajectory, contact_trajectory, selected_attempt) = min(feasible_rolls, key=lambda item: item[0])
                if label_collection:
                    if best_validated_plan is None:
                        best_validated_plan = (candidate, target_name, quaternion, trajectory, contact_trajectory, selected_attempt)
                    continue
                if selected_attempt.get('pregrasp_quality_fallback_deferred'):
                    if deferred_quality_plan is None or selected_roll_cost < deferred_quality_plan[0]:
                        deferred_quality_plan = (selected_roll_cost, candidate, target_name, quaternion, trajectory, contact_trajectory, selected_attempt)
                    selected_attempt['deferred_for_more_direct_candidate'] = True
                    continue
                selected_attempt['selected'] = True
                return finish_profile(candidate, target_name, quaternion, trajectory, contact_trajectory)
        if best_validated_plan is not None:
            selected_attempt = best_validated_plan[-1]
            selected_attempt['selected'] = True
            selected_attempt['selected_after_label_collection'] = True
            return finish_profile(*best_validated_plan[:-1])
        if deferred_quality_plan is not None:
            (_, candidate, target_name, quaternion, trajectory, contact_trajectory, selected_attempt) = deferred_quality_plan
            selected_attempt['selected'] = True
            selected_attempt['selected_as_deferred_quality_fallback'] = True
            return finish_profile(candidate, target_name, quaternion, trajectory, contact_trajectory)
        if transport_unverified_fallback is not None:
            (_, candidate, target_name, quaternion, trajectory, contact_trajectory, selected_attempt) = transport_unverified_fallback
            selected_attempt['selected'] = True
            selected_attempt['selected_as_transport_unverified_fallback'] = True
            return finish_profile(candidate, target_name, quaternion, trajectory, contact_trajectory)
        if dls_raycast_fallback is not None:
            (_, candidate, target_name, quaternion, trajectory, selected_attempt) = dls_raycast_fallback
            selected_attempt['selected'] = True
            selected_attempt['selected_as_fallback'] = True
            return finish_profile(candidate, target_name, quaternion, trajectory, None)
        return finish_profile()

    def _candidate_transit(self, candidates, boxes, joint_names, joint_positions, prepared_selected=None, require_complete=False):
        if prepared_selected is not None:
            return (None, None, None, joint_positions, {'enabled': False, 'mode': 'lookahead_full_plan_reused'})
        overlap_transit = None
        selected_transit_candidate = None
        selected_transit_roll_index = None
        planning_joint_positions = joint_positions
        overlap_record = {'enabled': False, 'mode': 'stationary_planning', 'target_tcp_m': None}
        if ACTIVE_SCENE_NAME == 'conveyor':
            transit_execution_boxes = [box for box in self.parcel_boxes() if box['name'] not in self.robot_released_parcels]
            transit_ranking_candidates = candidates
            if self.planner.robot_family == 'piper':
                from isaaclab_pipeline.candidate_reachability import reachable_candidate_ids
                reachable_ids = reachable_candidate_ids(candidates, joint_positions)
                transit_ranking_candidates = [item for item in candidates if item.source_index in reachable_ids and self.tool_candidate_quality(item)]
            transit_ranking = self.tool_rank_candidates(transit_ranking_candidates, boxes, transit_execution_boxes, len(boxes) if self.planner.robot_family == 'piper' else SCENE2_PACKAGE_FALLBACK_LIMIT, len(transit_ranking_candidates) if self.planner.robot_family == 'piper' else 5)
            transit_candidates = transit_ranking['ordered_candidates']
            transit_required_target = transit_ranking['required_target_by_candidate']
        else:
            transit_candidates = candidates
            transit_required_target = {}
        if ACTIVE_SCENE_NAME == 'conveyor' and transit_candidates and (prepared_selected is None) and (not self.args.return_home_between_picks) and (not self.args.disable_perception_transit):
            transit_planning_started = time.perf_counter()
            from isaaclab_pipeline.lookahead import bounded_candidates_per_target
            transit_batch_candidates = bounded_candidates_per_target(transit_candidates, transit_required_target, per_target_limit=5)
            transit_pose_goals = [(candidate_rank, item, roll_index, quaternion) for (candidate_rank, item) in enumerate(transit_batch_candidates) for (roll_index, quaternion) in enumerate(item.orientations_wxyz)]
            if self.planner.robot_family == 'piper' and self.args.suction_ik_solver == 'analytic':
                transit_contact_positions = [self.tool_contact_goal(item) for (_, item, _, _) in transit_pose_goals]
                transit_groups = {}
                for (index, (_, item, _, _)) in enumerate(transit_pose_goals):
                    (actual_target, _) = self.tool_associate_candidate(item, transit_execution_boxes, max_surface_distance_m=0.07 if not boxes else 0.06)
                    collision_name = self.planner_world_collision_names.get(actual_target)
                    if collision_name is not None:
                        transit_groups.setdefault(collision_name, []).append(index)
                transit_pose_solutions = [{'success': False} for _ in transit_pose_goals]
                for (collision_name, indices) in transit_groups.items():
                    transit_prefilter_obstacles = tuple(dict.fromkeys([collision_name, *self.contact_approach_obstacle_names()]))
                    self.planner.set_obstacle_states([(name, False) for name in transit_prefilter_obstacles])
                    try:
                        solutions = self.planner.analytic_batch_continuous_goal_pairs(joint_names, joint_positions, [transit_pose_goals[i][1].pregrasp_m for i in indices], [transit_pose_goals[i][3] for i in indices], [transit_contact_positions[i] for i in indices], [transit_pose_goals[i][3] for i in indices], fallback_to_numerical=False)
                        for (i, solution) in zip(indices, solutions):
                            transit_pose_solutions[i] = solution
                    finally:
                        self.planner.set_obstacle_states([(name, True) for name in transit_prefilter_obstacles])
            else:
                transit_pose_solutions = self.planner.batch_pose_solutions(joint_names, joint_positions, [item.pregrasp_m for (_, item, _, _) in transit_pose_goals], [quaternion for (_, _, _, quaternion) in transit_pose_goals])
            ranked_transit_goals = sorted(((*goal, record) for (goal, record) in zip(transit_pose_goals, transit_pose_solutions) if record['success']), key=lambda item: (item[0], float(item[4].get('execution_time_score', item[4].get('continuity_cost', float('inf')))), item[2]))
            transit_roll_attempts = []
            for (candidate_rank, transit_candidate, transit_roll_index, transit_quaternion, transit_roll_record) in ranked_transit_goals[:8]:
                superseded = getattr(self, 'lookahead_search_superseded', None)
                if superseded is not None and superseded():
                    break
                transit_target = np.asarray(transit_candidate.pregrasp_m, dtype=np.float64)
                if self.planner.robot_family == 'piper' and self.args.suction_ik_solver == 'analytic':
                    transit_plan = self.planner.plan_joint_goal_candidates_interpolated(joint_names, joint_positions, [item['joint_positions'] for item in transit_roll_record.get('pair_candidates', [transit_roll_record])], minimum_duration_s=max(0.0, float(self.args.perception_transit_seconds)), maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                else:
                    transit_plan = self.planner.plan_pose_interpolated(joint_names, joint_positions, transit_target, transit_quaternion, minimum_duration_s=max(0.0, float(self.args.perception_transit_seconds)), maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, selected_goal_positions=transit_roll_record['joint_positions'])
                transit_attempt = {'candidate_rank': int(candidate_rank), 'candidate_source_index': int(transit_candidate.source_index), 'candidate_score': float(transit_candidate.score), 'roll_index': int(transit_roll_index), 'continuity_cost': float(transit_roll_record.get('continuity_cost', float('inf'))), 'planner_success': bool(transit_plan.success), 'planner_status': transit_plan.status}
                if transit_plan.success:
                    transit_geometry = self.planner.trajectory_tcp_path_geometry(transit_plan)
                    transit_attempt['tcp_path_geometry'] = transit_geometry
                    if transit_geometry['path_length_m'] <= MAX_OVERLAP_TRANSIT_TCP_PATH_M:
                        continuation = self.validate_transit_extraction(transit_plan, transit_candidate, transit_quaternion, transit_execution_boxes)
                        transit_attempt['extraction_precheck'] = continuation
                        if not continuation['success']:
                            refresh = getattr(self, 'lookahead_refresh_progress', None)
                            if refresh is not None:
                                refresh('first_extraction_precheck_failed')
                            transit_roll_attempts.append(transit_attempt)
                            continue
                        if require_complete or getattr(self, 'validate_full_transit_before_departure', False) or (self.planner.robot_family == 'piper' and self.args.piper_precommit_delivery):
                            selection = self._select_plan_after_checked_release_departure(candidates, boxes, joint_names, transit_plan.selected_goal, transit_candidate.source_index, transit_roll_index)
                            complete = bool(selection[0] is not None and selection[3] is not None and selection[3].success and (selection[4] is not None) and selection[4].success)
                            transit_attempt['complete_plan_validated'] = complete
                            if not complete:
                                refresh = getattr(self, 'lookahead_refresh_progress', None)
                                if refresh is not None:
                                    refresh('first_complete_candidate_failed')
                                transit_roll_attempts.append(transit_attempt)
                                continue
                            self.lookahead_full_selection = selection
                        overlap_transit = transit_plan
                        selected_transit_candidate = transit_candidate
                        selected_transit_roll_index = transit_roll_index
                        transit_roll_attempts.append(transit_attempt)
                        break
                transit_roll_attempts.append(transit_attempt)
            overlap_record.update({'mode': 'package_batch_candidate_continuation', 'target_tcp_m': np.asarray(selected_transit_candidate.pregrasp_m, dtype=np.float64) if selected_transit_candidate is not None else np.asarray(transit_batch_candidates[0].pregrasp_m, dtype=np.float64), 'batch_candidate_count': len(transit_batch_candidates), 'batch_pose_count': len(transit_pose_goals), 'candidate_score': float(selected_transit_candidate.score) if selected_transit_candidate is not None else None, 'candidate_source_index': int(selected_transit_candidate.source_index) if selected_transit_candidate is not None else None, 'selected_roll_index': selected_transit_roll_index, 'roll_attempts': transit_roll_attempts, 'enabled': bool(overlap_transit is not None and overlap_transit.success), 'planner_status': overlap_transit.status if overlap_transit is not None else 'NO_DIRECT_AXIAL_ROLL', 'planning_wall_duration_s': time.perf_counter() - transit_planning_started})
            if overlap_transit is not None:
                overlap_geometry = self.planner.trajectory_tcp_path_geometry(overlap_transit)
                overlap_record['tcp_path_geometry'] = overlap_geometry
                planning_joint_positions = np.asarray(overlap_transit.selected_goal, dtype=np.float64)
        return (overlap_transit, selected_transit_candidate, selected_transit_roll_index, planning_joint_positions, overlap_record)

    def validate_transit_extraction(self, transit, candidate, quaternion, boxes):
        """Check the chosen branch through contact and lift before approaching."""
        (actual_target, _) = self.tool_associate_candidate(candidate, boxes, max_surface_distance_m=0.06)
        collision_name = self.planner_world_collision_names.get(actual_target)
        if collision_name is None:
            return {'success': False, 'status': 'UNASSOCIATED_TRANSIT_TARGET'}
        contact_obstacles = tuple(dict.fromkeys((collision_name, *self.contact_approach_obstacle_names())))
        self.planner.set_obstacle_states([(name, False) for name in contact_obstacles])
        try:
            contact = self.planner.plan_cartesian_line_interpolated(transit.joint_names, transit.selected_goal, self.tool_contact_goal(candidate), quaternion, minimum_duration_s=CONTACT_APPROACH_MIN_DURATION_S, maximum_joint_speed_rad_s=min(0.65, self.args.interpolated_joint_speed), sample_spacing_m=0.005)
        finally:
            self.planner.set_obstacle_states([(name, True) for name in contact_obstacles])
        if not contact.success:
            return {'success': False, 'status': contact.status, 'stage': 'contact'}
        if not self.tool_prepare_contact(candidate, collision_name, contact, {}):
            return {'success': False, 'status': 'JAW_CLOSING_COLLISION', 'stage': 'closing'}
        lift_obstacles = tuple(dict.fromkeys((collision_name, *self.lift_contact_obstacle_names())))
        self.planner.set_obstacle_states([(name, False) for name in lift_obstacles])
        try:
            drop = self.tool_fixed_drop_option({'release_position': candidate.tcp_contact_m, 'predrop_position': candidate.tcp_contact_m})
            lift_candidates = self.tool_lift_displacement_candidates(candidate.normal, transport_direction=np.asarray(drop['release_position']) - candidate.tcp_contact_m)
            endpoint_mask = None
            endpoint_screen = getattr(self.planner, 'cartesian_line_endpoint_mask', None)
            for (index, (mode, delta)) in enumerate(lift_candidates):
                if index == 1 and getattr(self.planner, 'robot_family', None) == 'piper' and callable(endpoint_screen):
                    endpoint_mask = endpoint_screen(contact.joint_names, contact.selected_goal, [np.asarray(candidate.tcp_contact_m) + item[1] for item in lift_candidates[1:]], quaternion)
                if index > 0 and endpoint_mask is not None and (not endpoint_mask[index - 1]):
                    continue
                lift = self.tool_short_lift_query(contact.joint_names, contact.selected_goal, np.asarray(candidate.tcp_contact_m) + delta, quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                if lift.success and np.max(np.abs(lift.positions[-1] - lift.positions[0])) <= PIPER_MAX_SHORT_LIFT_ENDPOINT_DELTA_RAD:
                    return {'success': True, 'status': lift.status, 'lift_mode': mode}
            return {'success': False, 'status': 'NO_CONTINUOUS_SHORT_LIFT', 'stage': 'lift'}
        finally:
            self.planner.set_obstacle_states([(name, True) for name in lift_obstacles])

    def _select_plan_after_checked_release_departure(self, candidates, boxes, joint_names, joint_positions, required_candidate_source_index, required_roll_index):
        """Plan beyond a checked release departure without a stale parcel OBB."""
        released_name = getattr(self.planner, 'release_departure_obstacle', None)
        if released_name is None:
            return self.select_plan(candidates, boxes, joint_names, joint_positions, required_candidate_source_index, required_roll_index)
        self.planner.set_obstacle_states([(released_name, False)])
        self.planner.release_departure_obstacle = None
        try:
            return self.select_plan(candidates, boxes, joint_names, joint_positions, required_candidate_source_index, required_roll_index)
        finally:
            self.planner.release_departure_obstacle = released_name
            self.planner.set_obstacle_states([(released_name, True)])

    def preflight_scene2_complete_route(self, names, contact_joints, target_name, lift_position, quaternion, drop_options, normal):
        """Prove delivery before contact and retain that work for actual-start reuse."""
        started = time.perf_counter()
        checker = self.planner.motion_gen.world_collision
        flags = checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
        previous = [(name, bool(flags[i])) for (i, name) in enumerate(checker._env_obbs_names[0]) if name]
        released = getattr(self.planner, 'release_departure_obstacle', None)
        original_box = None
        forecast = None
        try:
            self.planner.release_departure_obstacle = None
            (contact_tcp, _) = self.planner.tcp_pose(names, contact_joints)
            from isaaclab_pipeline.extraction_routes import preflight_loaded_route
            from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
            reference = getattr(self, 'preflight_release_reference', None)
            if reference and tuple(names) == reference['joint_names'] and (reference['obstacle'] in self.planner._collision_cuboids):
                from isaaclab_pipeline.lookahead import forecast_released_collision_box
                from isaaclab_pipeline.motion_profiles import joint_travel_time_hint
                from isaaclab_pipeline.scene2_conveyor import SCENE2_ROBOT_BASE_W
                original_box = copy.deepcopy(self.planner._collision_cuboids[reference['obstacle']])
                horizon = joint_travel_time_hint(reference['release_joints'], contact_joints, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0))
                world_center = SCENE2_ROBOT_ROTATION_W @ np.asarray(original_box['center']) + SCENE2_ROBOT_BASE_W
                parking_x = scene2_conveyor_parking_x(max(0, len(self.robot_released_parcels) - 1))
                (predicted_box, forecast) = forecast_released_collision_box(original_box, horizon, SCENE2_BELT_TOP_Z_M, SCENE2_ROBOT_ROTATION_W.T @ np.array([SCENE2_CONVEYOR_ADVANCE_SPEED_M_S, 0.0, 0.0]), max(0.0, parking_x - world_center[0]))
                self.planner.update_obstacle_poses([predicted_box])

            def handoff_clear(joints):
                return self.tool_release_goal_clear(joints)
            alternatives = [lift_position, *(np.asarray(contact_tcp) + delta for (_, delta) in self.tool_lift_displacement_candidates(normal))]
            outward_z = max(0.0, float(np.asarray(normal)[2]))
            result = preflight_loaded_route(self.planner, names, contact_joints, target_name, alternatives, drop_options, self.lift_contact_obstacle_names(), self._concatenate_trajectories, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0), self.tool_required_rigid_lift(MIN_PHYSICAL_LIFT_M + PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * outward_z), maximum_efficiency=MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'), defer_timing=bool(self.args.dynamics_timing), goal_clear=handoff_clear, release_height_cache=getattr(self, 'scene2_predrop_cache', ()), release_orientations=self.tool_release_orientations([0.0, 0.0, 1.0], roll_count=16), preserve_release_poses=True)
            ok = bool(result['success'] and drop_plan_is_trackable(result.get('drop_plan_result')))
            return {'ok': ok, 'status': result.get('status'), 'target': target_name, 'lift_delta_m': (np.asarray(result.get('lift_position', lift_position)) - contact_tcp).tolist(), 'prepared_route': {'target': target_name, 'preparation': copy.deepcopy(result)} if ok else None, 'drop_status': result.get('drop_plan_status'), 'nominal_contact_joint_names': list(names), 'nominal_contact_joints_rad': np.asarray(contact_joints).tolist(), 'nominal_contact_tcp_m': np.asarray(contact_tcp).tolist(), 'lift_endpoint_screen': result.get('lift_endpoint_screen'), 'extraction_attempts': result.get('extraction_attempts', []), 'release_option_counts': {key: result.get(key) for key in ('input_release_option_count', 'unique_release_position_count', 'expanded_release_option_count', 'fallback_release_option_count')}, 'joint_space_queries': result.get('joint_space_queries', 0), 'released_collision_forecast': forecast, 'wall_s': time.perf_counter() - started}
        finally:
            try:
                self.planner.detach_object()
            finally:
                if original_box is not None:
                    self.planner.update_obstacle_poses([original_box])
                self.planner.set_obstacle_states(previous)
                self.planner.release_departure_obstacle = released

    @staticmethod
    def _concatenate_trajectories(status, *trajectories):
        """Join collision-checked legs without a controller stop at their boundary."""
        legs = [trajectory for trajectory in trajectories if trajectory is not None]
        if not legs or not all((trajectory.success and trajectory.positions is not None for trajectory in legs)):
            joint_names = legs[0].joint_names if legs else ()
            return PlannedTrajectory(False, status, joint_names)
        interpolation_dt = float(legs[0].interpolation_dt)
        if any((tuple(trajectory.joint_names) != tuple(legs[0].joint_names) or not math.isclose(float(trajectory.interpolation_dt), interpolation_dt) for trajectory in legs[1:])):
            return PlannedTrajectory(False, f'{status}_INCOMPATIBLE_LEGS', legs[0].joint_names)
        positions = np.vstack([np.atleast_2d(legs[0].positions), *[np.atleast_2d(trajectory.positions)[1:] for trajectory in legs[1:]]])
        velocities = np.gradient(positions, interpolation_dt, axis=0) if len(positions) > 1 else np.zeros_like(positions)
        return PlannedTrajectory(success=True, status=status, joint_names=legs[0].joint_names, positions=positions, velocities=velocities, selected_goal=np.asarray(legs[-1].selected_goal, dtype=np.float64), ik_candidates=[candidate for trajectory in legs for candidate in trajectory.ik_candidates or []], interpolation_dt=interpolation_dt)

    def _prepare_next_pick(self, context, prefetched, actual_boxes):
        response = prefetched['response_future'].result()
        if not response.get('ok'):
            if prefetched.get('speculative_before_lift_validation'):
                reason = {'reason': 'speculative_perception_unavailable', 'error': response.get('error', 'early frame unavailable')}
                write_json(prefetched['cycle_dir'] / 'lookahead_planning.json', {'cycle': context['cycle'], 'ok': False, 'attempts': [reason], 'requires_fresh_frame': True})
                return {'cycle': context['cycle'], 'selected': (None, None, None, None, None, [reason]), 'candidates': [], 'actual_boxes': actual_boxes, 'joint_names': context['joint_names'], 'release_joints': context['release_joints'], 'wall_s': 0.0}
            raise RuntimeError(response.get('error', 'lookahead perception failed'))
        started = time.perf_counter()
        self.tool_load_observation(response)
        world = self.planner_world()
        released_name = self.planner_world_collision_names.get(context['target'])
        self.planner.update_world(world)
        self.planner.release_departure_obstacle = released_name
        self.preflight_release_reference = {'obstacle': released_name, 'joint_names': tuple(context['joint_names']), 'release_joints': np.asarray(context['release_joints']).copy()}
        self.planner.release_departure_reports = []
        self.planner.release_query_profiles = []
        self.planner.release_batch_profiles = []
        self.planner.payload_fit_profiles = []

        def request_early_refresh(reason):
            refresh_request = prefetched.get('early_refresh_request')
            if refresh_request is not None and (not refresh_request.is_set()):
                prefetched['early_refresh_requested_at'] = time.time()
                prefetched['early_refresh_reason'] = reason
                refresh_request.set()
        self.lookahead_refresh_progress = request_early_refresh
        signal = prefetched.get('superseded_by_refresh')
        self.lookahead_search_superseded = signal.is_set if signal is not None else lambda : False
        candidates = self.tool_learned_candidates(response)
        self.validate_full_transit_before_departure = True
        self.lookahead_full_selection = None
        (transit, _, _, _, _) = self._candidate_transit(candidates, self.perceived_boxes, context['joint_names'], context['release_joints'])
        if self.lookahead_full_selection is not None:
            from isaaclab_pipeline.lookahead import redundant_stationary_continuation
            selected = list(self.lookahead_full_selection)
            if transit is not None and transit.success and (selected[3] is not None) and selected[3].success and redundant_stationary_continuation(transit.positions[-1], selected[3].positions):
                selected[3] = transit
            else:
                selected[3] = self._concatenate_trajectories('LOOKAHEAD_CHECKED_APPROACH', transit, selected[3])
            selected = tuple(selected)
        else:
            request_early_refresh('fast_candidate_search_exhausted')
            selected = self.select_plan(candidates, self.perceived_boxes, context['joint_names'], context['release_joints'])
        approach_curve_check = None
        if selected[0] is not None and selected[3] is not None and (selected[4] is not None) and self.args.dynamics_timing:
            (checked, approach_curve_check) = self.planner.checked_complete_approach(selected[3], selected[4], released_name, tuple(dict.fromkeys((selected[1], *self.contact_approach_obstacle_names()))), getattr(self.args, 'piper_dynamics_interpolation', 'pchip'), speed=self.args.interpolated_joint_speed)
            selected = tuple([*selected[:3], checked, *selected[4:]]) if checked is not None else (None, None, None, None, None, [*selected[5], {'reason': 'complete_approach_curve_rejected', 'curve_check': approach_curve_check}])
        timing_prepare_wall_s = 0.0
        dynamics_prepare_wall_s = 0.0
        dynamics_prepare_error = None
        if selected[0] is not None and selected[3] is not None and (selected[4] is not None) and self.args.dynamics_timing:
            approach = self._concatenate_trajectories('PREPARED_DYNAMICS_APPROACH', selected[3], selected[4])
            if approach.success and len(approach.positions) > 1:
                from isaaclab_pipeline.dynamics_client import prepare_dynamics_result
                from isaaclab_pipeline.piper_control_profiles import control_parameters
                parameters = self.tool_unloaded_dynamics_parameters()
                parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
                dynamics_started = time.perf_counter()
                try:
                    (curve, report) = self.lookahead_dynamics_client.compute(approach.positions, approach.joint_names, parameters)
                    dynamics_prepare_wall_s = time.perf_counter() - dynamics_started
                    selected[3].prepared_dynamics = prepare_dynamics_result(approach.positions, approach.joint_names, parameters, curve, report, dynamics_prepare_wall_s, self.lookahead_dynamics_client.model_signature)
                except (RuntimeError, ValueError) as exc:
                    dynamics_prepare_wall_s = time.perf_counter() - dynamics_started
                    dynamics_prepare_error = f'{type(exc).__name__}: {exc}'
        if selected[0] is not None and selected[3] is not None and (selected[4] is not None) and (self.args.piper_control_mode == 'acceleration') and (not self.args.dynamics_timing):
            approach = self._concatenate_trajectories('PREPARED_APPROACH_CONTACT', selected[3], selected[4])
            if approach.success and len(approach.positions) > 1:
                timing_started = time.perf_counter()
                timing = joint_model_trajectory_timing(approach.positions, approach.velocities, approach.interpolation_dt, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0))
                timing_prepare_wall_s = time.perf_counter() - timing_started
                selected[3].prepared_approach_timing = {'positions': np.asarray(approach.positions, dtype=np.float64).copy(), 'speed_limits': np.asarray(ROBOT_JOINT_SPEED_LIMITS_RAD_S).copy(), 'acceleration_limits': np.full(6, 5.0), 'timing': timing, 'wall_s': timing_prepare_wall_s}
        result = {'cycle': context['cycle'], 'selected': selected, 'input_frame_dir': prefetched['cycle_dir'], 'approach_curve_check': approach_curve_check, 'candidates': candidates, 'actual_boxes': actual_boxes, 'joint_names': context['joint_names'], 'release_joints': context['release_joints'], 'wall_s': time.perf_counter() - started}
        if selected[0] is None:
            write_json(prefetched['cycle_dir'] / ('lookahead_superseded.json' if self.lookahead_search_superseded() else 'lookahead_collision_failure.json'), {'schema_version': 2, 'source': 'isolated_planner_diagnostic_only', 'release_joints': context['release_joints'], 'joint_names': context['joint_names'], 'released_obstacle': released_name, 'cuboids': world, 'snapshot': self.planner.collision_diagnostic_snapshot(), 'candidates': [asdict(candidate) for candidate in candidates], 'perceived_boxes': self.perceived_boxes, 'actual_boxes': actual_boxes, 'planning_args': vars(self.args), 'robot_released_parcels': sorted(self.robot_released_parcels), 'failed_extractions': vars(self.failed_extractions), 'collision_names': self.planner_world_collision_names, 'collision_boxes': self.planner_world_collision_boxes})
        write_json(prefetched['cycle_dir'] / 'lookahead_planning.json', {'cycle': context['cycle'], 'ok': selected[0] is not None, 'wall_s': result['wall_s'], 'ready_at': time.time(), 'approach_timing_prepare_wall_s': timing_prepare_wall_s, 'approach_dynamics_prepare_wall_s': dynamics_prepare_wall_s, 'approach_dynamics_prepare_error': dynamics_prepare_error, 'approach_curve_check': approach_curve_check, 'departure_reports': self.planner.release_departure_reports, 'release_query_profiles': self.planner.release_query_profiles, 'release_batch_profiles': self.planner.release_batch_profiles, 'payload_fit_profiles': self.planner.payload_fit_profiles, 'attempts': selected[5], 'full_extraction_checked_before_departure': True})
        return result

    def _submit_next_pick_if_ready(self, cycle_index):
        context = getattr(self, 'next_pick_context', None)
        prefetched = self.prefetched_perception
        if not context or not context.get('release_plan_ready') or context['cycle'] != cycle_index + 1 or (not prefetched):
            return
        if self.next_pick_future is not None:
            if not self.next_pick_future.done():
                if getattr(getattr(self, 'args', None), 'piper_early_refresh', False):
                    self._maybe_start_early_refresh(cycle_index, context, prefetched)
                    self._request_lookahead_supersession(context, prefetched)
                return
            from isaaclab_pipeline.lookahead import stationary_pickup_snapshot
            prepared = self.next_pick_future.result()
            released = set(self.robot_released_parcels) | {context['target']}
            current = self.parcel_boxes()
            scene_unchanged = stationary_pickup_snapshot(prepared['actual_boxes'], current, released)
            plan_available = prepared['selected'][0] is not None
            same_release = np.allclose(prepared['release_joints'], context['release_joints'], atol=1e-06, rtol=0.0)
            if scene_unchanged and plan_available and same_release:
                return
            if scene_unchanged and plan_available and (not same_release):
                self.next_pick_future = None
                return self._submit_next_pick_if_ready(cycle_index)
            refresh_index = context.get('refresh_count', 0) + 1
            context['refresh_count'] = refresh_index
            superseded = prefetched.get('superseded_by_refresh')
            superseded = bool(superseded is not None and superseded.is_set())
            write_json(prefetched['cycle_dir'] / f'lookahead_refresh_{refresh_index:02d}.json', {'reason': 'superseded_by_fresh_rgbd' if superseded else 'pickup_geometry_changed_during_transport' if not scene_unchanged else 'no_feasible_lookahead', 'frame': self.frame_count, 'actual_boxes_before': prepared['actual_boxes'], 'actual_boxes_now': current, 'rejected_planning_attempts': prepared['selected'][5] if len(prepared['selected']) > 5 else []})
            self.next_pick_future = None
            backup = prefetched.get('early_refresh')
            if backup is not None and stationary_pickup_snapshot(backup['capture_collision_snapshot'], current, released):
                self.prefetched_perception = backup
                write_json(prefetched['cycle_dir'] / 'lookahead_early_refresh_adoption.json', {'adopted': True, 'frame': self.frame_count, 'primary_plan_failed': not plan_available and (not superseded), 'primary_search_superseded': superseded, 'primary_scene_unchanged': scene_unchanged, 'backup_request_id': backup['request']['id'], 'backup_frame_dir': backup['cycle_dir'], 'backup_response_ready': backup['response_future'].done(), 'old_full_search_finished': True})
            else:
                self.prefetched_perception = None
            return
        from isaaclab_pipeline.lookahead import preplanning_frame_status
        response_future = prefetched.get('response_future')
        if response_future is not None and (not response_future.done()):
            return
        current = self.parcel_boxes()
        released = set(self.robot_released_parcels) | {context['target']}
        frame_status = preplanning_frame_status(prefetched, current, released)
        if frame_status == 'waiting':
            return
        if frame_status == 'refresh':
            refresh_index = context.get('refresh_count', 0) + 1
            context['refresh_count'] = refresh_index
            write_json(prefetched['cycle_dir'] / f'lookahead_refresh_{refresh_index:02d}.json', {'reason': 'pickup_geometry_changed_before_planning', 'frame': self.frame_count, 'actual_boxes_before': prefetched['capture_collision_snapshot'], 'actual_boxes_now': current, 'skipped_stale_planning': True})
            self.prefetched_perception = None
            return
        self.tool_submit_snapshot(context, prefetched, current)

    def contact_approach_obstacle_names(self):
        """Keep neighboring parcels and the mount active before attachment."""
        if self.planner.robot_family == 'piper':
            return []
        return self.lift_contact_obstacle_names()

    def lift_contact_obstacle_names(self):
        """Support geometry allowed to contact the payload at lift start."""
        if ACTIVE_SCENE_NAME != 'conveyor':
            return []
        if self.planner.robot_family == 'piper':
            return ['feed_slope', 'conveyor_section_a', 'conveyor_section_b']
        collision_names = getattr(self, 'planner_world_collision_names', {})
        names = list(dict.fromkeys([*(box['name'] for box in ACTIVE_STATIC_WORLD_CUBOIDS()), *sorted(set(collision_names.values()))]))
        return names

    def transport_contact_obstacle_names(self):
        """No stack contact exemptions after Piper has extracted its payload."""
        if self.planner.robot_family == 'piper':
            return []
        return self.lift_contact_obstacle_names()

    def prepare_scene2_attached_lift(self, joint_names, joint_positions, target_name, lift_position, lift_quaternion, disabled_obstacles, drop_quaternion=None, drop_options=None, lift_position_alternatives=None, optimize_route=False, prepared_route=None, precommit_only=False, prepared_route_future=None, initial_preparation_callback=None, prepared_route_accepted=None, refinement_stop_requested=None):
        """Fit the payload and preplan lift plus delivery during PhysX settle."""
        started = time.perf_counter()
        attach_started = time.perf_counter()
        attached = self.planner.attach_object(joint_names, joint_positions, target_name)
        attach_duration = time.perf_counter() - attach_started
        attach_profile = copy.deepcopy(getattr(self.planner, 'last_payload_attach_profile', None))
        if not attached:
            return {'success': False, 'attached': False, 'trajectory': None, 'status': 'CUROBO_ATTACH_FAILED', 'attach_duration_s': attach_duration, 'attach_profile': attach_profile, 'analytic_ik_duration_s': 0.0, 'ik_solver': None, 'planning_duration_s': 0.0, 'wall_duration_s': time.perf_counter() - started}
        actual_start_quaternion = self.planner.tcp_pose(joint_names, joint_positions)[1]
        outward_z = max(0.0, float(-quat_wxyz_to_matrix(actual_start_quaternion)[2, 0]))
        required_rigid_lift = self.tool_required_rigid_lift(MIN_PHYSICAL_LIFT_M + (PIPER_SURFACE_GRIPPER_AXIAL_TRAVEL_M * outward_z if self.planner.robot_family == 'piper' else 0.0))
        cached_validation = None
        self.planner.record_loaded_reuse_failure = bool(getattr(self.args, 'record_dynamics', False))
        if prepared_route is not None:
            from isaaclab_pipeline.extraction_routes import reuse_loaded_preparation
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            (reused, cached_validation) = reuse_loaded_preparation(self.planner, prepared_route, joint_names, joint_positions, target_name, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0), minimum_lift_m=required_rigid_lift, defer_timing=bool(self.args.dynamics_timing), interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'), collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))) if self.args.dynamics_timing else None)
            if reused is not None:
                if prepared_route_accepted is not None:
                    prepared_route_accepted()
                reused.update(attach_duration_s=attach_duration, attach_profile=attach_profile, wall_duration_s=time.perf_counter() - started)
                return reused
        obstacle_updates = [(name, False) for name in dict.fromkeys((target_name, *disabled_obstacles))]
        self.planner.set_obstacle_states(obstacle_updates)
        if self.planner.robot_family == 'piper':
            (_, lift_quaternion) = self.planner.tcp_pose(joint_names, joint_positions)
        analytic_started = time.perf_counter()
        analytic_candidates = self.planner.analytic_goal_candidates(joint_names, joint_positions, lift_position, lift_quaternion)
        analytic_duration = time.perf_counter() - analytic_started
        planning_started = time.perf_counter()
        piper_analytic_only = bool(self.planner.robot_family == 'piper' and self.args.suction_ik_solver == 'analytic')
        extraction_attempts = []
        cached_extraction_drop = None
        delivery_repair_attempted = False
        deferred_delivery_repair = None
        lift_endpoint_screen = None
        late_hint_checked = set()

        def reuse_completed_hint():
            nonlocal late_hint_checked, cached_validation
            if prepared_route_future is None or not prepared_route_future.done():
                return None
            from isaaclab_pipeline.lookahead import completed_loaded_route
            from isaaclab_pipeline.extraction_routes import reuse_loaded_preparation
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            (cached, readiness) = completed_loaded_route(prepared_route_future, target_name)
            stage = readiness.get('hint_stage') or 'final'
            if stage in late_hint_checked:
                return None
            late_hint_checked.add(stage)
            if cached is None:
                extraction_attempts.append({'mode': 'late_completed_hint', **readiness, 'accepted': False})
                return None
            self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
            (reused, cached_validation) = reuse_loaded_preparation(self.planner, cached, joint_names, joint_positions, target_name, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0), minimum_lift_m=required_rigid_lift, defer_timing=bool(self.args.dynamics_timing), interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'), collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))) if self.args.dynamics_timing else None)
            extraction_attempts.append({'mode': 'late_completed_hint', **readiness, 'accepted': reused is not None, 'validation': cached_validation})
            if reused is None:
                self.planner.set_obstacle_states(obstacle_updates)
                return None
            if prepared_route_accepted is not None:
                prepared_route_accepted()
            reused.update(attach_duration_s=attach_duration, attach_profile=attach_profile, planning_duration_s=time.perf_counter() - planning_started, wall_duration_s=time.perf_counter() - started, late_loaded_hint_reused=True, local_search_attempts_before_hint=extraction_attempts.copy())
            return reused
        if piper_analytic_only:
            from isaaclab_pipeline.extraction_routes import workspace_lift_displacements, LIFT_CHECKPOINT_RESERVE_M
            (measured_start, _) = self.planner.tcp_pose(joint_names, joint_positions)
            extraction_positions = [lift_position]
            if not precommit_only:
                extraction_positions.extend(lift_position_alternatives or [])
            extraction_positions.extend((np.asarray(measured_start) + delta for delta in (workspace_lift_displacements(measured_start, max(0.12, required_rigid_lift + LIFT_CHECKPOINT_RESERVE_M)) if not precommit_only else [])))
            endpoint_screen_started = time.perf_counter()
            lift_endpoint_solutions = self.planner.analytic_batch_goal_candidates(joint_names, joint_positions, extraction_positions, [lift_quaternion] * len(extraction_positions))
            extraction_positions = [position for (position, solutions) in zip(extraction_positions, lift_endpoint_solutions) if solutions]
            lift_endpoint_screen = {'input_count': len(lift_endpoint_solutions), 'reachable_count': len(extraction_positions), 'wall_s': time.perf_counter() - endpoint_screen_started, 'path_and_payload_checks_still_required': True}
            trajectory = PlannedTrajectory(False, 'NO_REACHABLE_LOADED_LIFT_ENDPOINT', tuple(joint_names))
            cached_lift_prefix = None
            cached_prefix_check = None
            cached_block = (cached_validation or {}).get('collision_check', {})
            cached_blocker = cached_block.get('payload_obb', cached_block).get('obstacle')
            released_obstacles = {getattr(self, 'planner_world_collision_names', {}).get(name, name) for name in getattr(self, 'robot_released_parcels', ())}
            fixture_suffix_collision = bool(cached_block.get('other_obstacles_and_self_clear') is True and cached_block.get('payload_obb', {}).get('reason') == 'payload_obb_penetration_increased' and (cached_blocker in {box['name'] for box in ACTIVE_STATIC_WORLD_CUBOIDS()}))
            source_limit_rejection = bool(cached_validation is not None and cached_validation.get('reason') == 'actual_loaded_joint_limits_rejected' and (cached_validation.get('joint_limit_check', {}).get('passed') is False) and (cached_validation.get('joint_limit_check', {}).get('geometry') == 'analytic_source_cubic_extrema'))
            if self.args.dynamics_timing and cached_validation is not None and cached_validation.get('lift_prefix_proposal') and (cached_blocker in released_obstacles or fixture_suffix_collision or source_limit_rejection):
                from isaaclab_pipeline.extraction_routes import revalidate_cached_lift_prefix
                from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
                self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
                try:
                    (cached_lift_prefix, cached_prefix_check) = revalidate_cached_lift_prefix(self.planner, cached_validation, joint_names, joint_positions, target_name, required_rigid_lift, lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural')), getattr(self.args, 'piper_dynamics_interpolation', 'natural'))
                finally:
                    self.planner.set_obstacle_states(obstacle_updates)
                cached_validation['lift_prefix_check'] = cached_prefix_check
                cached_validation['lift_prefix_trigger'] = 'cached_source_joint_limits' if source_limit_rejection else 'fixture_payload_suffix_collision' if fixture_suffix_collision else 'released_obstacle'
                if cached_lift_prefix is not None:
                    (prefix_goal, _) = self.planner.tcp_pose(joint_names, cached_lift_prefix.selected_goal)
                    extraction_positions.insert(0, np.asarray(prefix_goal))
            batched_lifts = {}
            for (extraction_index, position) in enumerate(extraction_positions):
                if prepared_route_future is not None:
                    reused = reuse_completed_hint()
                    if reused is not None:
                        return reused
                batch_planner = getattr(self.planner, 'plan_contact_escape_batch', None)
                fresh_index = extraction_index - int(cached_lift_prefix is not None)
                if fresh_index >= 2 and (not optimize_route) and (not precommit_only) and callable(batch_planner) and (extraction_index not in batched_lifts):
                    batch = batch_planner(joint_names, joint_positions, extraction_positions[extraction_index:extraction_index + 4], lift_quaternion, target_name=target_name, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                    batched_lifts.update({extraction_index + i: item for (i, item) in enumerate(batch)})
                used_batch_lift = extraction_index in batched_lifts
                used_cached_prefix = cached_lift_prefix is not None and extraction_index == 0
                if used_cached_prefix:
                    trajectory = cached_lift_prefix
                    self.planner.last_contact_escape_report = cached_prefix_check['curve_check']
                elif used_batch_lift:
                    (trajectory, self.planner.last_contact_escape_report) = batched_lifts.pop(extraction_index)
                else:
                    trajectory = self.planner.plan_contact_escape_interpolated(joint_names, joint_positions, position, lift_quaternion, target_name=target_name, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                extraction_attempts.append({'planning_mode': 'reused_checked_lift_prefix' if used_cached_prefix else 'batched_contact_escape' if used_batch_lift else 'serial_contact_escape', 'position_m': np.asarray(position).tolist(), 'status': trajectory.status, 'success': bool(trajectory.success), 'contact_escape_check': getattr(self.planner, 'last_contact_escape_report', None)})
                current_extraction = extraction_attempts[-1]
                if trajectory.success:
                    batched_lifts.clear()
                    self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
                    (exit_valid, exit_status) = self.planner.check_state(trajectory.joint_names, trajectory.selected_goal)
                    if not exit_valid:
                        current_extraction.update(success=False, exit_status=exit_status)
                        trajectory = PlannedTrajectory(False, f'ATTACHED_LIFT_EXIT_COLLISION:{exit_status}', tuple(joint_names))
                        self.planner.set_obstacle_states(obstacle_updates)
                        continue
                    if drop_quaternion is not None and drop_options:
                        proposed_drop = self._plan_drop_from_actual_lift(joint_names, np.asarray(trajectory.selected_goal).tolist(), tuple(drop_quaternion), drop_options, fast_path_only=True, direct_release_only=precommit_only or used_cached_prefix, loaded_prefix=trajectory if used_cached_prefix else None)
                        complete = drop_plan_is_trackable(proposed_drop)
                        if complete and self.args.dynamics_timing:
                            curve_proof = self._check_loaded_dynamics_geometry(trajectory, proposed_drop)
                            complete = curve_proof['passed']
                            current_extraction['complete_curve_check'] = curve_proof
                            if not complete and (not used_cached_prefix) and (not precommit_only) and (not delivery_repair_attempted):
                                if prepared_route_future is not None:
                                    reused = reuse_completed_hint()
                                    if reused is not None:
                                        return reused
                                    self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
                                from isaaclab_pipeline.extraction_routes import repair_loaded_delivery
                                delivery_repair_attempted = True
                                (repaired, repair_report) = repair_loaded_delivery(self.planner, trajectory, proposed_drop, self._check_loaded_dynamics_geometry, MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, prefix_check=lambda first: self._check_loaded_dynamics_geometry(first, None))
                                current_extraction['fixed_endpoint_delivery_repair'] = repair_report
                                if repair_report.get('deferred'):
                                    deferred_delivery_repair = (copy.deepcopy(trajectory), copy.deepcopy(proposed_drop), np.asarray(position).copy(), current_extraction)
                                if repaired is not None:
                                    (proposed_drop, complete) = (repaired, True)
                        current_extraction.update(complete_delivery=complete, delivery_status=proposed_drop.get('status'))
                        if not complete:
                            current_extraction['delivery_attempts'] = proposed_drop.get('attempts', [])
                            trajectory = PlannedTrajectory(False, 'ATTACHED_EXTRACTION_WITHOUT_DELIVERY', tuple(joint_names))
                            self.planner.set_obstacle_states(obstacle_updates)
                            continue
                        cached_extraction_drop = proposed_drop
                        if used_cached_prefix:
                            proposed_drop['direct_release_diagnostics']['checked_cached_lift_prefix'] = True
                            cached_validation['lift_prefix_delivery_rebuilt'] = True
                    lift_position = np.asarray(position, dtype=np.float64)
                    break
            if deferred_delivery_repair is not None:
                (deferred_lift, deferred_drop, deferred_position, deferred_record) = deferred_delivery_repair
                if trajectory.success:
                    deferred_record['deferred_repair_not_needed_after_alternative'] = True
                else:
                    if prepared_route_future is not None:
                        reused = reuse_completed_hint()
                        if reused is not None:
                            return reused
                    self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
                    try:
                        (repaired, repair_report) = repair_loaded_delivery(self.planner, deferred_lift, deferred_drop, self._check_loaded_dynamics_geometry, MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                    finally:
                        self.planner.set_obstacle_states(obstacle_updates)
                    deferred_record['deferred_fixed_endpoint_delivery_repair'] = repair_report
                    if repaired is not None:
                        trajectory = deferred_lift
                        lift_position = deferred_position
                        cached_extraction_drop = repaired
                        deferred_record.update(complete_delivery=True, complete_curve_check=repair_report['complete_curve_check'])
            if not trajectory.success and (not precommit_only):
                if prepared_route_future is not None:
                    reused = reuse_completed_hint()
                    if reused is not None:
                        return reused
                from isaaclab_pipeline.extraction_routes import separated_lift_route
                bent_deliveries = {}

                def complete_bent_delivery(path):
                    if drop_quaternion is None or not drop_options:
                        return True
                    proposed = self._plan_drop_from_actual_lift(joint_names, np.asarray(path.selected_goal).tolist(), tuple(drop_quaternion), drop_options, fast_path_only=True)
                    if not drop_plan_is_trackable(proposed):
                        return False
                    if self.args.dynamics_timing and (not self._check_loaded_dynamics_geometry(path, proposed)['passed']):
                        return False
                    bent_deliveries[tuple(path.selected_goal)] = proposed
                    return True
                (bent, bent_target, bent_attempts) = separated_lift_route(self.planner, joint_names, joint_positions, [lift_position, *(lift_position_alternatives or [])], lift_quaternion, target_name, disabled_obstacles, self._concatenate_trajectories, self.args.lift_min_duration, self.args.interpolated_joint_speed, continuation=complete_bent_delivery)
                extraction_attempts.append({'mode': 'separate_then_lift', 'attempts': bent_attempts, 'success': bent is not None})
                if bent is not None:
                    (trajectory, lift_position) = (bent, bent_target)
                    cached_extraction_drop = bent_deliveries.get(tuple(bent.selected_goal))
        else:
            trajectory = PlannedTrajectory(False, 'NO_ANALYTIC_LIFT_SOLUTION', tuple(joint_names), ik_candidates=analytic_candidates)
            for analytic_candidate in analytic_candidates[:1]:
                trajectory = self.planner.plan_pose_interpolated(joint_names, joint_positions, lift_position, lift_quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=min(0.55, self.args.interpolated_joint_speed), collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT, startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND, selected_goal_positions=analytic_candidate['joint_positions'])
                if trajectory.success:
                    break
        numeric_fallback = False
        if not analytic_candidates and (not piper_analytic_only):
            numeric_fallback = True
            trajectory = self.planner.plan_pose_interpolated(joint_names, joint_positions, lift_position, lift_quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=min(0.55, self.args.interpolated_joint_speed), collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT, startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND)
        if not trajectory.success and analytic_candidates and (not piper_analytic_only):
            numeric_fallback = True
            trajectory = self.planner.plan_pose_interpolated(joint_names, joint_positions, lift_position, lift_quaternion, minimum_duration_s=self.args.lift_min_duration, maximum_joint_speed_rad_s=min(0.55, self.args.interpolated_joint_speed), collision_sample_count=SCENE2_LIFT_COLLISION_SAMPLE_COUNT, startup_phase_blend=SCENE2_LIFT_STARTUP_PHASE_BLEND)
        planning_duration = time.perf_counter() - planning_started
        drop_plan_result = None
        drop_planning_duration = 0.0
        if piper_analytic_only:
            self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles) if name != target_name] + [(target_name, False)])
        if trajectory.success and drop_quaternion is not None and drop_options:
            drop_started = time.perf_counter()
            drop_plan_result = cached_extraction_drop or self._plan_drop_from_actual_lift(joint_names, np.asarray(trajectory.selected_goal, dtype=np.float64).tolist(), tuple(drop_quaternion), drop_options, fast_path_only=True)
            checked_raw_drop = copy.deepcopy(drop_plan_result) if self.args.dynamics_timing else None
            if piper_analytic_only and (not precommit_only) and drop_plan_is_trackable(drop_plan_result) and (not drop_plan_result.get('direct_release_diagnostics', {}).get('checked_cached_lift_prefix')):
                release = drop_plan_result['release_trajectory']
                (release_position, release_quaternion) = self.planner.tcp_pose(joint_names, release.selected_goal)
                direct_started = time.perf_counter()
                direct = self.planner.plan_pose_interpolated(joint_names, trajectory.selected_goal, release_position, release_quaternion, selected_goal_positions=release.selected_goal, minimum_duration_s=0.0, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, collision_sample_count=64)
                efficiency = self.planner.trajectory_tcp_path_efficiency(direct) if direct.success else None
                accepted = bool(direct.success and efficiency is not None and (efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY))
                drop_plan_result['direct_release_diagnostics'] = {'accepted': accepted, 'status': direct.status, 'tcp_path_efficiency': efficiency, 'wall_duration_s': time.perf_counter() - direct_started, 'endpoint': 'checked_release_pose', 'release_position_m': np.asarray(release_position).tolist(), 'release_quaternion_wxyz': np.asarray(release_quaternion).tolist(), 'fallback': None if accepted else 'checked_predrop_and_descent'}
                if accepted:
                    drop_plan_result['direct_release_trajectory'] = direct
                from isaaclab_pipeline.delivery_roll import select_continuous_delivery_roll
                from isaaclab_pipeline.piper_camera_kinematics import camera_link_points
                from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples

                def delivery_handoff_clear(joints):
                    return self.tool_release_goal_clear(joints)
                (roll, roll_report) = self.tool_delivery_roll(self.planner, joint_names, trajectory, drop_plan_result, release_position, self.args.interpolated_joint_speed, target_name, goal_clear=delivery_handoff_clear, collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))) if self.args.dynamics_timing else None, maximum_efficiency=MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                drop_plan_result['direct_release_diagnostics']['roll_selection'] = roll_report
                if roll is not None:
                    roll_efficiency = self.planner.trajectory_tcp_path_efficiency(roll['direct'])
                    roll_report['selected'] = bool(roll_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)
                    if roll_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY:
                        goal = np.asarray(roll['direct'].selected_goal)
                        drop_plan_result['release_trajectory'] = PlannedTrajectory(True, 'RELEASE_AT_TRANSPORT_ENDPOINT', joint_names, positions=goal[None].copy(), velocities=np.zeros((1, len(joint_names))), selected_goal=goal.copy(), interpolation_dt=roll['direct'].interpolation_dt)
                        drop_plan_result['trajectory'] = roll['direct']
                        drop_plan_result['direct_release_trajectory'] = roll['direct']
                        drop_plan_result['retreat_trajectory'] = None
                        drop_plan_result['release_segment'] = {'success': True, 'acceptable': True, 'distance_m': 0.0, 'release_position': np.asarray(release_position).tolist(), 'status': 'RELEASE_AT_TRANSPORT_ENDPOINT', 'support_contact_exemption': False}
                        drop_plan_result['selected_option'] = {**drop_plan_result['selected_option'], **roll['option'], 'predrop_position': np.asarray(release_position).tolist(), 'release_goal_policy': 'direct_checked_transport_endpoint'}
                        drop_plan_result['direct_release_diagnostics'].update(accepted=True, status=roll['direct'].status, tcp_path_efficiency=roll_efficiency, fallback=None, release_quaternion_wxyz=list(roll['quaternion']))
            if self.args.dynamics_timing and drop_plan_is_trackable(drop_plan_result):
                optimized_curve = self._check_loaded_dynamics_geometry(trajectory, drop_plan_result)
                if not optimized_curve['passed']:
                    raw_curve = self._check_loaded_dynamics_geometry(trajectory, checked_raw_drop)
                    if raw_curve['passed']:
                        drop_plan_result = checked_raw_drop
                        drop_plan_result['direct_release_diagnostics'] = {'accepted': False, 'fallback': 'checked_complete_source_curve', 'rejected_direct_curve': optimized_curve}
                        optimized_curve = raw_curve
                    else:
                        trajectory = PlannedTrajectory(False, 'NO_CHECKED_DYNAMICS_DELIVERY', tuple(joint_names))
                drop_plan_result['complete_curve_check'] = optimized_curve
            drop_planning_duration = time.perf_counter() - drop_started

        def preparation_result():
            return {'success': bool(trajectory.success), 'attached': bool(trajectory.success), 'lift_position': lift_position, 'trajectory': trajectory, 'status': trajectory.status, 'attach_duration_s': attach_duration, 'attach_profile': attach_profile, 'contact_escape_check': getattr(self.planner, 'last_contact_escape_report', None), 'extraction_quaternion_wxyz': np.asarray(lift_quaternion).tolist(), 'extraction_attempts': extraction_attempts, 'lift_endpoint_screen': lift_endpoint_screen, 'analytic_ik_duration_s': analytic_duration, 'ik_solver': 'curobo_numeric_fallback' if numeric_fallback else 'piper_ikfast' if self.planner.robot_family == 'piper' else 'ur10_closed_form', 'planning_duration_s': planning_duration, 'drop_planning_duration_s': drop_planning_duration, 'drop_plan_status': drop_plan_result.get('status') if drop_plan_result else 'NOT_REQUESTED', 'drop_plan_trackable': bool(drop_plan_is_trackable(drop_plan_result)), 'drop_plan_attempts': drop_plan_result.get('attempts', []) if drop_plan_result else [], 'drop_plan_result': drop_plan_result, 'cached_loaded_route_validation': cached_validation, 'wall_duration_s': time.perf_counter() - started}

        def publish_initial_route(route):
            initial = preparation_result()
            initial.update(trajectory=route['lift'], lift_position=route['lift_position'], contact_escape_check=route['initial_curve_check'])
            initial['drop_plan_result'] = {**drop_plan_result, 'optimized_loaded_chain': route['chain'], 'direct_release_trajectory': route['delivery'], 'loaded_chain_alternatives': [], 'extraction_route_comparison': route['report']}
            initial_preparation_callback(copy.deepcopy(initial))
        if piper_analytic_only and trajectory.success and drop_plan_is_trackable(drop_plan_result) and (self.args.piper_control_mode == 'acceleration'):
            from isaaclab_pipeline.extraction_routes import optimize_loaded_extraction
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            original_delivery = drop_plan_result.get('direct_release_trajectory')
            if original_delivery is None:
                original_delivery = self._concatenate_trajectories('CHECKED_PREDROP_AND_RELEASE', drop_plan_result['trajectory'], drop_plan_result['release_trajectory'])
            if original_delivery.success:
                optimized = optimize_loaded_extraction(self.planner, trajectory, original_delivery, target_name, disabled_obstacles, extraction_positions if optimize_route else [], self._concatenate_trajectories, ROBOT_JOINT_SPEED_LIMITS_RAD_S, np.full(6, 5.0), MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, minimum_lift_m=required_rigid_lift, candidate_count=6 if optimize_route else 0, blend_half_window=24 if self.args.piper_loaded_route_hints else 5, collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))) if self.args.dynamics_timing else None, defer_timing=bool(self.args.dynamics_timing and (not optimize_route) and (not precommit_only)), interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'), initial_route_callback=publish_initial_route if initial_preparation_callback is not None else None, refinement_stop_requested=refinement_stop_requested, timing_evaluator=self.nominal_loaded_ranking_clock() if self.args.dynamics_timing and optimize_route and (self.planner is self.lookahead_planner) else None, delivery_goal_clear=delivery_handoff_clear if optimize_route and (not precommit_only) else None, allow_delivery_roll=False)
                (trajectory, lift_position) = (optimized['lift'], optimized['lift_position'])
                if optimized['changed']:
                    drop_plan_result['direct_release_trajectory'] = optimized['delivery']
                if optimized['report']['delivery_roll_refinement']['selected']:
                    from isaaclab_pipeline.delivery_roll import apply_composed_delivery_roll
                    apply_composed_delivery_roll(drop_plan_result, optimized)
                drop_plan_result['optimized_loaded_chain'] = optimized['chain']
                drop_plan_result['loaded_chain_alternatives'] = optimized['alternatives']
                drop_plan_result['extraction_route_comparison'] = optimized['report']
        if piper_analytic_only and trajectory.success and (drop_quaternion is not None) and drop_options and (not drop_plan_is_trackable(drop_plan_result)):
            trajectory = PlannedTrajectory(False, 'ATTACHED_NO_COMPLETE_DELIVERY', tuple(joint_names))
        if not trajectory.success:
            self.planner.detach_object()
            self.planner.set_obstacle_states([(name, True) for name in dict.fromkeys(disabled_obstacles)] + [(target_name, True)])
        return preparation_result()

    def prepare_scene2_loaded_route_hint(self, world, names, contact_joints, target_name, target_box, normal, lift_delta, released_motion=None, initial_hint_callback=None, refinement_stop_requested=None):
        """Plan in the isolated lookahead model, never execute its virtual start."""
        started = time.perf_counter()
        snapshot = copy.copy(self)
        snapshot.planner = self.lookahead_planner
        try:
            snapshot.planner.release_departure_obstacle = None
            if released_motion:
                delta = np.asarray(released_motion['velocity_m_s']) * released_motion['horizon_s']
                world = copy.deepcopy(world)
                for box in world:
                    if box['name'] in released_motion['obstacle_names']:
                        box['center'] = (np.asarray(box['center']) + delta).tolist()
            snapshot.planner.update_world(world)
            snapshot.joint_state = lambda : (tuple(names), np.asarray(contact_joints).copy())
            (contact_tcp, quaternion) = snapshot.planner.tcp_pose(names, contact_joints)
            lift_target = np.asarray(contact_tcp) + np.asarray(lift_delta)
            drop_quaternion = self.tool_release_orientations([0.0, 0.0, 1.0])[0]
            contract = snapshot._scene2_early_drop_contract(target_name, target_box, contact_tcp, lift_target, drop_quaternion)
            drop = self.tool_fixed_drop_option({'release_position': contact_tcp, 'predrop_position': contact_tcp})
            alternatives = [np.asarray(contact_tcp) + delta for (_, delta) in self.tool_lift_displacement_candidates(normal, transport_direction=np.asarray(drop['release_position']) - contact_tcp)]

            def publish_initial(preparation):
                initial_hint_callback({'ok': True, 'target': target_name, 'hint_stage': 'initial', 'lift_delta_m': (np.asarray(preparation['lift_position']) - contact_tcp).tolist(), 'prepared_route': {'target': target_name, 'preparation': preparation}, 'lift_status': preparation['status'], 'drop_status': preparation['drop_plan_status'], 'wall_s': time.perf_counter() - started})
            result = snapshot.prepare_scene2_attached_lift(names, contact_joints, target_name, lift_target, quaternion, snapshot.lift_contact_obstacle_names(), drop_quaternion, contract['options'], alternatives, optimize_route=True, initial_preparation_callback=publish_initial if initial_hint_callback is not None else None, refinement_stop_requested=refinement_stop_requested)
            comparison = (result.get('drop_plan_result') or {}).get('extraction_route_comparison')
            return {'ok': bool(result['success'] and comparison), 'target': target_name, 'hint_stage': 'refined', 'lift_delta_m': (np.asarray(result.get('lift_position', lift_target)) - contact_tcp).tolist(), 'comparison': comparison, 'wall_s': time.perf_counter() - started, 'prepared_route': {'target': target_name, 'preparation': copy.deepcopy(result)} if result['success'] and comparison else None, 'lift_status': result.get('status'), 'drop_status': result.get('drop_plan_status'), 'released_motion_prediction': released_motion, 'execution_source': 'measured_start_revalidation_or_hint_fallback'}
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'wall_s': time.perf_counter() - started}
        finally:
            snapshot.planner.detach_object()

    def nominal_loaded_ranking_clock(self):
        """Rank checked geometry using C2 dynamics, never reuse it as loaded timing."""
        from isaaclab_pipeline.piper_control_profiles import control_parameters
        parameters = self.tool_unloaded_dynamics_parameters()
        parameters['payload'] = None
        parameters['path_interpolation'] = getattr(self.args, 'piper_dynamics_interpolation', 'natural')

        def evaluate(positions, names):
            (_, report) = self.lookahead_dynamics_client.compute(positions, names, parameters)
            return {'duration_s': report['duration_s'], 'ranking_only': True}
        return evaluate

    def _check_loaded_dynamics_geometry(self, lift, drop):
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        if drop is None:
            chain = lift
        else:
            direct = drop.get('direct_release_trajectory')
            chain = drop.get('optimized_loaded_chain') or self._concatenate_trajectories('DYNAMICS_COMPLETE_GEOMETRY', lift, direct if direct is not None else drop['trajectory'], None if direct is not None else drop['release_trajectory'])
        samples = source_cubic_collision_samples(chain.positions, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))
        limit_check = self.planner.check_source_joint_limits(chain.joint_names, chain.positions, getattr(self.args, 'piper_dynamics_interpolation', 'pchip'))
        if not limit_check['passed']:
            return limit_check
        proof = self.planner.check_execution_curve(chain.joint_names, samples)
        return {**proof, 'curve_sample_count': len(samples)}

    def _check_loaded_dynamics_geometry_batch(self, lift, drops):
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        fit = getattr(self.args, 'piper_dynamics_interpolation', 'pchip')
        (reports, paths, owners) = ({}, [], [])
        for (i, drop) in enumerate(drops):
            direct = drop.get('direct_release_trajectory')
            chain = drop.get('optimized_loaded_chain') or self._concatenate_trajectories('DYNAMICS_COMPLETE_GEOMETRY', lift, direct if direct is not None else drop['trajectory'], None if direct is not None else drop['release_trajectory'])
            samples = source_cubic_collision_samples(chain.positions, interpolation=fit)
            limit = self.planner.check_source_joint_limits(chain.joint_names, chain.positions, fit)
            if not limit['passed']:
                reports[i] = limit
            else:
                paths.append(samples)
                owners.append(i)
        if paths:
            payload = self.planner._attached_payload_box
            checked = self.planner.check_attached_transfer_batch(lift.joint_names, paths, payload['name'], first_valid_only=True)
            if not checked or len(checked) > len(paths) or (len(checked) < len(paths) and (not checked[-1]['passed'])):
                raise RuntimeError('Incomplete complete-loaded-curve batch')
            for (owner, path, proof) in zip(owners, paths, checked):
                reports[owner] = {**proof, 'curve_sample_count': len(path)}
        result = []
        for i in range(len(drops)):
            if i not in reports:
                break
            result.append(reports[i])
            if reports[i]['passed']:
                break
        return result

    def _plan_drop_from_actual_lift(self, joint_names, joint_positions, quaternion, drop_options, fast_path_only=False, direct_release_only=False, loaded_prefix=None):
        """Retry drop planning from measured lift joints when prediction differs."""
        wall_started = time.perf_counter()
        attempts = []
        graph_recovery_count = 0
        high_curvature_fallbacks = []
        if ACTIVE_SCENE_NAME == 'conveyor' and self.planner.robot_family == 'piper' and (self.args.suction_ik_solver == 'analytic') and (getattr(self.planner, '_attached_payload_box', None) is not None):
            from isaaclab_pipeline.extraction_routes import payload_release_options, plan_direct_loaded_release, intermediate_release_height_options
            from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
            drop_options = payload_release_options([{'drop_quaternion_wxyz': tuple(quaternion), **option} for option in drop_options], self.planner._attached_payload_box, ACTIVE_STATIC_WORLD_CUBOIDS(), require_supported_center=True)
            direct = plan_direct_loaded_release(self.planner, joint_names, joint_positions, drop_options, self.planner._attached_payload_box['name'], self.args.interpolated_joint_speed, MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'))) if self.args.dynamics_timing else None, loaded_prefix=loaded_prefix.positions if loaded_prefix is not None else None, complete_check=(lambda drop: self._check_loaded_dynamics_geometry(loaded_prefix, drop)) if loaded_prefix is not None and self.args.dynamics_timing else None, complete_batch_check=(lambda drops: self._check_loaded_dynamics_geometry_batch(loaded_prefix, drops)) if loaded_prefix is not None and self.args.dynamics_timing and callable(getattr(self, '_check_loaded_dynamics_geometry_batch', None)) else None, complete_execution_only=bool(loaded_prefix is not None and self.args.dynamics_timing), interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'), goal_clear=self.tool_release_goal_clear)
            if direct is None and drop_options and getattr(self, 'scene2_predrop_cache', None):
                from isaaclab_pipeline.geometry import cached_release_height_options
                higher = cached_release_height_options(drop_options[0], self.scene2_predrop_cache)
                higher = payload_release_options(higher, self.planner._attached_payload_box, ACTIVE_STATIC_WORLD_CUBOIDS(), require_supported_center=True)
                intermediate = intermediate_release_height_options(drop_options, higher)
                for (release_options, policy) in ((intermediate, 'checked_intermediate_height'), (higher, 'checked_cached_endpoint_fallback')):
                    if not release_options:
                        continue
                    direct = plan_direct_loaded_release(self.planner, joint_names, joint_positions, release_options, self.planner._attached_payload_box['name'], self.args.interpolated_joint_speed, MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY, collision_positions=(lambda q: source_cubic_collision_samples(q, interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'))) if self.args.dynamics_timing else None, loaded_prefix=loaded_prefix.positions if loaded_prefix is not None else None, complete_check=(lambda drop: self._check_loaded_dynamics_geometry(loaded_prefix, drop)) if loaded_prefix is not None and self.args.dynamics_timing else None, complete_batch_check=(lambda drops: self._check_loaded_dynamics_geometry_batch(loaded_prefix, drops)) if loaded_prefix is not None and self.args.dynamics_timing and callable(getattr(self, '_check_loaded_dynamics_geometry_batch', None)) else None, complete_execution_only=bool(loaded_prefix is not None and self.args.dynamics_timing), interpolation=getattr(self.args, 'piper_dynamics_interpolation', 'natural'), goal_clear=self.tool_release_goal_clear)
                    if direct is not None:
                        direct['direct_release_diagnostics']['height_policy'] = policy
                        break
            if direct is not None:
                direct['wall_duration_s'] = time.perf_counter() - wall_started
                return direct
            if direct_release_only:
                return {'trajectory': None, 'status': 'NO_DIRECT_PRECOMMIT_DELIVERY', 'attempts': [], 'wall_duration_s': time.perf_counter() - wall_started}
        actual_start_quaternion = None
        preserve_transport_roll = False
        if ACTIVE_SCENE_NAME == 'conveyor':
            (_, actual_start_quaternion) = self.planner.tcp_pose(joint_names, joint_positions)
            suction_axis = quat_wxyz_to_matrix(actual_start_quaternion) @ np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            preserve_transport_roll = bool(float(np.dot(suction_axis, [0.0, 0.0, -1.0])) >= math.cos(math.radians(10.0)))
        reference_lift_joints = np.asarray(joint_positions, dtype=np.float64)

        def cached_drop_joint_distance(option):
            selected = self.planner.nearest_cached_joint_candidate(joint_names, reference_lift_joints, option.get('predrop_joint_candidates', []))
            if selected is None:
                selected = option.get('predrop_joint_positions')
            return float(np.linalg.norm(np.asarray(selected, dtype=np.float64) - reference_lift_joints)) if selected is not None else float('inf')
        ranked_options = sorted(drop_options, key=lambda option: (not option.get('predrop_camera_clear', False), cached_drop_joint_distance(option)))
        options_to_try = ranked_options
        if fast_path_only:
            options_to_try = []
            seen_cells = set()
            for option in ranked_options:
                cell_key = (*tuple(np.round(np.asarray(option['predrop_position'], dtype=np.float64), decimals=4)), int(option.get('drop_roll_index', -1)))
                if cell_key in seen_cells:
                    continue
                seen_cells.add(cell_key)
                options_to_try.append(option)
                if len(options_to_try) == 8:
                    break
        for option in options_to_try:
            elapsed = time.perf_counter() - wall_started
            if attempts and elapsed >= self.args.drop_plan_total_timeout:
                break
            option_predrop = tuple(option['predrop_position'])
            option_release = tuple(option['release_position'])
            requested_quaternion = tuple(option.get('drop_quaternion_wxyz', quaternion))
            option_preserves_transport_roll = preserve_transport_roll
            option_quaternion = tuple(actual_start_quaternion) if option_preserves_transport_roll else requested_quaternion
            attempt_started = time.perf_counter()
            cached_predrop_goal = self.planner.nearest_cached_joint_candidate(joint_names, joint_positions, option.get('predrop_joint_candidates', []))
            selected_predrop_goal = cached_predrop_goal or option.get('predrop_joint_positions')
            if option_preserves_transport_roll:
                roll_matched_candidates = self.planner.analytic_goal_candidates(joint_names, joint_positions, option_predrop, option_quaternion)
                selected_predrop_goal = roll_matched_candidates[0]['joint_positions'] if roll_matched_candidates else None
                if selected_predrop_goal is None:
                    option_preserves_transport_roll = False
                    option_quaternion = requested_quaternion
                    selected_predrop_goal = cached_predrop_goal or option.get('predrop_joint_positions')
            batched_release_trajectory = None
            batched_collision_wall_s = 0.0
            if ACTIVE_SCENE_NAME == 'conveyor' and selected_predrop_goal is not None and (fast_path_only or (self.planner.robot_family == 'piper' and self.args.suction_ik_solver == 'analytic')):
                batch_started = time.perf_counter()
                batched_segments = self.planner.plan_joint_goal_segments_interpolated(joint_names, joint_positions, [selected_predrop_goal], [1.1], [self.args.interpolated_joint_speed], collision_sample_counts=[24])
                batched_collision_wall_s = time.perf_counter() - batch_started
                if len(batched_segments) == 1 and batched_segments[0].success:
                    trajectory = batched_segments[0]
                    cartesian_release = self.planner.plan_cartesian_line_interpolated(joint_names, trajectory.selected_goal, option_release, option_quaternion, minimum_duration_s=self.args.release_lower_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005)
                    if cartesian_release.success:
                        batched_release_trajectory = cartesian_release
            if batched_release_trajectory is not None:
                start_state_valid = True
                start_state_status = 'BATCH_INTERPOLATED_COLLISION_FREE'
                start_state_overlaps = []
            else:
                (start_state_valid, start_state_status) = self.planner.check_state(joint_names, joint_positions)
                start_state_overlaps = self.planner.self_collision_overlaps(joint_names, joint_positions)[:16] if not start_state_valid else []
                trajectory = self.planner.plan_pose_interpolated(joint_names, joint_positions, option_predrop, option_quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, allow_start_state_collision=True, selected_goal_positions=selected_predrop_goal)
            interpolated_efficiency = self.planner.trajectory_tcp_path_efficiency(trajectory) if trajectory.success else None
            interpolated_status = trajectory.status
            cartesian_line_status = None
            self_collision_route_rejected = not trajectory.success and 'INVALID_START_STATE_SELF_COLLISION' in str(interpolated_status)
            if not fast_path_only and trajectory.success and (interpolated_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY):
                cartesian_line = self.planner.plan_cartesian_line_interpolated(joint_names, joint_positions, option_predrop, option_quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    cartesian_efficiency = self.planner.trajectory_tcp_path_efficiency(cartesian_line)
                    if cartesian_efficiency < interpolated_efficiency:
                        trajectory = cartesian_line
                        interpolated_efficiency = cartesian_efficiency
                        cartesian_line_status = 'CARTESIAN_LOW_CURVATURE'
            elif not fast_path_only and (not self_collision_route_rejected) and (not trajectory.success or interpolated_efficiency > 1.35):
                cartesian_line = self.planner.plan_cartesian_line_interpolated(joint_names, joint_positions, option_predrop, option_quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    trajectory = cartesian_line
                else:
                    continuous_trajectory = self.planner.plan_pose_continuous(joint_names, joint_positions, option_predrop, option_quaternion, max_attempts=self.args.drop_plan_attempts, timeout=min(self.args.drop_plan_timeout, max(0.25, self.args.drop_plan_total_timeout - elapsed)))
                    if continuous_trajectory.success or not trajectory.success:
                        trajectory = continuous_trajectory
            final_efficiency = self.planner.trajectory_tcp_path_efficiency(trajectory) if trajectory.success else None
            if not fast_path_only and ACTIVE_SCENE_NAME == 'conveyor' and trajectory.success and (final_efficiency is not None) and (final_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY):
                continuous_trajectory = self.planner.plan_pose_continuous(joint_names, joint_positions, option_predrop, option_quaternion, max_attempts=self.args.drop_plan_attempts, timeout=min(self.args.drop_plan_timeout, max(0.25, self.args.drop_plan_total_timeout - elapsed)))
                if continuous_trajectory.success:
                    continuous_efficiency = self.planner.trajectory_tcp_path_efficiency(continuous_trajectory)
                    if continuous_efficiency < final_efficiency:
                        trajectory = continuous_trajectory
                        final_efficiency = continuous_efficiency
                        cartesian_line_status = 'TRAJOPT_LOW_CURVATURE'
            corridor_route = None
            if not fast_path_only:
                (trajectory, final_efficiency, corridor_route) = self._try_overhead_conveyor_corridor(joint_names, joint_positions, option_predrop, option_quaternion, trajectory, final_efficiency, force=bool(option.get('force_overhead_corridor', False)))
            if corridor_route and corridor_route.get('selected'):
                cartesian_line_status = 'OVERHEAD_CORRIDOR'
            graph_recovery = None
            remaining_budget = self.args.drop_plan_total_timeout - (time.perf_counter() - wall_started)
            if self.planner.robot_family == 'piper' and (not fast_path_only) and (not trajectory.success) and start_state_valid and (selected_predrop_goal is not None) and (graph_recovery_count < 2) and (remaining_budget >= 0.25):
                graph_recovery_count += 1
                graph_started = time.perf_counter()
                graph_plan = self.planner.plan_joint_positions(joint_names, joint_positions, selected_predrop_goal, max_attempts=self.args.drop_plan_attempts, timeout=min(self.args.drop_plan_timeout, remaining_budget), enable_graph=True)
                graph_recovery = {'success': graph_plan.success, 'status': graph_plan.status, 'wall_s': time.perf_counter() - graph_started, 'endpoint_source': 'analytic_ik'}
                if graph_plan.success:
                    trajectory = graph_plan
                    final_efficiency = self.planner.trajectory_tcp_path_efficiency(trajectory)
            elbow_singularity_margin_rad = None
            elbow_singularity_rejected = False
            if trajectory.success and ACTIVE_SCENE_NAME == 'conveyor':
                elbow_index = tuple(joint_names).index('joint3')
                elbow_singularity_margin_rad = float(np.min(np.abs(np.atleast_2d(trajectory.positions)[:, elbow_index])))
                elbow_singularity_rejected = False
            release_trajectory = None
            release_segment = None
            release_candidates = []
            if trajectory.success and batched_release_trajectory is not None:
                release_trajectory = batched_release_trajectory
                release_segment = {'release_position': list(option_release), 'height_offset_m': 0.0, 'success': True, 'acceptable': True, 'status': batched_release_trajectory.status, 'sample_count': len(np.atleast_2d(batched_release_trajectory.positions)), 'distance_m': float(np.linalg.norm(np.asarray(option_predrop, dtype=np.float64) - np.asarray(option_release, dtype=np.float64))), 'support_contact_exemption': False, 'temporarily_disabled_obstacles': [], 'batched_with_predrop': True, 'batched_collision_wall_s': batched_collision_wall_s}
                release_candidates = [release_segment]
            elif trajectory.success:
                (release_trajectory, release_segment, release_candidates) = self._plan_release_segment(joint_names, trajectory.selected_goal, option_predrop, option_release, option_quaternion)
            release_segment_acceptable = bool(release_trajectory and release_trajectory.success)
            retreat_trajectory = None
            retreat_planned_without_payload = False
            if release_segment_acceptable and ACTIVE_SCENE_NAME != 'conveyor':
                retreat_trajectory = self._plan_release_egress(joint_names, release_trajectory.selected_goal, (option_predrop[0], option_predrop[1], SCENE2_RELEASE_RETREAT_TCP_Z_M if ACTIVE_SCENE_NAME == 'conveyor' else TRANSPORT_CLEARANCE_TCP_Z_M), option_quaternion)
            planned_option = {**option, 'release_position': release_segment['release_position'] if release_segment is not None else list(option_release), 'release_height_offset_m': release_segment['height_offset_m'] if release_segment is not None else None}
            attempts.append({**planned_option, 'planner_success': trajectory.success, 'planner_status': trajectory.status, 'requested_drop_quaternion_wxyz': requested_quaternion, 'preserved_transport_roll': option_preserves_transport_roll, 'start_state_valid': start_state_valid, 'start_state_status': start_state_status, 'start_state_self_collision_overlaps': start_state_overlaps, 'interpolated_status': interpolated_status, 'self_collision_route_rejected': self_collision_route_rejected, 'elbow_singularity_margin_rad': elbow_singularity_margin_rad, 'elbow_singularity_rejected': elbow_singularity_rejected, 'cartesian_line_status': cartesian_line_status, 'batched_predrop_release_collision_wall_s': batched_collision_wall_s, 'batched_predrop_release_used': bool(batched_release_trajectory is not None), 'interpolated_tcp_path_efficiency': interpolated_efficiency, 'final_tcp_path_efficiency': final_efficiency, 'overhead_corridor': corridor_route, 'graph_recovery': graph_recovery, 'wall_duration_s': time.perf_counter() - attempt_started, 'release_segment_success': bool(release_segment and release_segment['success']), 'release_segment_acceptable': release_segment_acceptable, 'release_segment_status': release_segment['status'] if release_segment is not None else 'NO_RELEASE_CANDIDATE' if trajectory.success else 'PREDROP_PLAN_FAILED', 'release_height_candidates': release_candidates, 'retreat_segment_success': bool(retreat_trajectory and retreat_trajectory.success), 'retreat_segment_status': retreat_trajectory.status if retreat_trajectory is not None else 'DEFERRED_UNTIL_POST_DETACH' if release_segment_acceptable and ACTIVE_SCENE_NAME == 'conveyor' else 'RELEASE_SEGMENT_FAILED', 'retreat_planned_without_payload': retreat_planned_without_payload})
            if trajectory.success and release_segment_acceptable:
                if not self.tool_release_goal_clear(release_trajectory.selected_goal):
                    attempts[-1]['jaw_release_goal_rejected'] = True
                    continue
                result = {'trajectory': trajectory, 'release_trajectory': release_trajectory, 'release_segment': release_segment, 'retreat_trajectory': retreat_trajectory, 'selected_option': planned_option, 'attempts': attempts, 'lift_ik_candidates': [], 'status': trajectory.status, 'wall_duration_s': time.perf_counter() - wall_started}
                if final_efficiency is not None and final_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY:
                    return result
                high_curvature_fallbacks.append((float(final_efficiency), result))
        if high_curvature_fallbacks:
            (_, result) = min(high_curvature_fallbacks, key=lambda item: item[0])
            result['attempts'] = attempts
            result['status'] = f"HIGH_CURVATURE_FALLBACK:{result['status']}"
            result['wall_duration_s'] = time.perf_counter() - wall_started
            return result
        return {'trajectory': None, 'release_trajectory': None, 'release_segment': None, 'retreat_trajectory': None, 'selected_option': None, 'attempts': attempts, 'lift_ik_candidates': [], 'status': attempts[-1]['planner_status'] if attempts else 'NO_DROP_OPTIONS', 'wall_duration_s': time.perf_counter() - wall_started}

    def _plan_drop_from_predicted_lift(self, joint_names, contact_joint_positions, lift_position, lift_quaternion, drop_quaternion, drop_options, predicted_lift_joint_positions=None):
        """Plan from the predicted lift IK state while Isaac executes the lift."""
        wall_started = time.perf_counter()
        profile_timings = {}
        profile_counts = {}

        def profile_call(name, function, *args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                profile_timings[name] = profile_timings.get(name, 0.0) + (time.perf_counter() - started)
                profile_counts[f'{name}_calls'] = profile_counts.get(f'{name}_calls', 0) + 1

        def finish(result):
            total_wall = time.perf_counter() - wall_started
            profile_timings['unattributed_python_and_control'] = max(0.0, total_wall - sum(profile_timings.values()))
            profile_timings['total'] = total_wall
            result['planning_profile'] = {'timing_seconds': dict(profile_timings), 'counts': dict(profile_counts)}
            result['wall_duration_s'] = total_wall
            return result
        if predicted_lift_joint_positions is None:
            (_, selected_lift, lift_ik_records) = profile_call('predicted_lift_ik', self.planner.solve_continuous_goal, joint_names, contact_joint_positions, lift_position, lift_quaternion)
            predicted_lift_joints = selected_lift[0].detach().cpu().numpy().astype(float).tolist() if selected_lift is not None else None
        else:
            predicted_lift_joints = np.asarray(predicted_lift_joint_positions, dtype=np.float64).tolist()
            selected_lift = predicted_lift_joints
            lift_ik_records = [{'source': 'reused_short_lift_validation_goal', 'joint_positions': predicted_lift_joints}]
            profile_counts['predicted_lift_ik_reused'] = 1
        attempts = []
        high_curvature_fallbacks = []
        if selected_lift is None:
            return finish({'trajectory': None, 'release_trajectory': None, 'release_segment': None, 'selected_option': None, 'attempts': attempts, 'lift_ik_candidates': lift_ik_records, 'status': 'LIFT_IK_FAIL'})
        reference_lift_joints = np.asarray(predicted_lift_joints, dtype=np.float64)

        def cached_drop_joint_distance(option):
            selected = self.planner.nearest_cached_joint_candidate(joint_names, reference_lift_joints, option.get('predrop_joint_candidates', []))
            if selected is None:
                selected = option.get('predrop_joint_positions')
            return float(np.linalg.norm(np.asarray(selected, dtype=np.float64) - reference_lift_joints)) if selected is not None else float('inf')
        for option in sorted(drop_options, key=lambda option: (not option.get('predrop_camera_clear', False), cached_drop_joint_distance(option))):
            elapsed = time.perf_counter() - wall_started
            if attempts and elapsed >= self.args.drop_plan_total_timeout:
                break
            option_predrop = tuple(option['predrop_position'])
            option_release = tuple(option['release_position'])
            option_quaternion = tuple(option.get('drop_quaternion_wxyz', drop_quaternion))
            attempt_started = time.perf_counter()
            cached_predrop_goal = self.planner.nearest_cached_joint_candidate(joint_names, predicted_lift_joints, option.get('predrop_joint_candidates', []))
            trajectory = profile_call('predrop_interpolated_planning', self.planner.plan_pose_interpolated, joint_names, predicted_lift_joints, option_predrop, option_quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, selected_goal_positions=cached_predrop_goal or option.get('predrop_joint_positions'))
            interpolated_efficiency = profile_call('path_metrics', self.planner.trajectory_tcp_path_efficiency, trajectory) if trajectory.success else None
            interpolated_status = trajectory.status
            cartesian_line_status = None
            if trajectory.success and interpolated_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY:
                cartesian_line_status = 'SKIPPED_HIGH_CURVATURE'
            elif not trajectory.success or interpolated_efficiency > 1.35:
                cartesian_line = profile_call('predrop_cartesian_fallback', self.planner.plan_cartesian_line_interpolated, joint_names, predicted_lift_joints, option_predrop, option_quaternion, minimum_duration_s=1.1, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                cartesian_line_status = cartesian_line.status
                if cartesian_line.success:
                    trajectory = cartesian_line
                else:
                    continuous_trajectory = profile_call('predrop_trajopt_fallback', self.planner.plan_pose_continuous, joint_names, predicted_lift_joints, option_predrop, option_quaternion, max_attempts=self.args.drop_plan_attempts, timeout=min(self.args.drop_plan_timeout, max(0.25, self.args.drop_plan_total_timeout - elapsed)))
                    if continuous_trajectory.success or not trajectory.success:
                        trajectory = continuous_trajectory
            final_efficiency = profile_call('path_metrics', self.planner.trajectory_tcp_path_efficiency, trajectory) if trajectory.success else None
            if ACTIVE_SCENE_NAME == 'conveyor' and trajectory.success and (final_efficiency is not None) and (final_efficiency > MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY):
                continuous_trajectory = profile_call('high_curvature_trajopt', self.planner.plan_pose_continuous, joint_names, predicted_lift_joints, option_predrop, option_quaternion, max_attempts=self.args.drop_plan_attempts, timeout=min(self.args.drop_plan_timeout, max(0.25, self.args.drop_plan_total_timeout - elapsed)))
                if continuous_trajectory.success:
                    continuous_efficiency = profile_call('path_metrics', self.planner.trajectory_tcp_path_efficiency, continuous_trajectory)
                    if continuous_efficiency < final_efficiency:
                        trajectory = continuous_trajectory
                        final_efficiency = continuous_efficiency
                        cartesian_line_status = 'TRAJOPT_LOW_CURVATURE'
            (trajectory, final_efficiency, corridor_route) = profile_call('overhead_corridor_check', self._try_overhead_conveyor_corridor, joint_names, predicted_lift_joints, option_predrop, option_quaternion, trajectory, final_efficiency, force=bool(option.get('force_overhead_corridor', False)))
            if corridor_route and corridor_route.get('selected'):
                cartesian_line_status = 'OVERHEAD_CORRIDOR'
            release_trajectory = None
            release_segment = None
            release_candidates = []
            if trajectory.success:
                (release_trajectory, release_segment, release_candidates) = profile_call('release_segment_planning', self._plan_release_segment, joint_names, trajectory.selected_goal, option_predrop, option_release, option_quaternion)
            release_segment_acceptable = bool(release_trajectory and release_trajectory.success)
            retreat_trajectory = None
            retreat_planned_without_payload = False
            if release_segment_acceptable and ACTIVE_SCENE_NAME != 'conveyor':
                retreat_trajectory = profile_call('release_egress_planning', self._plan_release_egress, joint_names, release_trajectory.selected_goal, (option_predrop[0], option_predrop[1], SCENE2_RELEASE_RETREAT_TCP_Z_M if ACTIVE_SCENE_NAME == 'conveyor' else TRANSPORT_CLEARANCE_TCP_Z_M), option_quaternion)
            planned_option = {**option, 'drop_quaternion_wxyz': tuple(option_quaternion), 'release_position': release_segment['release_position'] if release_segment is not None else list(option_release), 'release_height_offset_m': release_segment['height_offset_m'] if release_segment is not None else None}
            attempts.append({**planned_option, 'planner_success': trajectory.success, 'planner_status': trajectory.status, 'interpolated_status': interpolated_status, 'cartesian_line_status': cartesian_line_status, 'interpolated_tcp_path_efficiency': interpolated_efficiency, 'final_tcp_path_efficiency': final_efficiency, 'overhead_corridor': corridor_route, 'wall_duration_s': time.perf_counter() - attempt_started, 'release_segment_success': bool(release_segment and release_segment['success']), 'release_segment_acceptable': release_segment_acceptable, 'release_segment_status': release_segment['status'] if release_segment is not None else 'NO_RELEASE_CANDIDATE' if trajectory.success else 'PREDROP_PLAN_FAILED', 'release_height_candidates': release_candidates, 'retreat_segment_success': bool(retreat_trajectory and retreat_trajectory.success), 'retreat_segment_status': retreat_trajectory.status if retreat_trajectory is not None else 'DEFERRED_UNTIL_POST_DETACH' if release_segment_acceptable and ACTIVE_SCENE_NAME == 'conveyor' else 'RELEASE_SEGMENT_FAILED', 'retreat_planned_without_payload': retreat_planned_without_payload})
            if trajectory.success and release_segment_acceptable:
                result = {'trajectory': trajectory, 'release_trajectory': release_trajectory, 'release_segment': release_segment, 'retreat_trajectory': retreat_trajectory, 'selected_option': planned_option, 'attempts': attempts, 'lift_ik_candidates': lift_ik_records, 'predicted_lift_joints': predicted_lift_joints, 'status': trajectory.status, 'wall_duration_s': time.perf_counter() - wall_started}
                if final_efficiency is not None and final_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY:
                    return finish(result)
                high_curvature_fallbacks.append((float(final_efficiency), result))
        if high_curvature_fallbacks:
            (_, result) = min(high_curvature_fallbacks, key=lambda item: item[0])
            result['attempts'] = attempts
            result['status'] = f"HIGH_CURVATURE_FALLBACK:{result['status']}"
            result['wall_duration_s'] = time.perf_counter() - wall_started
            return finish(result)
        return finish({'trajectory': None, 'release_trajectory': None, 'release_segment': None, 'retreat_trajectory': None, 'selected_option': None, 'attempts': attempts, 'lift_ik_candidates': lift_ik_records, 'predicted_lift_joints': predicted_lift_joints, 'status': attempts[-1]['planner_status'] if attempts else 'NO_DROP_OPTIONS'})

    def _plan_release_egress(self, joint_names, release_joint_positions, retreat_position, quaternion):
        """Plan the short upward egress without conservative bin obstacles."""
        disabled = list(self.release_egress_obstacle_names())
        if ACTIVE_SCENE_NAME != 'conveyor':
            disabled.extend((box['name'] for box in self.delivered_boxes))
        for name in disabled:
            self.planner.enable_obstacle(name, False)
        try:
            trajectory = self.planner.plan_pose_interpolated(joint_names, release_joint_positions, retreat_position, quaternion, minimum_duration_s=self.args.release_retreat_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
        finally:
            for name in disabled:
                self.planner.enable_obstacle(name, True)
        if trajectory.success and trajectory.positions is not None:
            positions = np.atleast_2d(trajectory.positions)
            joint_span = float(np.max(np.abs(positions[-1] - positions[0])))
            if joint_span > 1.2:
                return PlannedTrajectory(False, f'RELEASE_EGRESS_JOINT_SPAN:{joint_span:.3f}', trajectory.joint_names, selected_goal=trajectory.selected_goal, ik_candidates=trajectory.ik_candidates)
        return trajectory

    def _plan_release_segment(self, joint_names, predrop_joint_positions, option_predrop, option_release, option_quaternion):
        """Plan a collision-checked drop descent with bounded hover fallback.

            Parcel height comes from the perceived OBB, so the nominal belt-contact
            release point can occasionally fall on an unreachable UR10 IK boundary.
            A conveyor can safely accept a short free drop; retain the exact target
            first, then only raise it in small, fully planned increments.
            """
        requested = np.asarray(option_release, dtype=np.float64)
        predrop = np.asarray(option_predrop, dtype=np.float64)
        candidates = []
        release_support_obstacles = self.release_egress_obstacle_names() if ACTIVE_SCENE_NAME == 'conveyor' else []
        planning_passes = [([], False)]
        if release_support_obstacles:
            planning_passes.append((release_support_obstacles, True))
        for (disabled_obstacles, support_contact_exemption) in planning_passes:
            for name in disabled_obstacles:
                self.planner.enable_obstacle(name, False)
            try:
                for offset_m in (0.0, 0.025, 0.05, 0.075, 0.08, 0.085):
                    release = requested.copy()
                    release[2] += offset_m
                    if release[2] >= predrop[2] - 1e-06:
                        continue
                    if ACTIVE_SCENE_NAME == 'conveyor':
                        trajectory = self.planner.plan_cartesian_line_interpolated(joint_names, predrop_joint_positions, tuple(release), option_quaternion, minimum_duration_s=self.args.release_lower_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed, sample_spacing_m=0.005, startup_phase_blend=0.5 if self.planner.robot_family == 'piper' else 0.0)
                    else:
                        trajectory = self.planner.plan_pose_interpolated(joint_names, predrop_joint_positions, tuple(release), option_quaternion, minimum_duration_s=self.args.release_lower_duration, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                    record = {'release_position': release.tolist(), 'height_offset_m': offset_m, 'success': bool(trajectory.success), 'acceptable': bool(trajectory.success), 'status': trajectory.status, 'sample_count': len(np.atleast_2d(trajectory.positions)) if trajectory.positions is not None else 0, 'distance_m': float(np.linalg.norm(predrop - release)), 'support_contact_exemption': support_contact_exemption, 'temporarily_disabled_obstacles': disabled_obstacles}
                    candidates.append(record)
                    if trajectory.success:
                        return (trajectory, record, candidates)
            finally:
                for name in disabled_obstacles:
                    self.planner.enable_obstacle(name, True)
        return (None, None, candidates)

    def _try_overhead_conveyor_corridor(self, joint_names, start_joint_positions, target_position, target_quaternion, direct_trajectory, direct_efficiency, force=False):
        """Replace a folding direct transport with a clearance-preserving route."""
        if ACTIVE_SCENE_NAME != 'conveyor' or (not force and direct_trajectory.success and (direct_efficiency is not None) and (direct_efficiency <= MAX_CONVEYOR_ATTACHED_TCP_PATH_EFFICIENCY)):
            return (direct_trajectory, direct_efficiency, None)
        (start_position, _) = self.planner.tcp_pose(joint_names, start_joint_positions)
        target_position = np.asarray(target_position, dtype=np.float64)
        clearance_base = max(float(start_position[2]), float(target_position[2]), self.transport_clearance_tcp_z)
        routes = []
        for clearance_offset in (0.06, 0.12):
            clearance_z = clearance_base + clearance_offset
            waypoints = (np.asarray([start_position[0], start_position[1], clearance_z], dtype=np.float64), np.asarray([target_position[0], target_position[1], clearance_z], dtype=np.float64), target_position)
            legs = []
            current_joints = start_joint_positions
            for waypoint in waypoints:
                leg = self.planner.plan_pose_interpolated(joint_names, current_joints, waypoint, target_quaternion, minimum_duration_s=0.75, maximum_joint_speed_rad_s=self.args.interpolated_joint_speed)
                legs.append(leg)
                if not leg.success:
                    break
                current_joints = leg.selected_goal
            route = {'waypoints_m': [waypoint.tolist() for waypoint in waypoints], 'leg_statuses': [leg.status for leg in legs]}
            if len(legs) != len(waypoints) or not all((leg.success for leg in legs)):
                routes.append(route)
                continue
            corridor_trajectory = PlannedTrajectory(success=True, status='CORRIDOR_' + str(legs[-1].status), joint_names=direct_trajectory.joint_names, positions=np.vstack([np.atleast_2d(legs[0].positions), *[np.atleast_2d(leg.positions)[1:] for leg in legs[1:]]]), velocities=np.vstack([np.atleast_2d(legs[0].velocities), *[np.atleast_2d(leg.velocities)[1:] for leg in legs[1:]]]), selected_goal=legs[-1].selected_goal, ik_candidates=[candidate for leg in legs for candidate in leg.ik_candidates or []], interpolation_dt=legs[0].interpolation_dt)
            corridor_efficiency = self.planner.trajectory_tcp_path_efficiency(corridor_trajectory)
            route['tcp_path_efficiency'] = corridor_efficiency
            route['selected'] = bool(force or not direct_trajectory.success or direct_efficiency is None or (corridor_efficiency < direct_efficiency))
            routes.append(route)
            if route['selected']:
                return (corridor_trajectory, corridor_efficiency, route)
        return (direct_trajectory, direct_efficiency, {'routes': routes})
