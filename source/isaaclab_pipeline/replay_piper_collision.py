"""Replay a failed loaded transfer without running perception or physics."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.curobo_planner import Ur10CuroboPlanner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnose-only", action="store_true")
    args = parser.parse_args()
    stop = json.loads((args.cycle / "payload_safe_stop.json").read_text())
    snapshot = stop["planner_collision_snapshot"]
    world = json.loads((args.cycle / "planner_world.json").read_text())
    drop = json.loads((args.cycle / "drop_target.json").read_text())
    planner = Ur10CuroboPlanner(warmup=False)
    from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

    planner.update_world(world["cuboids"])
    checker = planner.motion_gen.world_collision
    checker._env_obbs_names[0] = list(snapshot["obb_names"])
    for tensor, key in zip(checker._cube_tensor_list, (
        "obb_dimensions", "obb_inverse_poses", "obb_enabled",
    )):
        tensor[0].copy_(planner.torch.as_tensor(
            snapshot[key], dtype=tensor.dtype, device=tensor.device,
        ))
    planner.motion_gen.attach_spheres_to_robot(
        sphere_tensor=planner.tensor_args.to_device(snapshot["attached_link_spheres"]),
        link_name="ee_suction_link",
    )
    start_values = stop["joint_positions"]
    if args.diagnose_only:
        diagnostic_state = snapshot.get("last_invalid_state") or {}
        start_values = diagnostic_state.get("joint_positions", start_values)
        state = planner.joint_state(planner.joint_names, start_values)
        spheres = planner.motion_gen.compute_kinematics(state).robot_spheres[0].detach().cpu().numpy()
        config = planner.motion_gen.kinematics.kinematics_config
        indices = config.link_sphere_idx_map.detach().cpu().numpy()
        names = {int(index): name for name, index in config.link_name_to_idx_map.items()}
        overlaps = []
        for name, size, inverse, enabled in zip(
            snapshot['obb_names'], snapshot['obb_dimensions'],
            snapshot['obb_inverse_poses'], snapshot['obb_enabled'],
        ):
            if not name or not enabled:
                continue
            inverse = np.asarray(inverse)
            rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
            local = spheres[:, :3] @ rotation.T + inverse[:3]
            q = np.abs(local) - np.asarray(size[:3]) / 2
            distance = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)
            penetration = spheres[:, 3] - distance
            for index in np.flatnonzero((penetration > 0) & (spheres[:, 3] > 0)):
                overlaps.append({'link': names[int(indices[index])], 'obstacle': name,
                                 'sphere_index': int(index), 'penetration_m': float(penetration[index])})
        overlaps.sort(key=lambda item: -item['penetration_m'])
        report = {'scope': 'saved_world_sphere_obb_geometric_diagnostic',
                  'joint_state_source': (
                      'planner_collision_snapshot.last_invalid_state'
                      if diagnostic_state.get('joint_positions') is not None
                      else 'payload_safe_stop.joint_positions'
                  ),
                  'state_valid': planner.check_state(planner.joint_names, start_values),
                  'overlaps': overlaps,
                  'note': 'Geometric overlap only; does not bypass planner collision constraints.'}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    results = []
    for option in drop["actual_drop_retry"]["attempts"]:
        goal_values = option["predrop_joint_positions"]
        for graph in (False, True):
            planner.reset_seed()
            started = time.perf_counter()
            result = planner.motion_gen.plan_single_js(
                planner.joint_state(planner.joint_names, start_values),
                planner.joint_state(planner.joint_names, goal_values),
                MotionGenPlanConfig(
                    enable_graph=graph, enable_graph_attempt=None,
                    enable_opt=True, max_attempts=4, timeout=4.0,
                    use_start_state_as_retract=True, enable_finetune_trajopt=True,
                ),
            )
            record = {
                "roll": option["drop_roll_index"], "graph": graph,
                "success": bool(result.success.item()), "status": str(result.status),
                "wall_s": time.perf_counter() - started,
                "start_check": planner.check_state(planner.joint_names, start_values),
                "goal_check": planner.check_state(planner.joint_names, goal_values),
                "self_check_enabled": planner.motion_gen.rollout_fn.robot_self_collision_constraint.enabled,
            }
            if record["success"]:
                trajectory = result.get_interpolated_plan().get_ordered_joint_state(list(planner.joint_names))
                positions = np.atleast_2d(trajectory.position.detach().cpu().numpy())
                record["all_samples_valid"] = all(planner.check_states(planner.joint_names, positions))
                record["sample_count"] = len(positions)
            print(json.dumps(record), flush=True)
            results.append(record)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "scope": "recorded_loaded_transfer_collision_replay_only",
        "cycle": str(args.cycle.resolve()), "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
