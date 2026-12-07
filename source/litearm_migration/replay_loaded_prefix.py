"""Compare actual loaded searches with and without the rejected lift prefix."""
import json
import os
import threading
import time
from pathlib import Path

import numpy as np


def archived_inputs(directory):
    cycle = int(directory.name.removeprefix('cycle_'))
    get = lambda name: json.loads((directory/name).read_text())
    world = get('actual_loaded_fallback_model.json')
    report = get('loaded_hint_adoption.json')
    selected = get('selected_grasp.json')
    summary = json.loads((directory.parent/'run_summary.json').read_text())
    prefix = report['actual_loaded_reuse']['lift_prefix_proposal']
    target = next(box for box in world['boxes'] if box['name'] == prefix['target'])
    if (target['name'] != selected['target']['name']
            or target['index'] != selected['target']['index']):
        raise ValueError('Archived lift and live payload identities differ')
    released = {row['target'] for row in summary['picks'] if row['cycle'] < cycle}
    finished = {box['index'] for box in world['boxes'] if box['name'] in released}
    return world, report, selected, target, finished


def run(task, directory):
    from isaaclab_pipeline.grasp_lookahead import bind_planning_resources, detached_snapshot
    from isaaclab_pipeline.grasp_runtime_io import write_json
    from . import ik_compat
    from .loaded_reuse import retain_prefix
    from .release_batch import actual_scope

    world, report, choice, target, finished = archived_inputs(Path(directory))
    prefix = report['actual_loaded_reuse']['lift_prefix_proposal']
    start = np.asarray(prefix['positions_rad'][0], dtype=float)
    resources = task.loaded_hint_resources_future.result()
    names = tuple(prefix['joint_names'])
    if names != resources.planner.joint_names:
        raise ValueError('Archived lift joint order differs from planner')
    key = 'LITEARM_REUSE_REJECTED_PREFIX'
    previous = os.environ.get(key)
    rows = []
    try:
        for index, value in enumerate(('0', '1', '1', '0')):
            os.environ[key] = value
            local = detached_snapshot(task, start, world['boxes'], world['robot_frame_world_m'],
                                      task.out/f'{index}_prefix_{value}', threading.Event())
            local.attached = target['index']
            local.finished = finished.copy()
            local.source_loaded_hint = None
            bind_planning_resources(local, resources)
            local.robot.data.joint_pos[0, local.hand_ids] = resources.planner.torch.as_tensor(
                world['hand_joints_rad'], dtype=local.robot.data.joint_pos.dtype)
            local.sync_world()
            tool, obj, _ = local.carried_pose()
            parameters = local.timing_parameters()
            hold = float(local.robot.data.joint_pos[0, local.drive_ids[0]])
            resources.planner.reset_seed()
            if ik_compat._solver is not None:
                ik_compat._solver.solver.reset_seed()
            if value == '1':
                # The original run left the reusable-prefix flag off.
                report['actual_loaded_reuse']['collision_check']['litearm_prefix_revalidation_required'] = True
            retain_prefix(local, report)
            begin = time.perf_counter()
            plan = actual_scope(local.plan_loaded_transfer)(target, start=start, tool=tool, obj=obj,
                parameters=parameters, hand_angle=hold, lift_choice=choice)
            elapsed = time.perf_counter()-begin
            result = (plan.prepared_loaded_route['preparation'] if plan.success else {})
            rows.append(dict(prefix=value, warmup=index < 2, wall_s=elapsed,
                success=plan.success, status=plan.status,
                extraction_modes=[row['planning_mode'] for row in result.get('extraction_attempts', [])
                                  if 'planning_mode' in row],
                validated_prefix=(local.cycle_dir/'litearm_prefix_revalidation.json').exists(),
                prefix_details=result.get('cached_loaded_route_validation')))
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    write_json(task.out/'loaded_prefix_replay.json', dict(
        source=str(directory), rows=rows, target=target['name'], execution_started=False,
        scope='Same archived post-wait payload world and pre-wait anchor in all modes'))
