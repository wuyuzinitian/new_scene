"""Run identical archived next-pick selections without executing any motion."""
import json
import os
from pathlib import Path
import threading
import time

import numpy as np


def load_inputs(directory):
    world = json.loads((Path(directory)/'planning_world_rank_0.json').read_text())
    retry = world['source_retry_state']
    if retry['schema_version'] != 1:
        raise ValueError('Unknown archived retry state schema')
    prediction = Path(world['perception_predictions'])
    metadata = json.loads(prediction.with_name('grasp_metadata.json').read_text())
    if metadata['selected_instance_rank'] != world['selected_instance_rank']:
        raise ValueError('Archived prediction rank does not match planning world')
    if metadata.get('gt_used') or metadata.get('h5_used'):
        raise ValueError('Replay requires RGB-D model predictions without GT or H5')
    return world, dict(predictions=str(prediction), metadata=metadata)


def restore_retry_state(snapshot, retry):
    from isaaclab_pipeline.execution_failures import FailedExtractionRegistry

    snapshot.finished = set(retry['finished_indices'])
    snapshot.deferred = set(retry['deferred_indices'])
    snapshot.failed_poses = [np.asarray(p, dtype=float) for p in retry['failed_poses_robot_m']]
    snapshot.released_departure_target = retry['released_departure_obstacle']
    snapshot.released_departure_cycle = None
    registry = retry['extraction_registry']
    instance = FailedExtractionRegistry(registry['maximum_attempts'], registry['tolerance_m'])
    instance.records = [dict(center=np.asarray(row['center'], dtype=float),
                             size=np.asarray(row['size'], dtype=float), attempts=row['attempts'])
                        for row in registry['records']]
    snapshot.source_failed_extractions = instance


def run(task, directory):
    from isaaclab_pipeline.grasp_lookahead import bind_planning_resources, detached_snapshot, profiled_call
    from isaaclab_pipeline.grasp_runtime_io import write_json
    from . import ik_compat
    from .approach_graph import warm

    world, response = load_inputs(directory)
    resources = task.planning_resources_future.result()
    if resources.planner.model_provenance != world['robot_collision_model']:
        raise ValueError('Archived and replay robot collision models differ')

    def snapshot(path):
        value = detached_snapshot(task, world['arm_q'], world['boxes'],
                                  world['robot_frame_world_m'], path, threading.Event())
        restore_retry_state(value, world['source_retry_state'])
        value.robot.data.joint_pos[0, value.hand_ids] = resources.planner.torch.as_tensor(
            world['hand_joints_rad'], dtype=value.robot.data.joint_pos.dtype)
        bind_planning_resources(value, resources)
        value.sync_world()
        return value

    warm(snapshot(task.out/'startup_next_pick_geometry'))
    switches = os.environ.get('LITEARM_REPLAY_NEXT_PICK_SWITCH', 'LITEARM_BATCH_RELEASE_EGRESS')
    allowed = {'LITEARM_BATCH_RELEASE_EGRESS', 'LITEARM_MIXED_PAD_CERTIFICATES',
               'LITEARM_APPROACH_PREFIX_REJECT', 'LITEARM_BATCH_INSERTION_IK',
               'LITEARM_DEDUP_RELEASE_EGRESS', 'LITEARM_WIDE_APPROACH_GRAPH',
               'LITEARM_BATCH_FIXTURE_DISTANCE', 'LITEARM_TEST_TOP_APPROACH_50',
               'LITEARM_REJECT_UNREACHABLE_WRISTS', 'LITEARM_REUSE_ENDPOINT_IK'}
    if switches not in allowed:
        raise ValueError('Unsupported replay comparison switch')
    previous = os.environ.get(switches)
    rows = []
    try:
        for index, value in enumerate(('0', '1', '1', '0')):
            os.environ[switches] = value
            if switches == 'LITEARM_WIDE_APPROACH_GRAPH':
                warm(snapshot(task.out/'startup_next_pick_geometry'))
            resources.planner.reset_seed()
            if ik_compat._solver is not None:
                ik_compat._solver.solver.reset_seed()
            local = snapshot(task.out/f'{index}_mode_{value}')
            began = time.perf_counter()
            choice = profiled_call('LITEARM_REPLAY_NEXT_PICK_PROFILE',
                                   local.cycle_dir/'cpu_profile.json', local.select, response)
            elapsed = time.perf_counter()-began
            rows.append(dict(flag=value, warmup=index < 2, wall_s=elapsed,
                candidate=choice.get('candidate') if choice else None,
                target=choice['target']['name'] if choice else None,
                pregrasp_status=choice['pregrasp'].status if choice else None,
                contact_status=choice['contact'].status if choice else None,
                directory=str(local.cycle_dir)))
    finally:
        if previous is None:
            os.environ.pop(switches, None)
        else:
            os.environ[switches] = previous
    write_json(task.out/'next_pick_replay.json', dict(source=str(directory),
        switch=switches, execution_started=False, rows=rows))
