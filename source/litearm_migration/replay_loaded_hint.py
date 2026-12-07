"""Compare loaded-hint planning on the same archived contact and scene."""
from concurrent.futures import Future
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np


def archived_inputs(directory):
    directory = Path(directory)
    cycle = int(directory.name.removeprefix('cycle_'))
    grasp = json.loads((directory/'selected_grasp.json').read_text())
    model = json.loads((directory/'loaded_hint_wait_model.json').read_text())
    summary = json.loads((directory.parent/'run_summary.json').read_text())
    paths = sorted(directory.glob('trajectory_*_approach_contact.npz'))
    if not paths:
        raise ValueError('Missing recorded approach trajectory')
    with np.load(paths[-1], allow_pickle=False) as data:
        names = tuple(data['joint_names'])
        contact = data['positions'][-1].copy()
    released = {row['target'] for row in summary['picks'] if row['cycle'] < cycle}
    finished = {box['index'] for box in model['boxes'] if box['name'] in released}
    choice = {k: grasp[k] for k in ('target', 'candidate', 'score', 'pose',
        'observed_target_box', 'predicted_pad_contact', 'planned_lift_delta_m')}
    # The source-hull refiner must bind the target to the same measured world
    # as every other obstacle, not to its earlier pre-contact forecast.
    matches = [box for box in model['boxes'] if box['name'] == choice['target']['name']]
    if len(matches) != 1 or matches[0]['index'] != choice['target']['index']:
        raise ValueError('Archived target identity does not match measured world')
    choice['target'] = matches[0]
    choice['contact'] = SimpleNamespace(positions=contact[None])
    return model, choice, names, contact, finished


_COMPARISONS = {
    'joined_witness': ('LITEARM_JOIN_LOADED_RELEASE_PROOF', 'LITEARM_RELEASE_WITNESS_ONLY'),
    'lazy_curves': ('LITEARM_LAZY_LOADED_CHECKS',),
    'path_batch': ('LITEARM_ORDERED_PATH_CHECK',),
    'hull_broadphase': ('LITEARM_LOADED_HULL_BROADPHASE',),
    'batch_trajopt': ('LITEARM_BATCH_LOADED_TRAJOPT',),
}


def run(task, directory):
    from isaaclab_pipeline.grasp_loaded_hint import loaded_hint_query
    from isaaclab_pipeline.grasp_lookahead import detached_snapshot
    from isaaclab_pipeline.grasp_runtime_io import write_json
    from . import ik_compat

    model, choice, names, contact, finished = archived_inputs(directory)
    resources = task.loaded_hint_resources_future
    planner = resources.result().planner
    if names != planner.joint_names:
        raise ValueError('Archived contact joint order does not match planner')
    comparison = os.environ.get('LITEARM_REPLAY_LOADED_COMPARISON', 'joined_witness')
    if comparison not in _COMPARISONS:
        raise ValueError(f'Unsupported loaded-hint comparison: {comparison}')
    flags = _COMPARISONS[comparison]
    warmup = None
    if os.environ.get('LITEARM_REPLAY_NATIVE_WARMUP') == '1':
        from isaaclab_pipeline.grasp_lookahead import bind_planning_resources
        from .transport_fallback import warm_trajopt_solver
        snapshot = detached_snapshot(task, task.q(), task.boxes(), task.frame(),
                                     task.out/'native_warmup', threading.Event())
        bind_planning_resources(snapshot, resources.result())
        snapshot.sync_world()
        warmup = warm_trajopt_solver(planner, snapshot.q())
    prior = {key: os.environ.get(key) for key in flags}
    rows = []
    try:
        order = ['baseline', comparison, comparison, 'baseline']
        for index, label in enumerate(order):
            value = int(label != 'baseline') ^ int(comparison == 'path_batch')
            os.environ.update(dict.fromkeys(flags, str(value)))
            planner.reset_seed()
            if ik_compat._solver is not None:
                ik_compat._solver.solver.reset_seed()
            snapshot = detached_snapshot(task, contact, model['boxes'],
                model['robot_frame_world_m'], task.out/f'{index}_{label}', threading.Event())
            snapshot.finished = finished.copy()
            initial = Future()
            stop = threading.Event()
            # Measure to first usable geometry, without optional hint refinement.
            initial.add_done_callback(lambda _: stop.set())
            began = time.perf_counter()
            terminal = loaded_hint_query(resources, snapshot, choice, initial, stop)
            initial_result = initial.result() if initial.done() else terminal
            prepared = (initial_result.get('prepared_route') or {}).get('preparation') or {}
            drop = prepared.get('drop_plan_result') or {}
            rows.append(dict(mode=label, warmup=index < 2, ready_s=initial_result.get('wall_s'),
                elapsed_s=time.perf_counter()-began, ok=bool(prepared),
                extraction_search_s=prepared.get('planning_duration_s'),
                release_attempts=[{k: item.get(k) for k in ('backend', 'status', 'wall_s')}
                                  for item in drop.get('attempts', []) if item.get('backend')],
                extraction_attempts=[{k: item.get(k) for k in
                    ('status', 'success', 'complete_delivery', 'delivery_status')}
                    for item in prepared.get('extraction_attempts', [])],
                error=initial_result.get('error')))
    finally:
        for key, value in prior.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    write_json(task.out/'loaded_hint_replay.json', dict(source=str(directory), comparison=comparison,
        scope='Recorded post-grip obstacle world and planned contact; not the original forecast',
        execution_started=False, native_warmup=warmup, candidate=choice['candidate'], contact_rad=contact,
        finished=sorted(finished), rows=rows))
