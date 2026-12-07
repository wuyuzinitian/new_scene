"""Speculative actual-world repair while the unloaded fingers finish opening."""
import copy
import os
import threading
import time

import numpy as np

from .grasp_lookahead import detached_snapshot, bind_planning_resources
from .grasp_runtime_io import write_json
from .grasp_runtime_signals import raise_pending_interrupt
from .piper_asset import PIPER_ARM_JOINT_NAMES
from .dynamics_client import source_cubic_collision_samples


def repair_query(resources_future, snapshot, choice, response):
    began = time.perf_counter()
    raise_pending_interrupt()
    if snapshot.planning_cancel.is_set():
        return None
    resources = resources_future.result()
    if resources.planner.model_provenance != snapshot.expected_model_provenance:
        raise RuntimeError('Opening overlap model differs from execution model')
    bind_planning_resources(snapshot, resources)
    snapshot.sync_world()
    nominal = source_cubic_collision_samples(np.vstack([
        choice['pregrasp'].positions, choice['contact'].positions[1:]]),
        interpolation='natural')
    proof = snapshot.planner.check_execution_curve(PIPER_ARM_JOINT_NAMES, nominal, ())
    repaired = None
    if (not proof['passed'] and
            proof.get('reason') == 'other_obstacle_or_self_collision' and
            not snapshot.planning_cancel.is_set()):
        repaired = snapshot.select(response)
    return dict(choice=repaired, original_curve_check=proof,
        wall_s=time.perf_counter()-began)


def start_open_overlap(task, choice, response):
    if (os.environ.get('GRASP_OPEN_VALIDATION_OVERLAP', '0') != '1' or
            choice.get('planning_implementation') != 'PiperSelectionRuntime' or
            getattr(task, 'attached', None) is not None or
            getattr(task, 'planning_executor', None) is None or
            abs(float(task.robot.data.joint_pos[0, task.drive_ids[0]])) <= .005):
        return None
    cancel = threading.Event()
    directory = task.cycle_dir / 'opening_overlap'
    q = task.q()
    snapshot = detached_snapshot(task, q, task.boxes(), task.frame(), directory, cancel)
    future = task.planning_executor.submit(repair_query, task.planning_resources_future,
        snapshot, copy.deepcopy(choice), copy.deepcopy(response))
    return dict(future=future, cancel=cancel, q=np.asarray(q).copy(), directory=directory)


def finish_open_overlap(task, pending):
    """Never wait for speculation or authorize execution with its proof."""
    if pending is None:
        return None
    future = pending['future']
    report = dict(ready=future.done(), waited=False, execution_authorized=False)
    try:
        if not future.done() or future.cancelled():
            return None
        result = future.result()
        if result is None:
            return None
        report.update({k: v for k, v in result.items() if k != 'choice'})
        report['start_joint_error_rad'] = float(np.max(abs(task.q()-pending['q'])))
        if report['start_joint_error_rad'] > .04:
            report['reason'] = 'measured_start_changed'
            return None
        report['replacement_available'] = result['choice'] is not None
        # The caller still performs observation, full actual-world curve,
        # closing-sweep and measured-start checks on this candidate.
        return result['choice']
    except Exception as error:
        report.update(reason='speculative_query_error', error=str(error))
        return None
    finally:
        pending['cancel'].set()
        future.cancel()
        write_json(pending['directory'] / 'adoption.json', report)
