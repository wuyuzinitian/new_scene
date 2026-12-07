"""Validate the measured release pose before opening the loaded gripper."""
import os
import time

import numpy as np


class ReleaseEndpointNotReady(RuntimeError):
    pass


def wait_for_endpoint(observe, step, dt, tolerance, settle_steps):
    error, footprint = observe()
    initial_error = error
    max_steps = min(settle_steps, max(0, round(.2 / dt)))
    steps = 0
    # Do not drive through a large measured deviation with an endpoint hold.
    while (np.isfinite(error) and error < 2*tolerance
           and (error >= tolerance or not footprint) and steps < max_steps):
        step()
        steps += 1
        error, footprint = observe()
    return dict(passed=bool(error < tolerance and footprint),
                initial_joint_error_rad=float(initial_error), final_joint_error_rad=float(error),
                measured_footprint_inside=bool(footprint), settle_steps=steps)


def before_open(task, target, runtime):
    if os.environ.get('LITEARM_MEASURED_RELEASE_GATE') != '1':
        return
    from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
    from isaaclab_pipeline.grasp_runtime_io import write_json
    from isaaclab_pipeline.piper_task_runtime import PIPER_EXECUTION_CALL_PROFILES
    from .workspace import RELEASE_SIDE_MARGIN_M, belt_geometry, release_clearances

    profile = PIPER_EXECUTION_CALL_PROFILES['lift_transport_continuous']
    goal = np.asarray(task.next_release_context['joints'])
    i = target['index']
    data = task.parcels.data
    half = np.asarray(task.assets[i].dimensions_m) / 2
    pose, size = belt_geometry('placement_belt')
    belt_top = pose[2, 3] + size[2] / 2
    measured = {}

    def observe():
        center = data.object_link_pos_w[0,i].cpu().numpy().copy()
        quat = data.object_link_quat_w[0,i].cpu().numpy()
        q = task.q()
        if not np.isfinite(q).all() or not np.isfinite(quat).all() or not np.isfinite(center).all():
            return np.inf, False
        extent = abs(quat_wxyz_to_matrix(quat)) @ half
        clear = release_clearances(center, extent, belt_top)
        measured.update(measured_joints_rad=q, measured_center_world_m=center, clearances_m=clear)
        return np.max(abs(q-goal)), (min(clear['inlet_m'], clear['outlet_m'],
                    clear['side_m'] + RELEASE_SIDE_MARGIN_M) >= 0. and clear['bottom_m'] >= -.002)

    started = time.perf_counter()
    report = wait_for_endpoint(observe, runtime._step, runtime.dt,
                               profile['joint_tracking_tolerance_rad'], profile['settle_steps'])
    if report['settle_steps'] or not report['passed']:
        write_json(task.cycle_dir/'release_endpoint_gate.json',
                   dict(report, **measured, goal_joints_rad=goal, wall_s=time.perf_counter()-started))
    if not report['passed']:
        raise ReleaseEndpointNotReady('Actual loaded release endpoint not ready; keeping gripper closed')
