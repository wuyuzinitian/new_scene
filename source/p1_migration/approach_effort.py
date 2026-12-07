"""Batch-check original candidates against URDF effort limits in the dynamics environment."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .preview import ARM_JOINTS
from .motion_limits import quintic_motion_ticks
from .transport_blend import make_blend


@lru_cache(maxsize=4)
def model_data(urdf, signature):
    model = pin.buildModelFromUrdf(str(urdf))
    indices = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINTS]
    root = ET.parse(urdf).getroot()
    limits = np.asarray([float(root.find(f'joint[@name="{name}"]/limit').get('effort'))
                         for name in ARM_JOINTS])
    return model, indices, limits


def screen(urdf, candidates, dt, loaded_plan=None):
    model, indices, limits = model_data(urdf, urdf.stat().st_mtime_ns)
    if loaded_plan is not None:
        model = pin.Model(model)
        dimensions = np.asarray(loaded_plan['estimated_payload_dimensions_m'])
        mass = float(np.clip(np.prod(dimensions) * 180., .15, 2.5))
        tcp = model.getFrameId('graspgen_base')
        frame = model.frames[tcp]
        local = np.asarray(loaded_plan['tool_from_payload'])
        attachment = frame.placement.homogeneous @ local
        sides = np.square(dimensions)
        inertia_local = np.diag(mass * (sides.sum() - sides) / 12.)
        rotation = attachment[:3, :3]
        model.appendBodyToJoint(frame.parentJoint, pin.Inertia(
            mass, attachment[:3, 3], rotation @ inertia_local @ rotation.T), pin.SE3.Identity())
    data = model.createData()
    results = []
    for row in candidates:
        blend = row.get('blend')
        start = np.asarray(row['pregrasp_joints_rad'])
        delta = np.asarray(row['contact_joints_rad']) - start
        change = np.max(np.abs(delta))
        ticks = quintic_motion_ticks(change, dt)
        if blend is not None:
            ticks = blend[0]
        nominal = dt * ticks
        dynamic, static = [], []
        q, dq, ddq = pin.neutral(model), np.zeros(model.nv), np.zeros(model.nv)
        if loaded_plan is not None:
            drive = loaded_plan['aperture_rad']
            for name, multiplier in (
                ('rq_finger_joint', 1), ('rq_right_outer_knuckle_joint', -1),
                ('rq_left_inner_knuckle_joint', -1), ('rq_right_inner_knuckle_joint', -1),
                ('rq_left_inner_finger_joint', 1), ('rq_right_inner_finger_joint', 1),
            ):
                q[model.joints[model.getJointId(name)].idx_q] = drive * multiplier
        for u in np.linspace(0., 1., max(65, ticks + 1)):
            if blend is None:
                q[indices] = start + (u**3 * (10. - 15. * u + 6. * u**2)) * delta
                dq[indices] = 30. * u**2 * (1. - u)**2 * delta
                ddq[indices] = 60. * u * (1. - u) * (1. - 2. * u) * delta
            else:
                position, velocity, acceleration = blend[2](u)
                q[indices], dq[indices], ddq[indices] = position, velocity * nominal, acceleration * nominal**2
            gravity = pin.computeGeneralizedGravity(model, data, q)[indices].copy()
            static.append(gravity)
            dynamic.append(pin.rnea(model, data, q, dq, ddq)[indices] - gravity)
        static, dynamic = np.asarray(static), np.asarray(dynamic)
        nominal_peak = np.abs(static + dynamic / nominal**2).max(axis=0)
        # At each state tau = static + dynamic / T**2. If static is
        # feasible, the most restrictive signed effort yields the minimum T.
        headroom = limits - np.sign(dynamic) * static
        feasible = np.all(np.abs(static) < limits)
        duration = nominal
        if feasible:
            required = float(np.sqrt((np.abs(dynamic) / headroom).max()))
            duration = max(nominal, float(np.ceil(required / dt) * dt))
        peak = np.abs(static + dynamic / duration**2).max(axis=0)
        results.append(dict(rank=row['rank'], passed=bool(feasible and np.all(peak <= limits + 1e-9)),
                            nominal_peak_nm=nominal_peak.tolist(), predicted_peak_nm=peak.tolist(),
                            nominal_motion_s=nominal, motion_s=duration, retimed=duration > nominal))
    return results


def screen_files(urdf, candidates, dt, loaded_plan=None):
    loaded = None if loaded_plan is None else json.loads(loaded_plan.read_text())
    if loaded is not None and 'reconnect_joints_rad' in loaded:
        points = loaded['reconnect_joints_rad']
        model, indices, _ = model_data(urdf, urdf.stat().st_mtime_ns)
        limits = np.column_stack((model.lowerPositionLimit[indices], model.upperPositionLimit[indices]))
        blend = make_blend(points, dt, limits, minimum_s=loaded.get('reconnect_minimum_s', 0.))
        if blend is None:
            return [dict(rank=loaded['rank'], passed=False, reason='invalid_reconnect_blend')]
        return screen(urdf, [dict(rank=loaded['rank'], pregrasp_joints_rad=points[0],
                                  contact_joints_rad=points[-1], blend=blend)], dt, loaded)
    rows = json.loads(candidates.read_text())['passed']
    if loaded_plan is not None:
        original = next(row for row in rows if row['rank'] == loaded['rank'])
        rows = [dict(original, pregrasp_joints_rad=original['contact_joints_rad'],
                     contact_joints_rad=loaded['lift_joints_rad'])]
    if loaded is None or not loaded.get('waypoints_rad'):
        return screen(urdf, rows, dt, loaded)
    points = [loaded['lift_joints_rad'], *loaded['waypoints_rad']]
    segments = [dict(rank=i, pregrasp_joints_rad=a, contact_joints_rad=b)
                for i, (a, b) in enumerate(zip(points[:-1], points[1:]), 1)]
    model, indices, _ = model_data(urdf, urdf.stat().st_mtime_ns)
    limits = np.column_stack((model.lowerPositionLimit[indices], model.upperPositionLimit[indices]))
    blend = make_blend(points, dt, limits)
    extra = [] if blend is None else [dict(segments[0], blend=blend)]
    lift, *transport = screen(urdf, rows + segments + extra, dt, loaded)
    lift['transport_segments'] = transport[:len(segments)]
    lift['transport_blend'] = transport[-1] if extra else None
    return [lift]


def serve(urdf):
    from isaaclab_pipeline.perception_client import PREFIX

    def send(value):
        print(PREFIX + json.dumps(value, allow_nan=False), flush=True)

    model_data(urdf, urdf.stat().st_mtime_ns)
    send(dict(type='ready'))
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('command') == 'shutdown':
            return
        try:
            loaded = Path(request['loaded_plan']) if request.get('loaded_plan') else None
            results = screen_files(urdf, Path(request['candidates']), float(request['dt']), loaded)
            send(dict(id=request['id'], ok=True, results=results))
        except Exception as exc:
            send(dict(id=request['id'], ok=False, error=str(exc)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('urdf', type=Path)
    parser.add_argument('candidates', type=Path, nargs='?')
    parser.add_argument('--dt', type=float)
    parser.add_argument('--loaded-plan', type=Path)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        serve(args.urdf)
    else:
        if args.candidates is None or args.dt is None:
            parser.error('candidates and --dt are required for a one-shot screen')
        print(json.dumps(screen_files(args.urdf, args.candidates, args.dt, args.loaded_plan)))
