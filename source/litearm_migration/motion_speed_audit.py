"""Measure LiteArm TCP travel, speed and acceleration duty from physics records."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import LiteArmKinematics


def speed_duty(v0, v1, dt, limits, ratio=.99):
    """Integrate threshold crossings linearly within each recorded interval."""
    v0, v1, dt, limits = map(np.asarray, (v0, v1, dt, limits))
    if v0.shape != v1.shape or v0.shape != (len(dt), len(limits)):
        raise ValueError('Expected same-sized velocity intervals and joint limits')
    if not np.isfinite(limits).all() or np.any(limits <= 0.) or np.any(dt <= 0.):
        raise ValueError('Positive finite limits and time intervals required')
    delta = v1-v0
    roots = []
    for sign in (-1, 1):
        crossing = np.divide(sign*ratio*limits-v0, delta,
            out=np.zeros_like(delta, dtype=float), where=delta != 0.)
        roots.append(np.clip(crossing, 0., 1.))
    cuts = np.sort(np.concatenate((np.zeros((len(dt), 1)), *roots,
                                  np.ones((len(dt), 1))), axis=1), axis=1)
    widths = np.diff(cuts, axis=1)*dt[:, None]
    midpoints = .5*(cuts[:, :-1]+cuts[:, 1:])
    above = np.abs(v0[:, None, :]+midpoints[..., None]*delta[:, None, :]) >= ratio*limits
    total = float(dt.sum())
    joint = (above*widths[..., None]).sum(axis=(0, 1))/total
    any_joint = float((above.any(axis=2)*widths).sum()/total)
    return dict(per_joint=joint.tolist(), any_joint=any_joint)


def acceleration_duty(v0, v1, dt, limits, ratio=.99):
    """Use interval velocity differences, counting acceleration and braking."""
    v0, v1, dt, limits = map(lambda x: np.asarray(x, dtype=float), (v0, v1, dt, limits))
    if v0.shape != v1.shape or v0.shape != (len(dt), len(limits)):
        raise ValueError('Expected same-sized velocity intervals and acceleration limits')
    if (not len(dt) or not all(np.isfinite(x).all() for x in (v0, v1, dt, limits))
            or np.any(dt <= 0.) or np.any(limits <= 0.)):
        raise ValueError('Finite velocities, positive limits and time intervals required')
    acceleration = np.abs((v1-v0)/dt[:, None])
    above = acceleration/limits >= ratio
    total = float(dt.sum())
    return dict(per_joint=((above*dt[:, None]).sum(axis=0)/total).tolist(),
        any_joint=float(dt[above.any(axis=1)].sum()/total),
        peak_rad_s2=acceleration.max(axis=0).tolist(),
        exceeds_limit_any_joint=float(dt[(acceleration > 1.001*limits).any(axis=1)].sum()/total))


def tcp_positions(model, rows):
    """Vectorized FK, with the same graspgen_base TCP as the shared executor."""
    transforms = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    for origin, index, axis in model.chain:
        transforms = transforms @ origin
        if index is not None:
            motion = np.broadcast_to(np.eye(4), transforms.shape).copy()
            motion[:, :3, :3] = Rotation.from_rotvec(rows[:, index, None]*axis).as_matrix()
            transforms = transforms @ motion
    return transforms[:, :3, 3]


def summarize_intervals(mask, dt, displacement, actual0, actual1, command0, command1, limits, acceleration):
    duration = float(dt[mask].sum())
    if duration <= 0.:
        raise ValueError('No measured motion interval')
    speeds = np.maximum(abs(actual0[mask]), abs(actual1[mask]))
    distance = float(displacement[mask].sum())
    return dict(motion_duration_s=duration, measured_tcp_path_m=distance,
        mean_tcp_speed_m_s=distance/duration,
        measured_peak_joint_speed_rad_s=speeds.max(axis=0).tolist(),
        commanded_peak_joint_speed_rad_s=np.maximum(abs(command0[mask]), abs(command1[mask])).max(axis=0).tolist(),
        measured_speed_duty_99=speed_duty(actual0[mask], actual1[mask], dt[mask], limits, .99),
        measured_speed_duty_95=speed_duty(actual0[mask], actual1[mask], dt[mask], limits, .95),
        commanded_speed_duty_99=speed_duty(command0[mask], command1[mask], dt[mask], limits, .99),
        commanded_acceleration_duty_99=acceleration_duty(command0[mask], command1[mask], dt[mask], acceleration, .99),
        commanded_acceleration_duty_95=acceleration_duty(command0[mask], command1[mask], dt[mask], acceleration, .95),
        measured_acceleration_duty_99=acceleration_duty(actual0[mask], actual1[mask], dt[mask], acceleration, .99))


def aggregate(rows):
    duration = sum(row['motion_duration_s'] for row in rows)
    distance = sum(row['measured_tcp_path_m'] for row in rows)
    result = dict(segments=len(rows), motion_duration_s=duration,
        measured_tcp_path_m=distance, mean_tcp_speed_m_s=distance/duration,
        measured_peak_joint_speed_rad_s=np.max([row['measured_peak_joint_speed_rad_s'] for row in rows], axis=0).tolist())
    for key in ('measured_speed_duty_99', 'measured_speed_duty_95', 'commanded_speed_duty_99',
                'commanded_acceleration_duty_99', 'commanded_acceleration_duty_95',
                'measured_acceleration_duty_99'):
        result[key] = dict(
            any_joint=sum(row[key]['any_joint']*row['motion_duration_s'] for row in rows)/duration,
            per_joint=(sum(np.asarray(row[key]['per_joint'])*row['motion_duration_s'] for row in rows)/duration).tolist())
        if 'acceleration' in key:
            result[key]['peak_rad_s2'] = np.max([row[key]['peak_rad_s2'] for row in rows], axis=0).tolist()
            result[key]['exceeds_limit_any_joint'] = sum(
                row[key]['exceeds_limit_any_joint']*row['motion_duration_s'] for row in rows)/duration
    return result


def analyze(run):
    summary = json.loads((run/'run_summary.json').read_text())
    metrics = json.loads((run/'piper_execution_metrics.json').read_text())
    successful = {int(row['cycle']): row['target'] for row in summary['picks'] if row.get('success')}
    with np.load(run/'execution_tracking.npz', allow_pickle=False) as trace:
        samples, labels = trace['samples'], trace['stages']
        columns = trace['columns'].tolist()
    names = [column.split(':', 1)[1] for column in columns if column.startswith('q:')]
    q = samples[:, [columns.index('q:'+name) for name in names]]
    root = ET.parse(run/'motion_audit_robot.urdf').getroot()
    limits = np.asarray([float(root.find(f'joint[@name="{name}"]/limit').get('velocity')) for name in names])
    acceleration = [float(root.find(f'joint[@name="{name}"]/limit').get('acceleration')) for name in names]
    xyz = tcp_positions(LiteArmKinematics(run/'motion_audit_robot.urdf'), q)
    rows = []
    for metric_index, metric in enumerate(metrics):
        if not metric.get('acceleration_duty_trace'):
            continue
        cycle_name = Path(metric['path']).parent.name
        cycle = int(cycle_name.removeprefix('cycle_'))
        if cycle not in successful:
            continue
        with np.load(metric['acceleration_duty_trace'], allow_pickle=False) as data:
            if data['joint_names'].tolist() != names:
                raise ValueError('Recorded arm joint order differs')
            t = data['simulation_time_s']
            active = data['motion_interval'][1:].astype(bool)
            actual = data['actual_joint_velocity_rad_s']
            command = data['command_joint_velocity_rad_s']
            if not np.allclose(data['command_acceleration_limits_rad_s2'], acceleration):
                raise ValueError('Executed acceleration limits differ from saved robot')
        dt = np.diff(t)
        indices = np.clip(np.searchsorted(samples[:, 0], t), 0, len(samples)-1)
        previous = np.maximum(0, indices-1)
        indices = np.where(abs(samples[previous, 0]-t) < abs(samples[indices, 0]-t), previous, indices)
        # Isaac accumulates a float32 dt, while the shared audit uses tick*dt.
        # Keep alignment strictly below a quarter step and verify velocities too.
        if np.max(abs(samples[indices, 0]-t)) > .25*float(dt.min()):
            raise ValueError('Global and per-stage physics timestamps do not align')
        measured = samples[indices][:, [columns.index('qd:'+name) for name in names]]
        if not np.allclose(measured, actual, rtol=0., atol=1e-7):
            raise ValueError('Global and per-stage joint velocity records differ')
        expected = metric['acceleration_duty_audit']['observed_simulation_s']
        if not np.isclose(dt[active].sum(), expected, atol=1e-8, rtol=0.):
            raise ValueError('Per-stage execution duration does not match source audit')
        duty = acceleration_duty(command[:-1][active], command[1:][active], dt[active], acceleration, .95)
        stored = metric['acceleration_duty_audit']
        if (not np.isclose(duty['any_joint'], stored['any_joint_command_near_limit_time_fraction'], atol=1e-12, rtol=0.)
                or not np.allclose(duty['per_joint'], stored['command_near_limit_time_fraction_per_joint'], atol=1e-12, rtol=0.)):
            raise ValueError('Acceleration duty does not match the source executor audit')
        displacement = np.linalg.norm(np.diff(xyz[indices], axis=0), axis=1)
        phases = labels[indices[1:]]
        for phase in dict.fromkeys(phases[active]):
            mask = active & (phases == phase)
            row = summarize_intervals(mask, dt, displacement, actual[:-1], actual[1:],
                                      command[:-1], command[1:], limits, acceleration)
            rows.append(dict(cycle=cycle, target=successful[cycle], phase=str(phase),
                executor_stage=metric['stage'], metric_index=metric_index, **row))
    by_cycle = []
    for cycle, target in successful.items():
        cycle_rows = [r for r in rows if r['cycle'] == cycle]
        phases = []
        for phase in dict.fromkeys(r['phase'] for r in cycle_rows):
            phases.append(dict(phase=phase, **aggregate([r for r in cycle_rows if r['phase'] == phase])))
        by_cycle.append(dict(cycle=cycle, target=target, phases=phases))
    averages = []
    for phase in dict.fromkeys(row['phase'] for row in rows):
        instances = [p for parcel in by_cycle for p in parcel['phases'] if p['phase'] == phase]
        value = aggregate(instances)
        averages.append(dict(phase=phase, parcels=len(instances),
            mean_motion_duration_s=value['motion_duration_s']/len(instances),
            mean_tcp_path_m=value['measured_tcp_path_m']/len(instances), **value))
    return dict(run_dir=str(run), successful_picks=summary['successful_picks'],
        stop_reason=summary['stop_reason'], joint_names=names,
        velocity_limits_rad_s=limits.tolist(), acceleration_limits_rad_s2=acceleration,
        tcp_frame='graspgen_base, matching the shared executor',
        time_basis='Measured physics-step execution intervals; excludes event callbacks, perception/planning waits and rendering wall time',
        speed_duty_definition='Time-weighted abs(joint velocity)>=99% (also report95%) of configured velocity limit; any_joint is the union, not the sum',
        acceleration_duty_definition='Time-weighted abs(diff(command velocity)/diff(physics time))>=99% of acceleration command cap; counts acceleration and braking; also report95%',
        measured_acceleration_note='Measured velocity differences include contact impulses and are not certified physical acceleration-capacity utilization',
        acceleration_duty_crosschecked_against_executor=True,
        threshold_crossings='Linear interpolation within physics sample intervals',
        speed_limits_are_simulation_command_limits_not_certified_hardware_limits=True,
        phases_recorded_from_actual_executor=True, segments=rows, parcels=by_cycle, stage_averages=averages)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.run_dir.resolve())
    path = args.run_dir/'motion_speed_audit.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(report=str(path), stages=report['stage_averages']), indent=2))


if __name__ == '__main__':
    main()
