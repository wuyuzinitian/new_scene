"""Generate Piper line proposals using the existing analytic route engine."""
import math

import numpy as np


def cartesian_pose_samples(start_position,start_quaternion,target_position,target_quaternion,spacing,
                           blend_orientation=True):
    from isaaclab_pipeline.curobo_planner import quaternion_slerp_wxyz
    origin=np.asarray(start_position,dtype=float);target=np.asarray(target_position,dtype=float)
    first=np.asarray(start_quaternion,dtype=float);last=np.asarray(target_quaternion,dtype=float)
    if (origin.shape!=(3,) or target.shape!=(3,) or first.shape!=(4,) or last.shape!=(4,) or
            not all(np.isfinite(value).all() for value in (origin,target,first,last)) or
            not np.isfinite(spacing) or spacing<=0. or
            min(np.linalg.norm(first),np.linalg.norm(last))<1e-12):
        raise ValueError('Cartesian samples require finite positions, nonzero quaternions and positive spacing')
    first=first/np.linalg.norm(first);last=last/np.linalg.norm(last)
    angle=2.*math.acos(float(np.clip(abs(np.dot(first,last)),0.,1.)))
    recovery=bool(blend_orientation and angle>.06)
    distance=float(np.linalg.norm(target-origin))
    count=max(1,int(math.ceil(distance/spacing)))
    if recovery:
        # Keep the existing early blend on long lines, but reach the requested
        # orientation even for a shorter line or a pure in-place rotation.
        count=max(count,int(math.ceil(angle/.05*max(1.,distance/.04))))
    positions=[];quaternions=[]
    for index in range(1,count+1):
        alpha=index/float(count)
        positions.append((1.-alpha)*origin+alpha*target)
        fraction=min(1.,alpha*distance/.04) if distance>.04 else alpha
        quaternions.append(quaternion_slerp_wxyz(first,last,fraction) if recovery else last)
    return np.asarray(positions),np.asarray(quaternions),recovery


def piper_line_proposals(start, start_position, start_quaternion, targets, quaternion,
                         names, limits, minimum_duration_s, speed, dt, spacing,
                         startup_phase_blend=0.):
    from isaaclab_pipeline.piper_analytic_ik import inverse_suction_batch
    from isaaclab_pipeline.curobo_planner import continuous_analytic_route

    if not 0. <= startup_phase_blend <= 1.:
        raise ValueError('startup_phase_blend must be in [0, 1]')
    current = np.asarray(start, dtype=np.float64)
    origin, quaternion = np.asarray(start_position), np.asarray(quaternion)
    recovery=False
    positions, rotations, lengths = [], [], []
    for target in targets:
        target = np.asarray(target, dtype=np.float64)
        samples,attitudes,recovery=cartesian_pose_samples(origin,start_quaternion,target,quaternion,spacing)
        lengths.append(len(samples));positions.extend(samples);rotations.extend(attitudes)
    if not positions:
        return []
    groups = inverse_suction_batch(positions, rotations, current)
    result, offset = [], 0
    for count in lengths:
        route = continuous_analytic_route(groups[offset:offset+count], current, names, limits)
        offset += count
        if route is None:
            result.append(None)
            continue
        route = np.asarray(route, dtype=np.float64)
        travel = float(np.max(np.sum(np.abs(np.diff(route, axis=0)), axis=0)))
        duration = max(float(minimum_duration_s), 1.875*travel/float(speed))
        samples = max(2, int(math.ceil(duration/dt))+1)
        progress = np.linspace(0., 1., samples, dtype=np.float64)
        phase = progress**3*(10.-15.*progress+6.*progress**2)
        phase = ((1.-startup_phase_blend)*phase
                 + startup_phase_blend*progress**2*(3.-2.*progress))
        values = np.column_stack([np.interp(phase, np.linspace(0., 1., len(route), dtype=np.float64),
            route[:, joint]) for joint in range(route.shape[1])])
        result.append(dict(positions=values, orientation_recovery=recovery))
    return result
