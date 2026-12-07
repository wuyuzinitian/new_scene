"""Deterministic motion profiles shared by the IsaacLab execution loop."""

from __future__ import annotations

import math

import numpy as np


def minimum_jerk(progress):
    """Map linear progress to a quintic profile with zero endpoint velocity."""
    value = float(np.clip(progress, 0.0, 1.0))
    return value**3 * (10.0 - 15.0 * value + 6.0 * value**2)


def joint_travel_time_hint(start, goal, speed_limits, acceleration_limits):
    """Rest-to-rest triangular/trapezoidal joint bound for IK ranking only."""
    distance = np.abs(np.asarray(goal, dtype=float) - np.asarray(start, dtype=float))
    speed, acceleration = (np.asarray(x, dtype=float)
                           for x in (speed_limits, acceleration_limits))
    if (distance.shape != speed.shape or speed.shape != acceleration.shape
            or not all(np.isfinite(x).all() for x in (distance, speed, acceleration))
            or np.any(speed <= 0) or np.any(acceleration <= 0)):
        raise ValueError('Joint ranking limits must match finite positive model limits')
    return float(np.max(np.where(
        distance <= speed**2 / acceleration,
        2 * np.sqrt(distance / acceleration),
        distance / speed + speed / acceleration,
    )))


def quaternion_angle_wxyz(start, end):
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    start /= np.linalg.norm(start)
    end /= np.linalg.norm(end)
    dot = float(np.clip(abs(np.dot(start, end)), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def quaternion_slerp_wxyz(start, end, progress):
    """Shortest-path quaternion interpolation in Isaac's wxyz convention."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    start /= np.linalg.norm(start)
    end /= np.linalg.norm(end)
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    value = float(np.clip(progress, 0.0, 1.0))
    if dot > 0.9995:
        result = start + value * (end - start)
        return result / np.linalg.norm(result)
    theta = math.acos(dot)
    scale = math.sin(theta)
    return (
        math.sin((1.0 - value) * theta) / scale * start
        + math.sin(value * theta) / scale * end
    )


def cartesian_profile_duration(
    start_position,
    target_position,
    start_quaternion_wxyz,
    target_quaternion_wxyz,
    linear_speed_m_s,
    angular_speed_rad_s,
    minimum_duration_s,
):
    distance = float(
        np.linalg.norm(
            np.asarray(target_position, dtype=np.float64)
            - np.asarray(start_position, dtype=np.float64)
        )
    )
    angle = quaternion_angle_wxyz(start_quaternion_wxyz, target_quaternion_wxyz)
    return max(
        float(minimum_duration_s),
        1.875 * distance / float(linear_speed_m_s),
        1.875 * angle / float(angular_speed_rad_s),
    )


def interpolate_pose(
    start_position,
    target_position,
    start_quaternion_wxyz,
    target_quaternion_wxyz,
    progress,
):
    phase = minimum_jerk(progress)
    start_position = np.asarray(start_position, dtype=np.float64)
    target_position = np.asarray(target_position, dtype=np.float64)
    position = start_position + phase * (target_position - start_position)
    quaternion = quaternion_slerp_wxyz(
        start_quaternion_wxyz, target_quaternion_wxyz, phase
    )
    return position, quaternion


def interpolate_joint_trajectory(positions, velocities, elapsed_s, duration_s):
    """Sample a waypoint trajectory continuously at an arbitrary control time."""
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=np.float64))
    if positions.shape != velocities.shape or not len(positions):
        raise ValueError("joint positions and velocities must have matching rows")
    duration_s = float(duration_s)
    if duration_s <= 0.0:
        raise ValueError("joint trajectory duration must be positive")
    source_max = len(positions) - 1
    progress = np.clip(float(elapsed_s) / duration_s, 0.0, 1.0)
    source_position = source_max * progress
    lower = min(int(math.floor(source_position)), source_max)
    upper = min(lower + 1, source_max)
    blend = source_position - lower
    return (
        (1.0 - blend) * positions[lower] + blend * positions[upper],
        (1.0 - blend) * velocities[lower] + blend * velocities[upper],
    )


def interpolate_timed_joint_trajectory(
    positions,
    velocities,
    waypoint_times_s,
    elapsed_s,
    source_interpolation_dt_s,
):
    """Sample a trajectory whose waypoint intervals were retimed independently."""
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=np.float64))
    waypoint_times = np.asarray(waypoint_times_s, dtype=np.float64)
    if positions.shape != velocities.shape or not len(positions):
        raise ValueError("joint positions and velocities must have matching rows")
    if waypoint_times.shape != (len(positions),):
        raise ValueError("waypoint times must match the trajectory row count")
    if not np.isfinite(waypoint_times).all() or waypoint_times[0] != 0.0:
        raise ValueError("waypoint times must be finite and start at zero")
    if len(waypoint_times) > 1 and np.any(np.diff(waypoint_times) <= 0.0):
        raise ValueError("waypoint times must be strictly increasing")
    source_dt = float(source_interpolation_dt_s)
    if source_dt <= 0.0:
        raise ValueError("source interpolation interval must be positive")
    if len(positions) == 1:
        return positions[0], velocities[0], 1.0

    elapsed = float(np.clip(elapsed_s, 0.0, waypoint_times[-1]))
    lower = min(
        int(np.searchsorted(waypoint_times, elapsed, side="right")) - 1,
        len(positions) - 2,
    )
    lower = max(0, lower)
    upper = lower + 1
    segment_duration = waypoint_times[upper] - waypoint_times[lower]
    blend = (elapsed - waypoint_times[lower]) / segment_duration
    local_velocity_scale = source_dt / segment_duration
    return (
        (1.0 - blend) * positions[lower] + blend * positions[upper],
        (1.0 - blend) * velocities[lower] + blend * velocities[upper],
        local_velocity_scale,
    )


def blend_joint_path_through_waypoint(positions, waypoint_index, half_window=5, *, right_window=None,
                                     tangent_scale=.5):
    """Round a sampled joint-path corner while preserving its exact waypoint."""
    values = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    waypoint = int(waypoint_index)
    window = int(half_window)
    right = window if right_window is None else int(right_window)
    if not np.isfinite(tangent_scale) or tangent_scale <= 0.:
        raise ValueError('Blend tangent scale must be finite and positive')
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("joint path must be a finite two-dimensional array")
    if min(window, right) < 2 or waypoint - window < 0 or waypoint + right >= len(values):
        raise ValueError("blend window must fit on both sides of the waypoint")

    start = waypoint - window
    end = waypoint + right
    before = values[start]
    corner = values[waypoint]
    after = values[end]
    incoming = corner - before
    outgoing = after - corner
    incoming_norm = float(np.linalg.norm(incoming))
    outgoing_norm = float(np.linalg.norm(outgoing))
    if incoming_norm <= 1.0e-9 or outgoing_norm <= 1.0e-9:
        raise ValueError("blend legs must contain joint motion")

    direction = incoming / incoming_norm + outgoing / outgoing_norm
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= 1.0e-6:
        raise ValueError("an exact path reversal cannot be blended through the waypoint")
    shared_tangent = (
        direction
        / direction_norm
        * float(tangent_scale)
        * min(incoming_norm, outgoing_norm)
    )

    def hermite(point_a, point_b, tangent_a, tangent_b, count):
        u = np.linspace(0.0, 1.0, count, dtype=np.float64)[:, None]
        return (
            (2.0 * u**3 - 3.0 * u**2 + 1.0) * point_a
            + (u**3 - 2.0 * u**2 + u) * tangent_a
            + (-2.0 * u**3 + 3.0 * u**2) * point_b
            + (u**3 - u**2) * tangent_b
        )

    first = hermite(before, corner, incoming, shared_tangent, window + 1)
    second = hermite(corner, after, shared_tangent, outgoing, right + 1)
    blended = values.copy()
    blended[start : waypoint + 1] = first
    blended[waypoint : end + 1] = second
    blended[start] = before
    blended[waypoint] = corner
    blended[end] = after
    return blended, (start, end)


def smooth_path_prefix(positions, end_index):
    """Keep a checked path prefix and restore zero-speed endpoint timing."""
    path = np.asarray(positions, dtype=np.float64)[:int(end_index) + 1]
    if len(path) < 2:
        raise ValueError("A retreat prefix needs at least two waypoints")
    count = max(24, len(path))
    t = np.linspace(0., 1., count)
    phase = t**3 * (10. - 15. * t + 6. * t**2)
    return np.column_stack([np.interp(phase, np.linspace(0., 1., len(path)), path[:, j])
                            for j in range(path.shape[1])])


def smooth_tracking_recovery_stage(stage):
    return stage in {"lift_planned", "transport_raise", "transport_reorient",
                     "predrop", "predrop_recovery", "release_lower"}


def predicted_joint_tracking_error(error, previous_error=None):
    """One control-step lookahead, without hiding the current measured error."""
    error = np.asarray(error, dtype=np.float64)
    current = float(np.max(np.abs(error)))
    if previous_error is None:
        return current
    previous = np.asarray(previous_error, dtype=np.float64)
    if previous.shape != error.shape:
        raise ValueError("tracking error shapes must match")
    return max(current, float(np.max(np.abs(2. * error - previous))))


def joint_tracking_progress_scale(
    tracking_error_rad,
    full_speed_error_rad=0.012,
    hold_error_rad=0.04,
):
    """Reduce trajectory progress before a position-drive tracking backlog forms."""
    error = max(0.0, float(tracking_error_rad))
    full_speed = float(full_speed_error_rad)
    hold = float(hold_error_rad)
    if full_speed < 0.0 or hold <= full_speed:
        raise ValueError("tracking thresholds must satisfy 0 <= full_speed < hold")
    if error <= full_speed:
        return 1.0
    if error >= hold:
        return 0.0
    return (hold - error) / (hold - full_speed)


def joint_tracking_recovery_active(
    active,
    tracking_error_rad,
    trigger_error_rad=0.036,
    release_error_rad=0.012,
):
    """Apply hysteresis to recovery holds near the tracking hard-stop."""
    trigger = float(trigger_error_rad)
    release = float(release_error_rad)
    error = abs(float(tracking_error_rad))
    if release < 0.0 or trigger <= release:
        raise ValueError("tracking recovery thresholds must satisfy 0 <= release < trigger")
    if active:
        return error > release
    return error >= trigger


def rate_limit_progress_scale(
    current_scale,
    requested_scale,
    dt_s,
    acceleration_per_s=1.5,
    braking_per_s=6.0,
):
    """Smooth a trajectory-rate request without delaying protective braking."""
    current = float(np.clip(current_scale, 0.0, 1.0))
    requested = float(np.clip(requested_scale, 0.0, 1.0))
    dt_s = max(0.0, float(dt_s))
    acceleration = float(acceleration_per_s)
    braking = float(braking_per_s)
    if acceleration <= 0.0 or braking <= 0.0:
        raise ValueError("progress-scale acceleration and braking must be positive")
    if requested >= current:
        return min(requested, current + acceleration * dt_s)
    return max(requested, current - braking * dt_s)


def tcp_speed_progress_scale(
    measured_speed_m_s,
    maximum_speed_m_s,
    soft_limit_ratio=0.90,
    minimum_scale=0.20,
):
    """Reduce path progress before measured TCP speed exceeds its hard ceiling."""
    speed = max(0.0, float(measured_speed_m_s))
    maximum = float(maximum_speed_m_s)
    soft_ratio = float(soft_limit_ratio)
    floor = float(minimum_scale)
    if maximum <= 0.0:
        raise ValueError("maximum TCP speed must be positive")
    if not 0.0 < soft_ratio < 1.0:
        raise ValueError("TCP soft-limit ratio must be between zero and one")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("minimum TCP progress scale must be in [0, 1]")
    soft_limit = soft_ratio * maximum
    if speed <= soft_limit:
        return 1.0
    if speed >= maximum:
        return floor
    fraction = (speed - soft_limit) / (maximum - soft_limit)
    return 1.0 - fraction * (1.0 - floor)


def continuous_velocity_target(
    previous_position_target,
    position_target,
    dt_s,
    previous_velocity_target,
    maximum_speed_rad_s,
    maximum_acceleration_rad_s2,
    feedforward=1.0,
):
    """Build a position-consistent velocity target with bounded acceleration."""
    previous_position = np.asarray(previous_position_target, dtype=np.float64)
    position = np.asarray(position_target, dtype=np.float64)
    previous_velocity = np.asarray(previous_velocity_target, dtype=np.float64)
    maximum_speed = np.asarray(maximum_speed_rad_s, dtype=np.float64)
    maximum_acceleration = np.asarray(
        maximum_acceleration_rad_s2, dtype=np.float64
    )
    dt_s = float(dt_s)
    feedforward = float(feedforward)
    if (
        previous_position.shape != position.shape
        or previous_velocity.shape != position.shape
    ):
        raise ValueError("position and velocity targets must have matching shapes")
    if dt_s <= 0.0 or np.any(maximum_speed <= 0.0) or np.any(maximum_acceleration <= 0.0):
        raise ValueError("velocity target limits and dt must be positive")
    if not 0.0 <= feedforward <= 1.0:
        raise ValueError("velocity feedforward must be in [0, 1]")
    desired = feedforward * (position - previous_position) / dt_s
    desired = np.clip(desired, -maximum_speed, maximum_speed)
    maximum_delta = maximum_acceleration * dt_s
    return previous_velocity + np.clip(
        desired - previous_velocity,
        -maximum_delta,
        maximum_delta,
    )


def trajectory_time_scale(
    velocities,
    interpolation_dt_s,
    maximum_speed_rad_s,
    maximum_acceleration_rad_s2,
    minimum_scale=1.0,
):
    """Return a uniform time scale that obeys joint speed and acceleration limits."""
    values = np.atleast_2d(np.asarray(velocities, dtype=np.float64))
    if not np.isfinite(values).all() or not len(values):
        raise ValueError("trajectory velocities must be finite and non-empty")
    dt_s = float(interpolation_dt_s)
    maximum_speed = np.asarray(maximum_speed_rad_s, dtype=np.float64)
    maximum_acceleration = np.asarray(maximum_acceleration_rad_s2, dtype=np.float64)
    if maximum_speed.ndim > 1 or maximum_acceleration.ndim > 1:
        raise ValueError("trajectory timing limits must be scalars or joint vectors")
    if maximum_speed.ndim == 1 and len(maximum_speed) != values.shape[1]:
        raise ValueError("joint speed limits do not match trajectory width")
    if maximum_acceleration.ndim == 1 and len(maximum_acceleration) != values.shape[1]:
        raise ValueError("joint acceleration limits do not match trajectory width")
    if (
        dt_s <= 0.0
        or np.any(maximum_speed <= 0.0)
        or np.any(maximum_acceleration <= 0.0)
    ):
        raise ValueError("trajectory timing limits must be positive")
    speed_scale = float(np.max(np.abs(values) / maximum_speed))
    acceleration_scale = (
        float(np.max((np.abs(np.diff(values, axis=0)) / dt_s) / maximum_acceleration))
        if len(values) > 1
        else 0.0
    )
    minimum_scale = float(minimum_scale)
    if minimum_scale < 0.0:
        raise ValueError("minimum trajectory timing scale must be non-negative")
    return max(
        minimum_scale,
        speed_scale,
        math.sqrt(acceleration_scale),
    )


def _nonredundant_acceleration_rows(steps, acceleration_limits):
    """Keep the 2-D support vertices of each adjacent-interval envelope."""
    from scipy.spatial import ConvexHull, QhullError

    scaled = np.asarray(steps) / np.asarray(acceleration_limits)
    joint_count = scaled.shape[1]
    kept = []
    for index, (left, right) in enumerate(zip(scaled[:-1], scaled[1:])):
        # Every acceleration is a shared positive factor times the dot product
        # of these coefficients and (-1/dt_left, 1/dt_right). Interior points
        # of the symmetric hull cannot define the maximum absolute value.
        points = np.column_stack([left, right])
        scale = np.max(np.abs(points))
        if scale == 0:
            continue
        points = np.concatenate([points, -points]) / scale
        try:
            joints = np.unique(ConvexHull(points).vertices % joint_count)
        except QhullError:
            # Collinear or ill-conditioned coefficients keep the full envelope.
            joints = np.arange(joint_count)
        kept.extend(index * joint_count + joints)
    return np.asarray(kept, dtype=np.intp)


def _refine_acceleration_timing(steps, durations, speed_limits, acceleration_limits,
                                require_improvement=True, reduce_redundant_constraints=True):
    """Shorten interval times without changing the sampled joint path.

    Adjacent intervals share acceleration constraints. Optimizing them together
    avoids stretching an entire trajectory for one restrictive path corner.
    This bounds discrete reference acceleration, not drive/contact acceleration.
    """
    from scipy.optimize import minimize
    import warnings

    segment_count, joint_count = steps.shape
    if segment_count < 2 or not np.any(steps):
        return None
    lower = np.maximum(np.max(np.abs(steps) / speed_limits, axis=1), 1e-8)
    lower[0] = max(lower[0], np.sqrt(np.max(2 * np.abs(steps[0]) / acceleration_limits)))
    lower[-1] = max(lower[-1], np.sqrt(np.max(2 * np.abs(steps[-1]) / acceleration_limits)))
    kept = (_nonredundant_acceleration_rows(steps, acceleration_limits)
            if reduce_redundant_constraints
            else np.arange((segment_count - 1) * joint_count))

    def acceleration_ratios(intervals):
        velocity = steps / intervals[:, None]
        return (2 * np.diff(velocity, axis=0)
                / (intervals[:-1] + intervals[1:])[:, None] / acceleration_limits)

    def constraints(intervals):
        ratios = acceleration_ratios(intervals).ravel()[kept]
        return np.r_[1 - ratios, 1 + ratios]

    rows = np.arange(len(kept))
    left_columns = kept // joint_count
    right_columns = left_columns + 1

    def constraint_jacobian(intervals):
        velocity = steps / intervals[:, None]
        total = (intervals[:-1] + intervals[1:])[:, None]
        change = np.diff(velocity, axis=0)
        left = (2 * (steps[:-1] / intervals[:-1, None]**2 - change / total)
                / total / acceleration_limits)
        right = (2 * (-steps[1:] / intervals[1:, None]**2 - change / total)
                 / total / acceleration_limits)
        jacobian = np.zeros((len(rows), segment_count))
        jacobian[rows, left_columns] = left.ravel()[kept]
        jacobian[rows, right_columns] = right.ravel()[kept]
        return np.vstack([-jacobian, jacobian])

    def feasible_time_law(values):
        values = np.asarray(values)
        if (not np.isfinite(values).all() or np.any(values <= 0)
                or np.any(values < lower - 1e-10)):
            return None
        candidate = np.maximum(values, lower)
        ratio = max(1., float(np.max(np.abs(acceleration_ratios(candidate)))))
        if not math.isfinite(ratio):
            return None
        return candidate * (math.sqrt(ratio) * (1 + 1e-10))

    best = feasible_time_law(np.maximum(durations, lower))

    def retain_feasible_progress(values):
        nonlocal best
        candidate = feasible_time_law(values)
        if candidate is not None and (best is None or candidate.sum() < best.sum()):
            best = candidate

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Values in x were outside bounds',
                                category=RuntimeWarning, module='scipy.optimize')
        # Seconds-sized variables around 1e-2 made the constraint Jacobian
        # ill-conditioned and line searches sensitive to roundoff. Solve the
        # identical problem in typical-interval units, then restore seconds.
        time_unit = max(float(np.median(np.maximum(durations, lower))), 1e-6)
        result = minimize(
            np.sum, np.maximum(durations, lower) / time_unit, jac=lambda x: np.ones_like(x),
            bounds=list(zip(lower / time_unit, [None] * segment_count)), method='SLSQP',
            constraints=[{'type': 'ineq', 'fun': lambda x: constraints(x * time_unit),
                          'jac': lambda x: constraint_jacobian(x * time_unit) * time_unit}],
            callback=lambda x: retain_feasible_progress(x * time_unit),
            options={'maxiter': 128, 'ftol': 1e-9},
        )
        retain_feasible_progress(result.x * time_unit)
        if (not result.success and getattr(result, 'status', None) in (8, 9)
                and best is not None):
            # An exhausted/failed line search can leave a heavily dilated
            # feasible iterate. Restart once from that iterate rather than
            # executing it as though the constrained solve had converged.
            result = minimize(
                np.sum, best / time_unit, jac=lambda x: np.ones_like(x),
                bounds=list(zip(lower / time_unit, [None] * segment_count)), method='SLSQP',
                constraints=[{'type': 'ineq', 'fun': lambda x: constraints(x * time_unit),
                              'jac': lambda x: constraint_jacobian(x * time_unit) * time_unit}],
                callback=lambda x: retain_feasible_progress(x * time_unit),
                options={'maxiter': 80, 'ftol': 1e-9},
            )
    # A failed final line search must not erase a better earlier iterate.
    # Time dilation repairs each iterate before comparing feasible durations;
    # the caller independently checks all joint limits again before use.
    retain_feasible_progress(result.x * time_unit)
    return best if (best is not None and (not require_improvement
                    or best.sum() < durations.sum() - 1e-8)) else None


def reuse_prepared_joint_timing(positions, speed_limits, acceleration_limits, prepared, source_dt_s):
    """Reuse a checked time law, optionally repairing a measured path prefix."""
    if prepared is None or acceleration_limits is None:
        return None
    reference = np.asarray(prepared['positions'], dtype=np.float64)
    prefix_end = int(prepared.get('repair_prefix_end', 0))
    if (reference.shape != positions.shape or len(positions) < 2
            or not 0 <= prefix_end < len(positions) - 1
            or not np.array_equal(reference[prefix_end+1:], positions[prefix_end+1:])
            or not np.array_equal(prepared['speed_limits'], speed_limits)
            or not np.array_equal(prepared['acceleration_limits'], acceleration_limits)):
        return None
    timing = dict(prepared['timing'])
    durations = np.asarray(timing['segment_durations_s']).copy()
    if durations.shape != (len(positions) - 1,) or not np.isfinite(durations).all() or np.any(durations <= 0):
        return None
    steps = np.diff(positions, axis=0)
    start_changed = not np.array_equal(reference[:prefix_end+1], positions[:prefix_end+1])
    refinement_wall_s = 0.
    if start_changed:
        import time
        started = time.perf_counter()
        # Repeated local stretching can propagate through an already saturated
        # path and multiply its duration. Warm-start the constrained solve
        # instead; a failed warm start returns to normal fresh timing.
        candidate = _refine_acceleration_timing(
            steps, durations, speed_limits, acceleration_limits,
            require_improvement=False)
        refinement_wall_s = time.perf_counter() - started
        if candidate is None:
            return None
        durations = candidate
    velocity = steps / durations[:, None]
    acceleration = np.vstack([
        2 * velocity[0] / durations[0],
        2 * np.diff(velocity, axis=0) / (durations[:-1] + durations[1:])[:, None],
        -2 * velocity[-1] / durations[-1],
    ])
    ratios = np.max(np.abs(acceleration) / acceleration_limits, axis=1)
    if not np.isfinite(ratios).all() or ratios.max() > 1 + 1e-9:
        return None
    speed_use = np.max(np.abs(velocity) / speed_limits, axis=0)
    acceleration_use = np.max(np.abs(acceleration) / acceleration_limits, axis=0)
    if speed_use.max() > 1 + 1e-9:
        return None
    times = np.r_[0., np.cumsum(durations)]
    timing.update(
        segment_durations_s=durations, waypoint_times_s=times,
        duration_s=float(times[-1]),
        planned_joint_speed_utilization=speed_use.tolist(),
        planned_joint_acceleration_utilization=acceleration_use.tolist(),
        acceleration_refinement_wall_s=refinement_wall_s, prepared_timing_reused=True,
        prepared_timing_start_repaired=start_changed,
        prepared_timing_prefix_repaired=bool(start_changed and prefix_end > 0),
        background_parameterization_wall_s=prepared.get('wall_s', 0.),
        mean_local_timing_scale=float(np.mean(durations) / source_dt_s),
        joint_timing_scale=float(np.mean(durations) / source_dt_s),
        maximum_local_timing_scale=float(np.max(durations) / source_dt_s),
        acceleration_limited_segment_count=int(np.count_nonzero(ratios >= 1 - 1e-6)),
        joint_speed_limited_segment_count=int(np.count_nonzero(
            np.max(np.abs(velocity) / speed_limits, axis=1) >= 1 - 1e-6)),
        limiting_constraint=('joint_acceleration' if acceleration_use.max() >= speed_use.max()
                             else 'joint_speed'),
    )
    return timing


def joint_model_trajectory_timing(
    positions,
    velocities,
    interpolation_dt_s,
    joint_speed_limits,
    joint_acceleration_limits=None,
    phase_waypoint_indices=None,
    preserve_first_phase=False,
    saturate_speed_only=False,
    refine_acceleration_timing=True,
    prepared_timing=None,
):
    """Time-parameterize a fixed joint path at the model's physical limits.

    ``None`` disables software acceleration retiming. This is the deployment
    default because the Piper URDF specifies joint speed and effort, but no
    per-joint acceleration limits. Supplying acceleration limits retains the
    stricter experimental TOPP path for explicit benchmarks.
    """
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=np.float64))
    speed_limits = np.asarray(joint_speed_limits, dtype=np.float64)
    acceleration_limits = (
        None
        if joint_acceleration_limits is None
        else np.asarray(joint_acceleration_limits, dtype=np.float64)
    )
    dt_s = float(interpolation_dt_s)
    if positions.shape != velocities.shape or not len(positions):
        raise ValueError("joint positions and velocities must have matching rows")
    if (
        dt_s <= 0.0
        or speed_limits.shape != (positions.shape[1],)
        or not np.isfinite(speed_limits).all()
        or np.any(speed_limits <= 0.0)
    ):
        raise ValueError("model joint speed limits must be finite and positive")
    if acceleration_limits is not None and (
        acceleration_limits.shape != (positions.shape[1],)
        or not np.isfinite(acceleration_limits).all()
        or np.any(acceleration_limits <= 0.0)
    ):
        raise ValueError("model joint acceleration limits must be finite and positive")

    if phase_waypoint_indices:
        boundaries = sorted(set(int(value) for value in phase_waypoint_indices))
        if boundaries[0] < 0 or boundaries[-1] >= len(positions):
            raise ValueError("phase waypoint outside trajectory")

    reused = reuse_prepared_joint_timing(
        positions, speed_limits, acceleration_limits, prepared_timing, dt_s
    )
    if reused is not None:
        return reused

    if acceleration_limits is None:
        def speed_only_timing(start, end):
            return local_trajectory_timing(
                positions[start : end + 1],
                velocities[start : end + 1],
                dt_s,
                speed_limits,
                np.inf,
            )

        if phase_waypoint_indices:
            phase_boundaries = sorted(
                set([0, len(positions) - 1, *phase_waypoint_indices])
            )
            parts = [
                speed_only_timing(start, end)
                for start, end in zip(
                    phase_boundaries[:-1], phase_boundaries[1:]
                )
                if end > start
            ]
        else:
            phase_boundaries = [0, len(positions) - 1]
            parts = [speed_only_timing(0, len(positions) - 1)]

        if not parts:
            parts = [speed_only_timing(0, len(positions) - 1)]
        if preserve_first_phase and len(parts) > 1:
            reference = speed_only_timing(0, len(positions) - 1)
            parts[0]["segment_durations_s"] = reference[
                "segment_durations_s"
            ][: phase_boundaries[1]].copy()

        durations = np.concatenate(
            [part["segment_durations_s"] for part in parts]
        )
        # Speed-only timing has no source-profile or fixed-ramp duration floor.
        # A tiny interval keeps duplicate waypoints strictly ordered.
        if saturate_speed_only:
            durations = np.maximum(
                np.max(np.abs(np.diff(positions, axis=0)) / speed_limits, axis=1),
                1.0e-6,
            )
        waypoint_times = np.r_[0.0, np.cumsum(durations)]
        steps = np.diff(positions, axis=0)
        segment_velocity = steps / durations[:, None]
        speed_utilization = np.max(
            np.abs(segment_velocity) / speed_limits, axis=0
        )
        result = dict(parts[0])
        result.update(
            segment_durations_s=durations,
            waypoint_times_s=waypoint_times,
            duration_s=float(waypoint_times[-1]),
            joint_timing_scale=max(
                part["joint_timing_scale"] for part in parts
            ),
            maximum_local_timing_scale=float(np.max(durations) / dt_s),
            mean_local_timing_scale=float(np.mean(durations) / dt_s),
            planned_joint_speed_utilization=speed_utilization.tolist(),
            planned_joint_acceleration_utilization=None,
            limiting_constraint="joint_speed",
            retiming_strategy="urdf_joint_speed_only",
            local_candidate_duration_s=None,
            uniform_candidate_duration_s=None,
            source_time_topp_candidate_duration_s=None,
        )
        for key in (
            "joint_speed_limited_segment_count",
            "acceleration_limited_segment_count",
            "tcp_limited_segment_count",
        ):
            result[key] = sum(part[key] for part in parts)
        result["acceleration_limited_segment_count"] = 0
        result["acceleration_correction_scale"] = 1.0
        if saturate_speed_only:
            result["retiming_strategy"] = "segmentwise_urdf_speed_no_ramp"
            result["joint_timing_scale"] = float(np.mean(durations) / dt_s)
            result["joint_speed_limited_segment_count"] = int(np.count_nonzero(
                np.max(np.abs(segment_velocity) / speed_limits, axis=1) >= 1.0 - 1e-6
            ))
        return result

    del preserve_first_phase  # Strict TOPP intentionally spans every phase.

    segment_count = max(0, len(positions) - 1)
    if not segment_count:
        return {
            "waypoint_times_s": np.zeros(1, dtype=np.float64),
            "segment_durations_s": np.zeros(0, dtype=np.float64),
            "joint_timing_scale": 0.0,
            "joint_speed_limited_segment_count": 0,
            "acceleration_limited_segment_count": 0,
            "acceleration_correction_scale": 1.0,
            "tcp_limited_segment_count": 0,
            "maximum_local_timing_scale": 0.0,
            "mean_local_timing_scale": 0.0,
            "duration_s": 0.0,
            "planned_joint_speed_utilization": [0.0] * positions.shape[1],
            "planned_joint_acceleration_utilization": [0.0] * positions.shape[1],
            "limiting_constraint": "stationary",
        }

    steps = np.diff(positions, axis=0)
    source_durations = np.full(segment_count, dt_s, dtype=np.float64)

    def measured_limits(segment_durations):
        segment_velocity = steps / segment_durations[:, None]
        acceleration_rows = [
            2.0 * segment_velocity[0] / segment_durations[0]
        ]
        if segment_count > 1:
            acceleration_rows.extend(
                2.0
                * np.diff(segment_velocity, axis=0)
                / (segment_durations[:-1] + segment_durations[1:])[:, None]
            )
        acceleration_rows.append(
            -2.0 * segment_velocity[-1] / segment_durations[-1]
        )
        return segment_velocity, np.asarray(acceleration_rows)

    source_velocity, source_acceleration = measured_limits(source_durations)
    uniform_scale = max(
        float(np.max(np.abs(source_velocity) / speed_limits)),
        math.sqrt(float(np.max(np.abs(source_acceleration) / acceleration_limits))),
        1.0e-3,
    )
    uniform_durations = source_durations * uniform_scale

    def source_time_topp_candidate():
        """Retiming LP over cuRobo's smooth source-time velocity field."""
        from scipy.optimize import linprog

        waypoint_count = len(positions)
        source_gradient = np.gradient(positions, dt_s, axis=0)
        derivative_envelope = np.maximum(
            np.abs(velocities), np.abs(source_gradient)
        )
        path_speed_squared_upper = np.full(
            waypoint_count, np.inf, dtype=np.float64
        )
        for index in range(waypoint_count):
            active = derivative_envelope[index] > 1.0e-8
            if np.any(active):
                path_speed_squared_upper[index] = float(
                    np.min(
                        (
                            speed_limits[active]
                            / derivative_envelope[index, active]
                        )
                        ** 2
                    )
                )
        path_speed_squared_upper[~np.isfinite(path_speed_squared_upper)] = 1.0
        path_speed_squared_upper[0] = 0.0
        path_speed_squared_upper[-1] = 0.0

        source_acceleration = np.gradient(velocities, dt_s, axis=0)
        constraint_rows = []
        constraint_limits = []
        for index in range(segment_count):
            path_derivative = 0.5 * (
                velocities[index] + velocities[index + 1]
            )
            path_second_derivative = 0.5 * (
                source_acceleration[index]
                + source_acceleration[index + 1]
            )
            current_coefficient = (
                0.5 * path_second_derivative
                - path_derivative / (2.0 * dt_s)
            )
            next_coefficient = (
                0.5 * path_second_derivative
                + path_derivative / (2.0 * dt_s)
            )
            for joint_index in range(positions.shape[1]):
                row = np.zeros(waypoint_count, dtype=np.float64)
                row[index] = current_coefficient[joint_index]
                row[index + 1] = next_coefficient[joint_index]
                constraint_rows.extend((row, -row))
                constraint_limits.extend(
                    (
                        acceleration_limits[joint_index],
                        acceleration_limits[joint_index],
                    )
                )

        result = linprog(
            -np.ones(waypoint_count, dtype=np.float64),
            A_ub=np.asarray(constraint_rows),
            b_ub=np.asarray(constraint_limits),
            bounds=[
                (0.0, float(upper))
                for upper in path_speed_squared_upper
            ],
            method="highs",
        )
        if not result.success or not np.isfinite(result.x).all():
            return None
        path_speed = np.sqrt(np.maximum(result.x, 0.0))
        speed_sum = path_speed[:-1] + path_speed[1:]
        moving_segments = np.max(np.abs(steps), axis=1) > 1.0e-12
        if np.any(moving_segments & (speed_sum <= 1.0e-10)):
            return None
        candidate = np.full(segment_count, dt_s * 1.0e-3, dtype=np.float64)
        active_segments = speed_sum > 1.0e-10
        candidate[active_segments] = 2.0 * dt_s / speed_sum[active_segments]

        # The LP uses cuRobo's smooth velocity field. Verify the actual sampled
        # joint path as well and apply one global correction if interpolation
        # error makes that representation more restrictive.
        candidate_velocity, candidate_acceleration = measured_limits(candidate)
        correction = max(
            float(np.max(np.abs(candidate_velocity) / speed_limits)),
            math.sqrt(
                float(
                    np.max(
                        np.abs(candidate_acceleration)
                        / acceleration_limits
                    )
                )
            ),
            1.0,
        )
        return candidate * correction * (1.0 + 1.0e-10)

    topp_durations = source_time_topp_candidate()

    # Normalized path distance is the time each segment would need at the
    # joint-speed envelope. A scalar path speed of one therefore saturates at
    # least one moving joint without exceeding any other joint limit.
    normalized_distance = np.max(np.abs(steps) / speed_limits, axis=1)
    moving = normalized_distance > 1.0e-12
    direction = np.zeros_like(steps)
    direction[moving] = steps[moving] / normalized_distance[moving, None]
    scalar_acceleration = np.full(segment_count, np.inf, dtype=np.float64)
    for index in np.flatnonzero(moving):
        active = np.abs(direction[index]) > 1.0e-12
        scalar_acceleration[index] = float(
            np.min(acceleration_limits[active] / np.abs(direction[index, active]))
        )

    path_speed = np.ones(segment_count + 1, dtype=np.float64)
    path_speed[0] = 0.0
    for index in range(segment_count):
        if not moving[index]:
            path_speed[index + 1] = path_speed[index]
            continue
        path_speed[index + 1] = min(
            1.0,
            math.sqrt(
                max(
                    0.0,
                    path_speed[index] ** 2
                    + 2.0
                    * scalar_acceleration[index]
                    * normalized_distance[index],
                )
            ),
        )
    path_speed[-1] = 0.0
    for index in range(segment_count - 1, -1, -1):
        if not moving[index]:
            path_speed[index] = min(path_speed[index], path_speed[index + 1])
            continue
        reachable = math.sqrt(
            max(
                0.0,
                path_speed[index + 1] ** 2
                + 2.0
                * scalar_acceleration[index]
                * normalized_distance[index],
            )
        )
        path_speed[index] = min(path_speed[index], reachable)

    durations = np.full(segment_count, dt_s * 1.0e-3, dtype=np.float64)
    speed_sum = path_speed[:-1] + path_speed[1:]
    profiled = moving & (speed_sum > 1.0e-12)
    durations[profiled] = (
        2.0 * normalized_distance[profiled] / speed_sum[profiled]
    )
    for index in np.flatnonzero(moving & ~profiled):
        joint_times = []
        for distance, maximum_speed, maximum_acceleration in zip(
            np.abs(steps[index]), speed_limits, acceleration_limits
        ):
            if distance <= 1.0e-12:
                continue
            transition_distance = maximum_speed**2 / maximum_acceleration
            joint_times.append(
                2.0 * math.sqrt(distance / maximum_acceleration)
                if distance <= transition_distance
                else (
                    2.0 * maximum_speed / maximum_acceleration
                    + (distance - transition_distance) / maximum_speed
                )
            )
        durations[index] = max(joint_times, default=dt_s * 1.0e-3)
    initial_duration = float(np.sum(durations))

    # Direction changes add joint acceleration beyond the scalar forward/
    # backward pass. Stretch only adjacent intervals until every discrete
    # boundary satisfies the model envelope; unaffected cruise intervals stay
    # at full speed.
    for _ in range(128):
        segment_velocity, acceleration_rows = measured_limits(durations)
        ratios = np.max(
            np.abs(acceleration_rows) / acceleration_limits, axis=1
        )
        if float(np.max(ratios)) <= 1.0 + 1.0e-9:
            break
        factors = np.ones(segment_count, dtype=np.float64)
        factors[0] = max(factors[0], math.sqrt(max(1.0, ratios[0])))
        for boundary, ratio in enumerate(ratios[1:-1]):
            factor = math.sqrt(max(1.0, float(ratio)))
            factors[boundary] = max(factors[boundary], factor)
            factors[boundary + 1] = max(factors[boundary + 1], factor)
        factors[-1] = max(factors[-1], math.sqrt(max(1.0, ratios[-1])))
        durations *= factors * (1.0 + 1.0e-10)
    else:
        raise RuntimeError("joint path acceleration retiming did not converge")

    # Use the shortest physically valid time law. The source-time TOPP LP is
    # normally best for long, smooth cuRobo paths; the two deterministic
    # fallbacks cover tiny and degenerate paths without changing geometry.
    local_duration = float(np.sum(durations))
    uniform_duration = float(np.sum(uniform_durations))
    candidates = {
        "local_forward_backward": durations,
        "uniform_curobo_time_law": uniform_durations,
    }
    if topp_durations is not None:
        candidates["source_time_topp_lp"] = topp_durations
    retiming_strategy, durations = min(
        candidates.items(), key=lambda item: float(np.sum(item[1]))
    )
    durations = np.asarray(durations, dtype=np.float64).copy()
    constrained_duration = None
    refinement_wall_s = 0.0
    if refine_acceleration_timing:
        import time
        refinement_started = time.perf_counter()
        refined = _refine_acceleration_timing(
            steps, durations, speed_limits, acceleration_limits
        )
        refinement_wall_s = time.perf_counter() - refinement_started
        if refined is not None:
            refined_velocity, refined_acceleration = measured_limits(refined)
            if (np.max(np.abs(refined_velocity) / speed_limits) <= 1 + 1e-9
                    and np.max(np.abs(refined_acceleration) / acceleration_limits) <= 1 + 1e-9):
                durations = refined
                retiming_strategy = 'local_acceleration_constrained'
                constrained_duration = float(durations.sum())
    topp_duration = (
        None
        if topp_durations is None
        else float(np.sum(topp_durations))
    )

    segment_velocity, acceleration_rows = measured_limits(durations)
    speed_utilization = np.max(
        np.abs(segment_velocity) / speed_limits, axis=0
    )
    acceleration_utilization = np.max(
        np.abs(acceleration_rows) / acceleration_limits, axis=0
    )
    maximum_speed_utilization = float(np.max(speed_utilization))
    maximum_acceleration_utilization = float(np.max(acceleration_utilization))
    limiting_constraint = (
        "joint_acceleration"
        if maximum_acceleration_utilization >= maximum_speed_utilization
        else "joint_speed"
    )
    waypoint_times = np.r_[0.0, np.cumsum(durations)]
    timing_scale = float(np.mean(durations) / dt_s)
    return {
        "waypoint_times_s": waypoint_times,
        "segment_durations_s": durations,
        "joint_timing_scale": timing_scale,
        "joint_speed_limited_segment_count": (
            np.count_nonzero(
                np.max(np.abs(segment_velocity) / speed_limits, axis=1)
                >= 1.0 - 1.0e-6
            )
        ),
        "acceleration_limited_segment_count": (
            np.count_nonzero(
                np.max(np.abs(acceleration_rows) / acceleration_limits, axis=1)
                >= 1.0 - 1.0e-6
            )
        ),
        "acceleration_correction_scale": (
            float(np.sum(durations)) / max(initial_duration, 1.0e-12)
        ),
        "tcp_limited_segment_count": 0,
        "maximum_local_timing_scale": float(np.max(durations) / dt_s),
        "mean_local_timing_scale": timing_scale,
        "duration_s": float(waypoint_times[-1]),
        "planned_joint_speed_utilization": speed_utilization.tolist(),
        "planned_joint_acceleration_utilization": acceleration_utilization.tolist(),
        "limiting_constraint": limiting_constraint,
        "retiming_strategy": retiming_strategy,
        "local_candidate_duration_s": local_duration,
        "uniform_candidate_duration_s": uniform_duration,
        "source_time_topp_candidate_duration_s": topp_duration,
        "constrained_candidate_duration_s": constrained_duration,
        "acceleration_refinement_wall_s": refinement_wall_s,
    }


def cruise_phase_timing(positions, timing, joint_speed_limits, phase_ranges,
                        ramp_fraction=0.25, joint_acceleration_limits=None):
    """Redistribute time along checked free-space paths, never their geometry.

    A cosine velocity ramp joins a cruise plateau. A candidate is accepted only
    when it still respects the supplied joint speed and acceleration envelope.
    Unselected/contact phases are unchanged.
    """
    positions = np.asarray(positions, dtype=np.float64)
    limits = np.asarray(joint_speed_limits, dtype=np.float64)
    acceleration_limits = (
        None
        if joint_acceleration_limits is None
        else np.asarray(joint_acceleration_limits, dtype=np.float64)
    )
    if (positions.ndim != 2 or not np.isfinite(positions).all()
            or not np.isfinite(limits).all() or np.any(limits <= 0)
            or (
                acceleration_limits is not None
                and (
                    acceleration_limits.shape != limits.shape
                    or not np.isfinite(acceleration_limits).all()
                    or np.any(acceleration_limits <= 0)
                )
            )
            or not 0 < ramp_fraction < 0.5):
        raise ValueError("invalid cruise path, speed limits or ramp fraction")
    durations = np.asarray(timing["segment_durations_s"], dtype=float).copy()
    if durations.shape != (len(positions) - 1,):
        raise ValueError("timing must match path intervals")
    required = np.max(np.abs(np.diff(positions, axis=0)) / limits, axis=1)
    grid = np.linspace(0., 1., 8193)
    r = float(ramp_fraction)
    def prefix(t):
        return (t - r / np.pi * np.sin(np.pi * t / r)) / (2 * (1 - r))
    distance = np.where(grid < r, prefix(grid),
                        np.where(grid > 1 - r, 1 - prefix(1 - grid),
                                 (grid - r / 2) / (1 - r)))
    previous_end = 0
    changed = []
    for start, end in phase_ranges:
        if not 0 <= previous_end <= start < end < len(positions):
            raise ValueError("cruise phases must be disjoint ordered path ranges")
        previous_end = end
        cost = required[start:end]
        length = float(cost.sum())
        if length <= 1e-9:
            continue
        progress = np.r_[0., np.cumsum(cost)] / length
        times = np.interp(progress, distance, grid) * length / (1 - r)
        candidate = np.maximum(np.diff(times), np.maximum(cost, 1e-6))
        # A short or already efficient leg should not become slower. When a
        # physical acceleration envelope is available, reject a shortcut that
        # would reintroduce an unmodelled acceleration spike.
        if candidate.sum() >= durations[start:end].sum():
            continue
        trial = durations.copy()
        trial[start:end] = candidate
        if acceleration_limits is not None:
            step_velocity = np.diff(positions, axis=0) / trial[:, None]
            acceleration = [2.0 * step_velocity[0] / trial[0]]
            if len(step_velocity) > 1:
                acceleration.extend(
                    2.0 * np.diff(step_velocity, axis=0)
                    / (trial[:-1] + trial[1:])[:, None]
                )
            acceleration.append(-2.0 * step_velocity[-1] / trial[-1])
            if np.any(
                np.abs(np.asarray(acceleration))
                > acceleration_limits[None, :] * (1.0 + 1.0e-9)
            ):
                continue
        durations[start:end] = candidate
        changed.append([int(start), int(end)])
    result = dict(timing)
    result.update(segment_durations_s=durations,
                  waypoint_times_s=np.r_[0., np.cumsum(durations)],
                  duration_s=float(durations.sum()),
                  cruise_phase_ranges=changed,
                  cruise_ramp_fraction=r)
    original = np.asarray(timing["segment_durations_s"])
    if len(original) and original.max() > 0:
        result["maximum_local_timing_scale"] *= durations.max() / original.max()
        result["mean_local_timing_scale"] *= durations.mean() / original.mean()
    result["cruise_duration_saved_s"] = timing["duration_s"] - result["duration_s"]
    return result


def local_trajectory_timing(
    positions,
    velocities,
    interpolation_dt_s,
    maximum_joint_speed_rad_s,
    maximum_joint_acceleration_rad_s2,
    tcp_cumulative_path_m=None,
    maximum_tcp_speed_m_s=None,
    minimum_duration_s=0.0,
    minimum_phase_durations_s=None,
):
    """Build waypoint times without slowing unaffected segments for a TCP peak."""
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    velocities = np.atleast_2d(np.asarray(velocities, dtype=np.float64))
    if positions.shape != velocities.shape or not len(positions):
        raise ValueError("joint positions and velocities must have matching rows")
    dt_s = float(interpolation_dt_s)
    minimum_duration = float(minimum_duration_s)
    if dt_s <= 0.0 or minimum_duration < 0.0:
        raise ValueError("trajectory durations must be non-negative with positive dt")

    maximum_speed = np.asarray(maximum_joint_speed_rad_s, dtype=np.float64)
    maximum_acceleration = np.asarray(
        maximum_joint_acceleration_rad_s2, dtype=np.float64
    )
    joint_scale = trajectory_time_scale(
        velocities,
        dt_s,
        maximum_speed,
        maximum_acceleration,
        minimum_scale=0.0,
    )
    segment_count = max(0, len(positions) - 1)
    if not segment_count:
        return {
            "waypoint_times_s": np.zeros(1, dtype=np.float64),
            "segment_durations_s": np.zeros(0, dtype=np.float64),
            "joint_timing_scale": joint_scale,
            "joint_speed_limited_segment_count": 0,
            "acceleration_limited_segment_count": 0,
            "acceleration_correction_scale": 1.0,
            "tcp_limited_segment_count": 0,
            "maximum_local_timing_scale": joint_scale,
            "mean_local_timing_scale": joint_scale,
            "duration_s": max(dt_s, minimum_duration),
        }

    joint_steps = np.diff(positions, axis=0)
    joint_required = np.max(np.abs(joint_steps) / maximum_speed, axis=1)
    segment_durations = np.full(
        segment_count, dt_s * max(joint_scale, 1e-3), dtype=np.float64
    )
    joint_speed_limited = joint_required > segment_durations
    segment_durations = np.maximum(segment_durations, joint_required)
    tcp_limited = np.zeros(segment_count, dtype=bool)
    if maximum_tcp_speed_m_s is not None:
        tcp_limit = np.asarray(maximum_tcp_speed_m_s, dtype=np.float64)
        cumulative = np.asarray(tcp_cumulative_path_m, dtype=np.float64)
        if tcp_limit.ndim == 0:
            tcp_limit = np.full(segment_count, float(tcp_limit), dtype=np.float64)
        if tcp_limit.shape != (segment_count,):
            raise ValueError("TCP speed limits must be scalar or match segment count")
        if np.any(tcp_limit <= 0.0):
            raise ValueError("maximum TCP speed must be positive")
        if cumulative.shape != (len(positions),):
            raise ValueError("TCP cumulative path must match the trajectory row count")
        if not np.isfinite(cumulative).all() or np.any(np.diff(cumulative) < 0.0):
            raise ValueError("TCP cumulative path must be finite and monotonic")
        tcp_required = np.diff(cumulative) / tcp_limit
        tcp_limited = tcp_required > segment_durations
        segment_durations = np.maximum(segment_durations, tcp_required)

    for start, end, phase_minimum in minimum_phase_durations_s or []:
        start = int(start)
        end = int(end)
        phase_minimum = float(phase_minimum)
        if start < 0 or end > segment_count or start >= end or phase_minimum < 0.0:
            raise ValueError("phase duration ranges must be valid, ordered segments")
        phase_duration = float(np.sum(segment_durations[start:end]))
        if phase_duration < phase_minimum:
            segment_durations[start:end] *= phase_minimum / max(
                phase_duration, 1e-12
            )

    raw_duration = float(np.sum(segment_durations))
    minimum_scale = max(1.0, minimum_duration / max(raw_duration, 1e-12))
    segment_durations *= minimum_scale

    acceleration_limited = np.zeros(segment_count, dtype=bool)
    acceleration_correction_scale = 1.0
    if segment_count > 1:
        segment_velocities = joint_steps / segment_durations[:, None]
        boundary_dt = 0.5 * (
            segment_durations[:-1] + segment_durations[1:]
        )
        acceleration_ratio = np.max(
            np.abs(np.diff(segment_velocities, axis=0))
            / boundary_dt[:, None]
            / maximum_acceleration,
            axis=1,
        )
        acceleration_limited[:-1] |= acceleration_ratio > 1.0
        acceleration_limited[1:] |= acceleration_ratio > 1.0
        acceleration_correction_scale = max(
            1.0, math.sqrt(float(np.max(acceleration_ratio)))
        )
        segment_durations *= acceleration_correction_scale

    local_scales = segment_durations / dt_s
    waypoint_times = np.concatenate(
        [np.zeros(1, dtype=np.float64), np.cumsum(segment_durations)]
    )
    return {
        "waypoint_times_s": waypoint_times,
        "segment_durations_s": segment_durations,
        "joint_timing_scale": joint_scale,
        "joint_speed_limited_segment_count": int(
            np.count_nonzero(joint_speed_limited)
        ),
        "acceleration_limited_segment_count": int(
            np.count_nonzero(acceleration_limited)
        ),
        "acceleration_correction_scale": acceleration_correction_scale,
        "tcp_limited_segment_count": int(np.count_nonzero(tcp_limited)),
        "maximum_local_timing_scale": float(np.max(local_scales)),
        "mean_local_timing_scale": float(np.mean(local_scales)),
        "duration_s": float(waypoint_times[-1]),
    }
