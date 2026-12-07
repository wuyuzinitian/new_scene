"""Clamped joint-space blend for the checked P1 transport/descend route."""

import numpy as np
from scipy.interpolate import CubicSpline, PPoly

from .motion_limits import ARM_ACCELERATION_RAD_S2, ARM_VELOCITY_RAD_S


def extrema(spline):
    """Evaluate each axis at knots and all interior derivative roots."""
    poly = []
    for axis in range(spline.c.shape[-1]):
        joint = PPoly(spline.c[:, :, axis], spline.x, extrapolate=False)
        roots = joint.derivative().roots(extrapolate=False)
        times = np.r_[spline.x, roots[np.isfinite(roots)]]
        poly.append(joint(times))
    return np.stack([(row.min(), row.max()) for row in poly], axis=-1)


def make_blend(points, dt, limits, velocity_cap=ARM_VELOCITY_RAD_S,
               acceleration_cap=ARM_ACCELERATION_RAD_S2, minimum_s=0.):
    points = np.asarray(points)
    distances = np.max(np.abs(np.diff(points, axis=0)), axis=1)
    if len(distances) < 2 or np.any(distances < 1e-6):
        return None
    durations = np.sqrt(distances)
    knots = np.r_[0., np.cumsum(durations) / durations.sum()]
    spline = CubicSpline(knots, points, bc_type='clamped')
    position_range = extrema(spline)
    if (np.any(position_range[0] < limits[:, 0]) or np.any(position_range[1] > limits[:, 1])):
        return None
    max_speed = float(np.max(np.abs(extrema(spline.derivative()))))
    max_accel = float(np.max(np.abs(extrema(spline.derivative(2)))))
    ticks = int(np.ceil(max(max_speed / velocity_cap, np.sqrt(max_accel / acceleration_cap), minimum_s) / dt))
    interval = ticks * dt

    def sample(u):
        return spline(u), spline(u, 1) / interval, spline(u, 2) / interval**2

    return ticks, max_speed, sample
