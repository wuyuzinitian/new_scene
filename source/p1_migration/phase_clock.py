"""Bounded path-clock feedback for the IsaacLab loaded lift probe."""

import numpy as np

from .motion_limits import ARM_ACCELERATION_RAD_S2


class EffortPhaseClock:
    def __init__(self, dt, nominal_ticks, *, initial_slip_m=0., initial_pad_forces_n=None,
                 effort_warning_ratio=.995, terminal_brake=False):
        self.dt = dt
        self.nominal_s = dt * nominal_ticks
        self.time = 0.
        self.rate = self.grip_rate(initial_slip_m)
        self.requested_rate = self.rate
        self.peak_acceleration = 0.
        self.minimum_rate = self.rate
        self.previous_slip_m = initial_slip_m
        self.slip_velocity_m_s = 0.
        self.grip_warning_at_s = None
        self.pad_warning_at_s = None
        self.initial_pad_forces_n = (None if initial_pad_forces_n is None else
                                     np.asarray(initial_pad_forces_n, dtype=float))
        self.pad_force_ratio = 1.
        self.minimum_pad_force_ratio = 1.
        self.effort_warning_ratio = effort_warning_ratio
        self.terminal_brake = terminal_brake

    @staticmethod
    def grip_rate(slip_m):
        return float(np.clip(1. - 50. * max(0., slip_m - .008), .25, 1.))

    def step(self, sample):
        old = self.rate
        target_rate = self.requested_rate
        if self.terminal_brake:
            progress = self.time / self.nominal_s
            ramp = float(np.clip((progress - .70) / .22, 0., 1.))
            target_rate = min(target_rate, 1. - .55 * ramp**2 * (3. - 2. * ramp))
        requested = np.clip((target_rate - old) / self.dt, -3.5, 1.5)

        def trial(scale):
            rate = float(np.clip(old + requested * scale * self.dt, .25, 1.))
            t = min(self.nominal_s, self.time + rate * self.dt)
            if self.nominal_s - t < 1e-10:
                t = self.nominal_s
            u = t / self.nominal_s
            position, velocity, accel = sample(u)
            acceleration = accel * rate**2 + velocity * ((rate - old) / self.dt)
            return rate, t, position, velocity * rate, acceleration

        for scale in (1., .5, .25, .125, 0.):
            rate, t, position, velocity, acceleration = trial(scale)
            if np.max(np.abs(acceleration)) <= ARM_ACCELERATION_RAD_S2 + 1e-9:
                break
        else:
            raise RuntimeError('Phase clock could not preserve the existing acceleration bound')
        self.rate, self.time = rate, t
        self.minimum_rate = min(self.minimum_rate, rate)
        self.peak_acceleration = max(self.peak_acceleration, float(np.max(np.abs(acceleration))))
        return position, velocity, acceleration

    def observe(self, effort, limit, error, *, grip_slip_m=0., pad_forces_n=None):
        constrained_correction = (np.abs(effort) >= self.effort_warning_ratio * limit) & (effort * error < 0.)
        lag = np.max(np.where(constrained_correction, np.abs(error), 0.))
        effort_rate = 1. - 20. * max(0., lag - .010)
        slip_delta = (grip_slip_m - self.previous_slip_m) / self.dt
        self.previous_slip_m = grip_slip_m
        decay = np.exp(-self.dt / .025)
        self.slip_velocity_m_s = decay * self.slip_velocity_m_s + (1. - decay) * slip_delta
        predicted_slip = grip_slip_m
        if grip_slip_m >= .004:
            predicted_slip += .060 * max(0., self.slip_velocity_m_s)
        grip_rate = self.grip_rate(predicted_slip)
        if grip_rate < 1. and self.grip_warning_at_s is None:
            self.grip_warning_at_s = self.time
        pad_rate = 1.
        if pad_forces_n is not None and self.initial_pad_forces_n is not None:
            ratio = float(np.clip(np.min(np.asarray(pad_forces_n) /
                                         np.maximum(self.initial_pad_forces_n, 5.)), 0., 1.))
            self.pad_force_ratio = decay * self.pad_force_ratio + (1. - decay) * ratio
            self.minimum_pad_force_ratio = min(self.minimum_pad_force_ratio, self.pad_force_ratio)
            pad_rate = 1. - 2. * max(0., .55 - self.pad_force_ratio)
            if pad_rate < 1. and self.pad_warning_at_s is None:
                self.pad_warning_at_s = self.time
        self.requested_rate = float(np.clip(min(effort_rate, grip_rate, pad_rate), .25, 1.))
