"""Advance indexed feed on the main simulation thread."""

from collections import deque
from math import cos, pi

import numpy as np


class FeedMotionWindow:
    """Bound translation and rotation of the whole parcel after the belt stops."""

    def __init__(self, dt, radii, window_s=.20):
        self.samples = deque(maxlen=max(3, int(np.ceil(window_s / dt)) + 1))
        self.radii = np.asarray(radii)

    def observe(self, centers, orientations):
        self.samples.append((np.asarray(centers), np.asarray(orientations)))

    def bound_m(self, *, require_full=True):
        if not self.samples or (require_full and len(self.samples) < self.samples.maxlen):
            return None
        centers, quaternions = (np.asarray(series) for series in zip(*self.samples))
        centers = centers.astype(float).swapaxes(0, 1)
        quaternions = quaternions.astype(float).swapaxes(0, 1)
        norms = np.linalg.norm(quaternions, axis=-1, keepdims=True)
        if not (np.isfinite(centers).all() and np.isfinite(norms).all() and (norms > 0.).all()):
            return None
        quaternions /= norms
        translation = np.linalg.norm(centers[:, :, None] - centers[:, None, :], axis=-1)
        cos_half = np.abs(quaternions @ quaternions.swapaxes(1, 2))
        # For each pose pair, bound any material point by center travel plus
        # the rotation chord of a point on the parcel's bounding sphere.
        rotation = 2 * self.radii[:, None, None] * np.sqrt(np.maximum(0., 1. - cos_half**2))
        return (translation + rotation).max(axis=(1, 2))

    def bounded(self):
        bound = self.bound_m()
        return bound is not None and bool(np.all(bound <= .004))


class RowFeed:
    def __init__(self, dt, distance, drive, *, event_settle=False, ramp_s=0., forward_compensation_s=.13,
                 smooth_brake=False):
        self.drive = drive
        self.speed = .16 if distance >= 0. else -.16
        full_speed_ticks = round((abs(distance) / .16 + (forward_compensation_s if distance > 0. else 0.)) / dt)
        half_ramp = min(full_speed_ticks, round(ramp_s / (2 * dt)))
        self.ramp_ticks = 2 * half_ramp
        self.drive_ticks = full_speed_ticks + half_ramp
        self.event_settle = event_settle
        self.smooth_brake = smooth_brake
        self.minimum_settle_ticks = round(.10 / dt)
        self.still_ticks = 0
        self.total_ticks = self.drive_ticks + round(.40 / dt)
        self.ticks = 0
        self.armed = False
        self.current_speed = 0.
        self.before = None

    @property
    def done(self):
        return self.settled or self.ticks >= self.total_ticks

    @property
    def settled(self):
        if not self.event_settle:
            return self.ticks >= self.total_ticks
        return self.ticks >= self.drive_ticks + self.minimum_settle_ticks and self.still_ticks >= 5

    def step(self, clear, *, stationary=False):
        """Called after each physics step; authorize the next tick only if clear."""
        if self.armed:
            self.ticks += 1
            if self.ticks > self.drive_ticks:
                self.still_ticks = self.still_ticks + 1 if stationary else 0
        self.armed = clear and not self.done
        speed = 0.
        if self.armed and self.ticks < self.drive_ticks:
            remaining = self.drive_ticks - self.ticks
            speed = self.speed
            if remaining <= self.ramp_ticks:
                phase = (remaining - .5) / self.ramp_ticks
                speed *= .5 * (1. - cos(pi * phase)) if self.smooth_brake else phase
        if speed != self.current_speed:
            self.drive(speed)
            self.current_speed = speed

    def pause(self):
        self.armed = False
        if self.current_speed != 0.:
            self.drive(0.)
            self.current_speed = 0.
