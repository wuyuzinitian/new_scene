"""Bounded encoder-progress extension, never a wider opening tolerance."""
import math


class HandProgressWatchdog:
    def __init__(self, start, target, nominal_s):
        if not all(math.isfinite(x) for x in (start, target, nominal_s)) or nominal_s <= 0.:
            raise ValueError('Finite hand state and positive timeout required')
        self.target = float(target)
        self.nominal_s = float(nominal_s)
        self.maximum_s = self.nominal_s + .6
        self.best_error = abs(start-target)
        self.last_progress_s = 0.

    def expired(self, elapsed_s, angle):
        if not math.isfinite(angle) or not math.isfinite(elapsed_s) or elapsed_s < 0.:
            raise ValueError('Invalid hand progress observation')
        error = abs(angle-self.target)
        if error < self.best_error-.002:
            self.best_error = error
            self.last_progress_s = elapsed_s
        if elapsed_s < self.nominal_s-1e-9:
            return False
        return elapsed_s >= self.maximum_s-1e-9 or elapsed_s-self.last_progress_s >= .15-1e-9
