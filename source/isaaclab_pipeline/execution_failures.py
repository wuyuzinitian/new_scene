"""Bound retries using perceived geometry, not transient SAM IDs or GT names."""

import numpy as np


class FailedExtractionRegistry:
    def __init__(self, maximum_attempts=2, tolerance_m=0.04):
        self.maximum_attempts = maximum_attempts
        self.tolerance_m = tolerance_m
        self.records = []

    def _match(self, box):
        if box is None:
            return None
        center = np.asarray(box['center'], dtype=float)
        size = np.sort(np.asarray(box['dimensions'], dtype=float))
        matches = [(np.linalg.norm(center-r['center']), r) for r in self.records
                   if np.max(np.abs(size-r['size'])) <= self.tolerance_m]
        if not matches:
            return None
        distance, record = min(matches, key=lambda item: item[0])
        return record if distance <= self.tolerance_m else None

    def record(self, box):
        if box is None:
            return
        match = self._match(box)
        if match is None:
            match = {'center': np.asarray(box['center'], dtype=float).copy(),
                     'size': np.sort(np.asarray(box['dimensions'], dtype=float)), 'attempts': 0}
            self.records.append(match)
        match['attempts'] += 1

    def blocked(self, box):
        match = self._match(box)
        return match is not None and match['attempts'] >= self.maximum_attempts

    def scene_progress(self):
        # Removing a package can unblock extraction. Allow one new probe,
        # rather than erasing all failed-instance history after another pick.
        for record in self.records:
            record['attempts'] = max(0, record['attempts'] - 1)
