"""Unpromoted paired approach experiment; never imported by runtime entrypoints."""
import copy

import numpy as np

from isaaclab_pipeline.curobo_planner import _serialized_motion_gen


@_serialized_motion_gen
def check_approach_lead_curves(self, joint_names, nominal, measured_start, contact_obstacles):
    """Share native samples, not contact allowances, for nominal/actual starts."""
    nominal = np.ascontiguousarray(nominal, dtype=np.float64)
    start = np.asarray(measured_start, dtype=np.float64)
    if (nominal.ndim != 2 or not len(nominal) or nominal.shape[1] != len(joint_names)
            or start.shape != (len(joint_names),) or not np.isfinite(nominal).all()
            or not np.isfinite(start).all()
            or getattr(self, '_attached_payload_box', None) is not None):
        raise ValueError('Paired unloaded approach requires finite matching joint samples')
    extended = np.vstack([start, .5*(start+nominal[0]), nominal])
    paths = (nominal, extended)
    checker = self.motion_gen.world_collision
    flags = checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
    previous = [(name, bool(flags[i])) for i, name in enumerate(checker._env_obbs_names[0])
                if name in contact_obstacles]
    self.set_obstacle_states([(name, False) for name, _ in previous])
    try:
        cache = getattr(self, '_unloaded_collision_proofs', {})
        keys = [self._unloaded_collision_key(joint_names, path, contact_obstacles) for path in paths]
        reports = [({**copy.deepcopy(cache[key]), 'unloaded_curve_proof_reused': True,
                     'proof_signature': key} if key is not None and key in cache else None)
                   for key in keys]
        pending = [i for i, report in enumerate(reports) if report is None]
        if pending:
            # The nominal curve is exactly the suffix of the measured one.
            # One native query proves every original row for both scopes.
            native = np.asarray(self.check_states(joint_names,
                extended if 1 in pending else nominal), dtype=bool)
            expected = len(extended) if 1 in pending else len(nominal)
            if native.shape != (expected,):
                raise RuntimeError('Native approach validity shape mismatch')
            validity = (native[2:] if 1 in pending else native, native)
            failed = []
            for i in pending:
                valid = bool(validity[i].all())
                reports[i] = dict(passed=valid, sample_count=len(paths[i]),
                                  other_obstacles_and_self_checked=True)
                if not valid:
                    failed.append(i)
            released = getattr(self, 'release_departure_obstacle', None)
            if failed and released is not None:
                # Every path keeps its own initial depth/exit face and full
                # separation envelope. A measured contact never certifies
                # the nominal path, even though native GPU work is batched.
                departures = self.check_release_departures(joint_names,
                    [paths[i] for i in failed], released)
                if len(departures) != len(failed):
                    raise RuntimeError('Paired departure report count mismatch')
                for i, report in zip(failed, departures):
                    reports[i] = report
            for i in pending:
                if keys[i] is not None and reports[i].get('passed') is True:
                    cache.pop(keys[i], None)
                    cache[keys[i]] = copy.deepcopy(reports[i])
            while len(cache) > 2:
                cache.pop(next(iter(cache)))
            self._unloaded_collision_proofs = cache
        return reports
    finally:
        self.set_obstacle_states(previous)
