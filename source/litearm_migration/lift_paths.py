"""LiteArm lift paths use ordinary collision checks, without exit-history gates."""
import os
import copy
import hashlib
import numpy as np


class LiftPathChecks:
    def _loaded_collision_key(self, names, positions):
        if (not getattr(self, 'reuse_loaded_collision_proofs', False)
                or os.environ.get('LITEARM_LOADED_PROOF_CACHE', '0') != '1'):
            return None
        from isaaclab_pipeline.grasp_collision_proofs import loaded_contact_key
        key = loaded_contact_key(self, names, positions,
            (getattr(self, '_attached_payload_box', None) or {}).get('name'), ())
        if key is None:
            return None
        from .cylinder_refinement import enabled, source_signature
        from .placement_rails import enabled as rails_enabled
        policy = source_signature() if enabled() else None
        return hashlib.sha256((f'litearm_loaded_parcel_tool_contacts_v2:{policy}:{rails_enabled()}:' + key).encode()).hexdigest()

    def _remember_loaded_collision_proof(self, names, positions, report):
        key = self._loaded_collision_key(names, positions)
        if key is None or not report.get('passed'):
            return
        cache = getattr(self, '_litearm_loaded_proofs', None)
        if cache is None:
            cache = self._litearm_loaded_proofs = {}
        if len(cache) >= 16 and key not in cache:
            cache.pop(next(iter(cache)))
        cache[key] = copy.deepcopy(report)
        self._loaded_collision_proof = (key, copy.deepcopy(report))

    def _loaded_path_proofs(self, names, paths):
        unique, indices, seen = [], [], {}
        for path in paths:
            rows = np.ascontiguousarray(path, dtype=np.float64)
            identity = (rows.shape, rows.tobytes())
            if identity not in seen:
                seen[identity] = len(unique)
                unique.append(path)
            indices.append(seen[identity])
        reports = self._distinct_loaded_path_proofs(names, unique)
        return [copy.deepcopy(reports[i]) for i in indices] if len(unique) != len(paths) else reports

    def _distinct_loaded_path_proofs(self, names, paths):
        keys = [self._loaded_collision_key(names, path) for path in paths]
        cache = getattr(self, '_litearm_loaded_proofs', {})
        reports = [dict(copy.deepcopy(cache[key]), loaded_curve_proof_reused=True,
                        proof_signature=key) if key is not None and key in cache else None
                   for key in keys]
        missing = [i for i, report in enumerate(reports) if report is None]
        fresh = self._uncached_loaded_path_proofs(names, [paths[i] for i in missing])
        for i, report in zip(missing, fresh):
            reports[i] = report
            self._remember_loaded_collision_proof(names, paths[i], report)
        return reports

    def _uncached_loaded_path_proofs(self, names, paths):
        """Reject from witnesses early; accept only after every state is checked."""
        groups = {}
        for i, path in enumerate(paths):
            groups.setdefault(tuple(path[0]), []).append(i)
        proofs = [None] * len(paths)
        progressive = os.environ.get('LITEARM_PROGRESSIVE_LOADED_CHECKS', '1') == '1'
        for owners in groups.values():
            check_states = (self._check_distinct_loaded_states if len(owners) > 1
                            else self._loaded_states_without_exit)
            probes = {}
            for i in owners:
                n = len(paths[i])
                probes[i] = (np.unique([0, n-1, n//4, n//2, 3*n//4])
                             if progressive and n > 16 else np.arange(n))
            values = check_states(names, np.vstack([
                paths[i][probes[i]] for i in owners]))
            details = getattr(self, 'last_loaded_state_failures', {})
            exemptions = getattr(self, 'last_initial_contact_exemptions', [])
            pending, offset = {}, 0
            for i in owners:
                selected = probes[i]
                bad = selected[~values[offset:offset+len(selected)]]
                failures = [dict(sample_index=int(selected[j]), **details.get(offset+j, {}))
                            for j in np.flatnonzero(~values[offset:offset+len(selected)])]
                offset += len(selected)
                proofs[i] = dict(passed=not len(bad), invalid_sample_indices=bad.tolist(),
                    collision_failures=failures,
                    checked_sample_count=len(selected), total_sample_count=len(paths[i]),
                    initial_contact_pair_exemptions=exemptions)
                if not len(bad) and len(selected) < len(paths[i]):
                    pending[i] = np.setdiff1d(np.arange(len(paths[i])), selected, assume_unique=True)
            if pending:
                # Retain the measured start for identical contact-pair exemption
                # semantics, even though that state was already checked above.
                values = check_states(names, np.vstack([
                    paths[owners[0]][:1], *[paths[i][indices] for i, indices in pending.items()]]))
                details = getattr(self, 'last_loaded_state_failures', {})
                offset = 1
                for i, indices in pending.items():
                    bad = indices[~values[offset:offset+len(indices)]]
                    failures = [dict(sample_index=int(indices[j]), **details.get(offset+j, {}))
                                for j in np.flatnonzero(~values[offset:offset+len(indices)])]
                    if not values[0]:
                        failures.insert(0, dict(sample_index=0, **details.get(0, {})))
                    offset += len(indices)
                    proofs[i].update(passed=bool(values[0]) and not len(bad),
                        collision_failures=failures,
                        invalid_sample_indices=([0] if not values[0] else [])+bad.tolist(),
                        checked_sample_count=len(paths[i]))
            for i in owners:
                proof = proofs[i]
                proof.update(initial_contacts=[], exit_history_check=False,
                    policy='loaded_tool_parcel_contacts_without_exit_gate',
                    other_obstacles_and_self_clear=proof['passed'],
                    early_rejected=not proof['passed'] and proof['checked_sample_count'] < len(paths[i]))
                if not proof['passed']:
                    proof.update(reason='litearm_loaded_state_collision',
                        first_detected_invalid_sample=min(proof['invalid_sample_indices']),
                        litearm_prefix_revalidation_required=(
                            os.environ.get('LITEARM_REUSE_REJECTED_PREFIX', '0') == '1'))
        return proofs

    def _check_distinct_loaded_states(self, names, positions):
        # Keep the measured anchor first: it defines initial contact exemptions.
        rows = np.ascontiguousarray(positions, dtype=np.float64)
        keys = rows.view(np.dtype((np.void, rows.shape[1] * rows.itemsize))).ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        if len(first) == len(rows):
            return self._loaded_states_without_exit(names, rows)
        order = np.argsort(first)
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        lookup = remap[inverse]
        valid = self._loaded_states_without_exit(names, rows[first[order]])
        if valid.shape != (len(first),):
            raise RuntimeError('Incomplete loaded state collision batch')
        details = getattr(self, 'last_loaded_state_failures', {})
        self.last_loaded_state_failures = {
            int(i): details[int(lookup[i])] for i in np.flatnonzero(~valid[lookup])
            if int(lookup[i]) in details}
        return valid[lookup]

    def _loaded_states_without_exit(self, joint_names, positions):
        from curobo.types.state import JointState
        from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
        rows = np.asarray(positions, dtype=float)
        state = JointState.from_position(self.tensor_args.to_device(np.ascontiguousarray(
            rows[:, [joint_names.index(n) for n in self.joint_names]])), joint_names=list(self.joint_names))
        kinematics = self.motion_gen.compute_kinematics(state)
        spheres = kinematics.robot_spheres.detach().cpu().numpy()
        config = self.motion_gen.kinematics.kinematics_config
        links = config.link_sphere_idx_map.detach().cpu().numpy()
        checker = self.motion_gen.world_collision
        sizes, poses, enabled = [v[0].detach().cpu().numpy().copy() for v in checker._cube_tensor_list]
        from . import placement_rails
        payload = getattr(self, '_attached_payload_box', None)
        rails = placement_rails.active_rails(self, checker._env_obbs_names[0], enabled) if (
            payload is not None and placement_rails.enabled()) else ()
        rail_hits = placement_rails.invalid_states(kinematics.ee_pose, payload, rails) if rails else {}
        contacts = []
        tool_links = {int(index) for name, index in
                      getattr(config, 'link_name_to_idx_map', {}).items()
                      if name == 'graspgen_base' or name.startswith('rq_')}
        for i, name in enumerate(checker._env_obbs_names[0]):
            if not name or not enabled[i]:
                continue
            depth = obstacle_sphere_penetrations(spheres[0], poses[i], sizes[i])
            touched = set(links[(depth > 0) & (spheres[0, :, 3] > 0)].tolist())
            # During loaded extraction, neighboring parcels may contact the
            # gripper/payload. Arm links and fixed infrastructure stay checked.
            if name.startswith('parcel_'):
                touched.update(tool_links)
            if touched:
                contacts.append((i, name, touched))
        previous = [(name, bool(enabled[i])) for i, name, _ in contacts]
        self.set_obstacle_states([(name, False) for _, name, _ in contacts])
        try:
            valid = np.asarray(self.check_states(joint_names, rows), dtype=bool)
            from .cylinder_refinement import retry
            rescued = retry(self, joint_names, rows, spheres, valid, checker._env_obbs_names[0],
                            sizes, poses, enabled, {name for _, name, _ in contacts})
            if rescued:
                self._litearm_cylinder_rows_rescued = getattr(self, '_litearm_cylinder_rows_rescued', 0) + rescued
            failures = {int(i): dict(kind='native_world_or_self_collision',
                                    obstacle_attribution='not_available')
                        for i in np.flatnonzero(~valid)}
            # Recheck non-exempt links against temporarily excluded obstacles.
            for i, name, touched in contacts:
                active = ~np.isin(links, list(touched))
                if not active.any():
                    continue
                indices = np.flatnonzero(valid)
                # Bound temporary memory while preserving every sphere/sample.
                for start in range(0, len(indices), 256):
                    batch = indices[start:start+256]
                    values = spheres[batch][:, active]
                    depth = obstacle_sphere_penetrations(values, poses[i], sizes[i])
                    overlaps = (depth > 0) & (values[..., 3] > 0)
                    for local in np.flatnonzero(overlaps.any(axis=1)):
                        failures[int(batch[local])] = dict(
                            kind='initial_obstacle_other_link_collision', obstacle=name,
                            link_indices=sorted(set(links[active][overlaps[local]].tolist())))
                    valid[batch] &= ~overlaps.any(axis=1)
        finally:
            self.set_obstacle_states(previous)
        for name, hits in rail_hits.items():
            for index in np.flatnonzero(valid & hits):
                failures[int(index)] = dict(kind='placement_rail_payload_obb_collision', obstacle=name)
            valid &= ~hits
        self.last_initial_contact_exemptions = [dict(obstacle=name, link_indices=sorted(touched))
                                               for _, name, touched in contacts]
        self.last_loaded_state_failures = failures
        return valid

    def plan_contact_escape_interpolated(self, joint_names, joint_positions,
                                        target_position, target_quaternion,
                                        target_name, contact_link_names=None, **kwargs):
        with self._motion_gen_lock:
            rows = self.plan_contact_escape_batch(joint_names, joint_positions, [target_position],
                target_quaternion, target_name=target_name, **kwargs)
            plan, self.last_contact_escape_report = rows[0]
            return plan

    def plan_contact_escape_batch(self, joint_names, joint_positions, target_positions,
                                 target_quaternion, target_name=None, minimum_duration_s=1.,
                                 maximum_joint_speed_rad_s=1.5, interpolation_dt=.02,
                                 sample_spacing_m=.005):
        from isaaclab_pipeline.cartesian_batch import piper_line_proposals
        from isaaclab_pipeline.curobo_planner import PlannedTrajectory
        if not len(target_positions):
            return []
        with self._motion_gen_lock:
            origin, attitude = self.tcp_pose(joint_names, joint_positions)
            proposals = piper_line_proposals(joint_positions, origin, attitude, target_positions,
                target_quaternion, joint_names, self.joint_limits, minimum_duration_s,
                maximum_joint_speed_rad_s, interpolation_dt, sample_spacing_m)
            paths = [p['positions'] for p in proposals if p is not None]
            proofs = iter(self._loaded_path_proofs(joint_names, paths))
            results = []
            for proposal in proposals:
                proof = next(proofs) if proposal is not None else dict(passed=False,
                    initial_contacts=[], exit_history_check=False,
                    policy='initial_contact_pairs_without_exit_gate')
                passed = proof['passed']
                status = ('LITEARM_CARTESIAN_FULL_WORLD_CLEAR' if passed else
                          'CARTESIAN_LINE:IK_FAIL' if proposal is None else 'CARTESIAN_LINE:STATE_COLLISION')
                plan = PlannedTrajectory(passed, status, tuple(joint_names))
                if passed:
                    plan.positions = proposal['positions']
                    plan.velocities = np.gradient(plan.positions, interpolation_dt, axis=0)
                    plan.selected_goal = plan.positions[-1]
                    plan.interpolation_dt = float(interpolation_dt)
                results.append((plan, dict(proof, reason=None if passed else status)))
            return results

    def check_attached_transfer(self, joint_names, positions, target_name, contact_link_names=None):
        with self._motion_gen_lock:
            payload = getattr(self, '_attached_payload_box', None)
            if payload is None or payload['name'] != target_name:
                return dict(passed=False, reason='missing_actual_attached_payload')
            rows = np.asarray(positions, dtype=float)
            if rows.ndim != 2 or rows.shape[1] != len(joint_names) or not len(rows) or not np.isfinite(rows).all():
                raise ValueError('Expected a nonempty finite joint path')
            return self._loaded_path_proofs(joint_names, [rows])[0]

    def check_attached_transfer_batch(self, joint_names, paths, target_name, first_valid_only=False):
        if not paths:
            return []
        with self._motion_gen_lock:
            payload = getattr(self, '_attached_payload_box', None)
            if payload is None or payload['name'] != target_name:
                return [dict(passed=False, reason='missing_actual_attached_payload') for _ in paths]
            rows = [np.asarray(path, dtype=float) for path in paths]
            if any(p.ndim != 2 or p.shape[1] != len(joint_names) or not len(p) or not np.isfinite(p).all() for p in rows):
                raise ValueError('Expected nonempty finite joint paths')
            if not first_valid_only:
                return self._loaded_path_proofs(joint_names, rows)
            if os.environ.get('LITEARM_LAZY_LOADED_CHECKS', '0') != '1':
                reports = self._loaded_path_proofs(joint_names, rows)
                end = next((i + 1 for i, r in enumerate(reports) if r['passed']), len(reports))
                return reports[:end]
            results = []
            offset = 0
            while offset < len(rows):
                # Try the preferred path first, then retain batching on failure.
                end = 1 if offset == 0 else offset + 4
                for result in self._loaded_path_proofs(joint_names, rows[offset:end]):
                    results.append(result)
                    if result['passed']:
                        return results
                offset = end
            return results
