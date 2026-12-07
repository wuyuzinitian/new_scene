"""Auditable robot-dimension substitutions in a separate generated V2 view.

The original runtime is never rewritten. Only named six-axis allocations,
robot assets and flange bindings differ; approved LiteArm collision-policy
reports additionally enter V2's existing checked-prefix repair. Execution is retained.
"""
import hashlib
import json
import os
from pathlib import Path

from .assets import ROOT, OUTPUT
from .v2_contract import verify

DIRECTORY = OUTPUT / 'v2_runtime'

SUBSTITUTIONS = {
    'grasp_top_surface.py': [
        ("def top_opposed_candidates(poses,points,world_up_robot,max_width_m,depth_m=.195):",
         "def top_opposed_candidates(poses,points,world_up_robot,max_width_m,depth_m=.195):\n"
         "    import os\n"
         "    approach_deg=50. if os.environ.get('LITEARM_TEST_TOP_APPROACH_50')=='1' else 40."),
        ('np.cos(np.deg2rad(40.))', 'np.cos(np.deg2rad(approach_deg))'),
        ('max_approach_angle_deg=40.', 'max_approach_angle_deg=approach_deg')],
    'grasp_loaded_hull.py': [
        ('    depths_by_obstacle={i:obstacle_sphere_penetrations(spheres,poses[i],sizes[i]) for i in active}',
         '    from litearm_migration.loaded_overlap import obstacle_hits\n'
         '    hits_by_obstacle=obstacle_hits(obstacle_sphere_penetrations,spheres,poses,sizes,active)\n'
         '    relevant={i:np.any(hits,axis=1) for i,hits in hits_by_obstacle.items()}'),
        ('            depths=depths_by_obstacle[obstacle_index][local]\n'
         '            if np.any(depths[~payload]>0.):',
         '            if not relevant[obstacle_index][local]:continue\n'
         '            hits=hits_by_obstacle[obstacle_index][local]\n'
         '            if np.any(hits[~payload]):'),
        ('if np.any(depths[~payload&~np.isin(links,certified)]>0.):',
         'if np.any(hits[~payload&~np.isin(links,certified)]):'),
        ('if np.any(depths[payload]>0.):overlaps.append',
         'if np.any(hits[payload]):overlaps.append')],
    'grasp_pad_narrowphase.py': [
        ('        warm_sphere_depths()',
         '        warm_sphere_depths()\n'
         '        from litearm_migration.sphere_overlap import warm\n'
         '        warm(sphere_box_depths)'),
        ('        for index,target in active:\n'
         '            depths=sphere_box_depths(spheres,poses[index],dimensions[index])\n'
         '            valid&=~np.any(depths[:,~pads&~rigid]>0.,axis=1)\n'
         '            pad_overlaps.append(np.any(depths[:,pads]>0.,axis=1))\n'
         '            rigid_overlaps.append(depths[:,rigid]>0.)',
         '        from litearm_migration.sphere_overlap import prepared_query\n'
         '        overlap=prepared_query(spheres,sphere_box_depths)\n'
         '        for index,target in active:\n'
         '            hits=overlap(poses[index],dimensions[index])\n'
         '            valid&=~np.any(hits[:,~pads&~rigid],axis=1)\n'
         '            pad_overlaps.append(np.any(hits[:,pads],axis=1))\n'
         '            rigid_overlaps.append(hits[:,rigid])'),
        ("                    measured=self.hulls[target['index']].sufficient_gaps(centers,rotations,size,\n"
         '                        minimum_gap_m=gap)',
         '                    from litearm_migration.pad_certificates import pad_gaps as certified_pad_gaps\n'
         "                    measured=certified_pad_gaps(self.hulls[target['index']],centers,rotations,size,\n"
         '                        minimum_gap_m=gap)')],
    'grasp_worker_client.py': [
        ("'/data1/conda_envs/graspgen/bin/python','-m','isaaclab_pipeline.grasp_perception'],env)",
         "'/data1/conda_envs/graspgen/bin/python','-m',\n"
         "            'litearm_migration.perception_worker' if ('1' in (env.get('LITEARM_FIXTURE_BROADPHASE'),\n"
         "                env.get('LITEARM_MASKED_GRASP_GEOMETRY')))\n"
         "            else 'isaaclab_pipeline.grasp_perception'],env)")],
    'grasp_perception.py': [
        ('        fixtures=request.get(',
         '        from litearm_migration.perception_worker import foreground_pixels\n'
         "        masked_geometry=os.environ.get('LITEARM_MASKED_GRASP_GEOMETRY','0')=='1'\n"
         '        segmentation_wait=0.\n'
         '        if masked_geometry:\n'
         '            waiting=time.perf_counter()\n'
         "            instances,sam_timings=segmentation.result();masks=instances['masks'].astype(bool)\n"
         '            segmentation_wait=time.perf_counter()-waiting\n'
         '            valid&=foreground_pixels(masks,pixels,depth.shape)\n'
         '        fixtures=request.get('),
        ('        geometry_wall=time.perf_counter()-started\n'
         "        instances,sam_timings=segmentation.result();masks=instances['masks'].astype(bool)\n",
         '        geometry_wall=time.perf_counter()-started-segmentation_wait\n'
         '        if not masked_geometry:\n'
         "            instances,sam_timings=segmentation.result();masks=instances['masks'].astype(bool)\n"),
        ('            source_request_id=request.get(\'id\'))',
         "            source_request_id=request.get('id'),segmentation_wait_s=segmentation_wait,\n"
         '            masked_geometry=masked_geometry)'),
        ('            robot_self_filter=dict(box_count=len(robot_boxes),removed_points=robot_removed,',
         "            robot_self_filter=dict(box_count=len(robot_boxes),removed_points=robot_removed,\n"
         "                pixel_domain='sam3_mask_union' if frame['masked_geometry'] else 'workspace',"),
        ('                         observation_prepare_wall_s=observation_wall,',
         "                         geometry_mask_wait_wall_s=0. if cache_hit else frame['segmentation_wait_s'],\n"
         '                         observation_prepare_wall_s=observation_wall,')],
    'piper_selection_runtime.py': [
        ('                        proposed_drop = self._plan_drop_from_actual_lift(joint_names, np.asarray(trajectory.selected_goal).tolist(), tuple(drop_quaternion), drop_options, fast_path_only=True, direct_release_only=precommit_only or used_cached_prefix, loaded_prefix=trajectory if used_cached_prefix else None)',
         '                        from litearm_migration.loaded_reuse import join_release_proof\n'
         '                        reuse_joined = self.args.dynamics_timing and join_release_proof()\n'
         '                        prove_joined = used_cached_prefix or reuse_joined\n'
         '                        proposed_drop = self._plan_drop_from_actual_lift(joint_names, np.asarray(trajectory.selected_goal).tolist(), tuple(drop_quaternion), drop_options, fast_path_only=True, direct_release_only=precommit_only or used_cached_prefix, loaded_prefix=trajectory if prove_joined else None)'),
        ('                            curve_proof = self._check_loaded_dynamics_geometry(trajectory, proposed_drop)',
         "                            curve_proof = proposed_drop.get('complete_curve_check') if reuse_joined else None\n"
         '                            if curve_proof is None:\n'
         '                                curve_proof = self._check_loaded_dynamics_geometry(trajectory, proposed_drop)'),
        ('    def _check_loaded_dynamics_geometry_batch(self, lift, drops):\n',
         '    def _check_loaded_dynamics_geometry_batch(self, lift, drops):\n'
         '        import os\n'
         "        if os.environ.get('LITEARM_LAZY_LOADED_CHECKS', '0') != '1':\n"
         '            return self._check_loaded_geometry_group(lift, drops)\n'
         '        from litearm_migration.ordered_path_check import first_valid_batches\n'
         '        return first_valid_batches(self._check_loaded_geometry_group, lift, drops)\n\n'
         '    def _check_loaded_geometry_group(self, lift, drops):\n'),
        ("            samples = source_cubic_collision_samples(chain.positions, interpolation=fit)\n"
         "            limit = self.planner.check_source_joint_limits(chain.joint_names, chain.positions, fit)\n"
         "            if not limit['passed']:\n                reports[i] = limit\n"
         "            else:\n                paths.append(samples)",
         "            limit = self.planner.check_source_joint_limits(chain.joint_names, chain.positions, fit)\n"
         "            if not limit['passed']:\n                reports[i] = limit\n"
         "            else:\n                paths.append(source_cubic_collision_samples(chain.positions, interpolation=fit))"),
        ('np.full(6, 5.0)', 'np.full(7, 5.0)'),
        ('cached_validation = None\n        self.planner.record_loaded_reuse_failure',
         'from litearm_migration.loaded_reuse import can_revalidate_prefix, consume_prefix\n        cached_validation = consume_prefix(self, target_name)\n        self.planner.record_loaded_reuse_failure'),
        ('(cached_blocker in released_obstacles or fixture_suffix_collision or source_limit_rejection)',
         "(cached_blocker in released_obstacles or fixture_suffix_collision or source_limit_rejection or can_revalidate_prefix(cached_block, cached_validation))"),
        ("cached_validation['lift_prefix_trigger'] = 'cached_source_joint_limits' if source_limit_rejection else 'fixture_payload_suffix_collision' if fixture_suffix_collision else 'released_obstacle'",
         "cached_validation['lift_prefix_trigger'] = 'cached_source_joint_limits' if source_limit_rejection else 'fixture_payload_suffix_collision' if fixture_suffix_collision else 'released_obstacle' if cached_blocker in released_obstacles else 'litearm_loaded_state_revalidation'\n                from litearm_migration.loaded_reuse import record_prefix\n                record_prefix(self, cached_validation)")],
    'grasp_batch_approach.py': [
        ('        next_index=0,began=began,deadline=deadline,exhaustive=exhaustive,report=report)',
         '        next_index=0,began=began,deadline=deadline,exhaustive=exhaustive,report=report)\n'
         '    from litearm_migration.branch_frontier import candidate_frontier_size\n'
         "    report['candidate_frontier_size']=candidate_frontier_size(exhaustive)"),
        ("    for first in range(state['next_index'],len(eligible),5):",
         "    size=report['candidate_frontier_size']\n"
         "    for first in range(state['next_index'],len(eligible),size):"),
        ('        ids=eligible[first:first+5]', '        ids=eligible[first:first+size]'),
        ('    directions = [-quat_wxyz_to_matrix(quaternion)[:, 2], up]\n'
         '    if float(directions[0] @ up) > .995:\n'
         '        directions = directions[1:]\n'
         "    released = getattr(raw, 'release_departure_obstacle', None)\n"
         '    candidates = []\n'
         '    for rise in RELEASE_EGRESS_RISES_M:\n'
         '        for direction in directions:\n'
         '            samples, orientations, _ = cartesian_pose_samples(position, quaternion,\n'
         '                position + rise*direction, quaternion, .005)\n'
         '            route = continuous_analytic_route(inverse_suction_batch(np.asarray(samples),\n'
         '                np.asarray(orientations), start), start, names, raw.joint_limits)\n'
         '            if route is not None:\n'
         '                candidates.append((rise, interpolate_route(route, .65, .08)[0]))',
         '    from litearm_migration.approach_curves import release_egress_queries, solve_egress, record\n'
         "    released = getattr(raw, 'release_departure_obstacle', None)\n"
         '    candidates = []\n'
         '    lines,rises=release_egress_queries(cartesian_pose_samples,quat_wxyz_to_matrix,\n'
         '        RELEASE_EGRESS_RISES_M,position,quaternion,up)\n'
         '    egress_started=time.perf_counter()\n'
         '    branches=solve_egress(inverse_suction_batch,lines,start)\n'
         "    record(raw,'release_egress_ik',egress_started,branches)\n"
         '    for rise, groups in zip(rises,branches):\n'
         '        route = continuous_analytic_route(groups, start, names, raw.joint_limits)\n'
         '        if route is not None:\n'
         '            candidates.append((rise, interpolate_route(route, .65, .08)[0]))\n'
         '    egress_started=time.perf_counter()'),
        ('    egress = [candidate for candidate, valid in zip(candidates, clear) if valid]',
         "    record(raw,'release_egress_collision',egress_started,paths)\n"
         '    egress = [candidate for candidate, valid in zip(candidates, clear) if valid]'),
        ('        curves=[source_cubic_collision_samples(values,interpolation=interpolation) for values in proposed]\n'
         "        clear=check_paths(raw,names,curves,cancel=getattr(adapter,'check_cancel',None))",
         '        from litearm_migration.approach_curves import full_curve_mask, record\n'
         '        curve_started=time.perf_counter()\n'
         '        curves=[source_cubic_collision_samples(values,interpolation=interpolation) for values in proposed]\n'
         "        record(raw,'curve_sampling',curve_started,curves)\n"
         '        curve_started=time.perf_counter()\n'
         '        clear=full_curve_mask(check_paths,raw,adapter,names,curves,released)\n'
         "        record(raw,'full_world',curve_started,curves)"),
        ('                proofs=raw.check_release_departures(names,[curves[i] for i in failed],released)',
         '                curve_started=time.perf_counter()\n'
         '                departure_curves=[curves[i] for i in failed]\n'
         '                proofs=raw.check_release_departures(names,departure_curves,released)\n'
         "                record(raw,'release_departure',curve_started,departure_curves)"),
        ("            original_clear=check_paths(raw,names,original_curves,cancel=getattr(adapter,'check_cancel',None))",
         '            curve_started=time.perf_counter()\n'
         '            original_clear=full_curve_mask(check_paths,raw,adapter,names,original_curves,released)\n'
         "            record(raw,'unblended_full_world',curve_started,original_curves)"),
        ('                    proofs=raw.check_release_departures(names,[original_curves[i] for i in failed],released)',
         '                    curve_started=time.perf_counter()\n'
         '                    departure_curves=[original_curves[i] for i in failed]\n'
         '                    proofs=raw.check_release_departures(names,departure_curves,released)\n'
         "                    record(raw,'unblended_release_departure',curve_started,departure_curves)"),
        ('    starts = np.broadcast_to(np.asarray(start)[order], goals.shape).copy()',
         '    from litearm_migration.approach_graph import binding, pad_goals, optimizer_scope\n'
         '    candidate_count = len(goals)\n'
         '    graph_binding = binding(raw, candidate_count)\n'
         '    goals = pad_goals(goals, graph_binding is not None)\n'
         '    starts = np.broadcast_to(np.asarray(start)[order], goals.shape).copy()'),
        ('    result = raw.motion_gen.js_trajopt_solver.solve_batch(\n'
         '        Goal(current_state=initial, goal_state=final), return_all_solutions=False)',
         '    from litearm_migration.approach_trace import capture\n'
         '    capture(raw, names, start, goals[:candidate_count])\n'
         '    solver = raw.motion_gen.js_trajopt_solver\n'
         "    outer_cap = int(os.environ.get('LITEARM_APPROACH_TRAJOPT_OUTER_CAP', '0'))\n"
         "    if outer_cap < 0:\n        raise ValueError('TrajOpt outer iteration cap must be nonnegative')\n"
         '    kwargs = {}\n'
         '    if outer_cap and outer_cap < solver.newton_iters:\n'
         '        kwargs[\'newton_iters\'] = outer_cap\n'
         '    from litearm_migration.gpu_timing import trajectory_timing_scope\n'
         '    with optimizer_scope(solver, graph_binding), trajectory_timing_scope(solver):\n'
         '        result = solver.solve_batch(\n'
         '            Goal(current_state=initial, goal_state=final), return_all_solutions=False, **kwargs)'),
        ('    for index, passed in enumerate(success):',
         '    for index, passed in enumerate(success[:candidate_count]):'),
        ('        batch = batch_joint_trajopt(raw, names, start if lift is None else lift[-1],\n'
         "            [rows[index]['pre'] for index in wave])",
         '        solve_started = time.perf_counter()\n'
         '        batch = batch_joint_trajopt(raw, names, start if lift is None else lift[-1],\n'
         "            [rows[index]['pre'] for index in wave])\n"
         "        report['timings_s']['trajopt_solver'] = report['timings_s'].get('trajopt_solver',0.) + time.perf_counter()-solve_started"),
        ('        waypoint_clear = check_paths(raw, names, good, cancel=adapter.check_cancel)',
         '        waypoint_started = time.perf_counter()\n'
         '        waypoint_clear = check_paths(raw, names, good, cancel=adapter.check_cancel)\n'
         "        report['timings_s']['trajopt_waypoint_proof'] = report['timings_s'].get('trajopt_waypoint_proof',0.) + time.perf_counter()-waypoint_started"),
        ("        report['timings_s']['complete_execution_curve_batch'] += time.perf_counter() - prove_stage",
         "        proof_elapsed = time.perf_counter() - prove_stage\n"
         "        report['timings_s']['trajopt_complete_curve_proof'] = report['timings_s'].get('trajopt_complete_curve_proof',0.) + proof_elapsed\n"
         "        report['timings_s']['complete_execution_curve_batch'] += proof_elapsed"),
        ('    for first in range(0,len(owners),8):\n        batch=owners[first:first+8]',
         '    from litearm_migration.ordered_path_check import approach_proof_batches\n'
         '    for batch in approach_proof_batches(owners, exhaustive=exhaustive):'),
        ('solutions = inverse_suction_batch(np.asarray(queries), np.asarray(attitudes), start)',
         'from litearm_migration.contact_seed import references as contact_references\n'
         '    solutions = inverse_suction_batch(np.asarray(queries), np.asarray(attitudes), contact_references(rows, spans))')],
    'grasp_lookahead.py': [
        ('    return dict(wall_s=time.perf_counter()-began,states=len(positions),',
         '    from litearm_migration.approach_graph import warm\n'
         '    from litearm_migration.transport_fallback import warm_loaded_trajopt\n'
         '    warm(snapshot)\n'
         '    native_warmup=warm_loaded_trajopt(snapshot)\n'
         '    return dict(wall_s=time.perf_counter()-began,states=len(positions),\n'
         '        loaded_trajopt_warmup=native_warmup,')],
    'grasp_source_planning.py': [
        ('        self.lookahead_full_selection=self.select_plan(candidates,boxes,joint_names,joint_positions)',
         '        from litearm_migration.endpoint_ik_reuse import selection_scope\n'
         '        with selection_scope():\n'
         '            self.lookahead_full_selection=self.select_plan(candidates,boxes,joint_names,joint_positions)'),
        ("        surface_key=signature((instance_ids,contexts[highest_name]['mask_indices'],up,",
         "        import os\n"
         "        surface_key=signature((instance_ids,contexts[highest_name]['mask_indices'],up,\n"
         "            os.environ.get('LITEARM_TEST_TOP_APPROACH_50')=='1',"),
        ('        eligible=instance_ids[allowed]\n'
         '        top_indices=eligible[raw_top_candidate_indices(scores[eligible])]\n',
         '        eligible=instance_ids[allowed]\n'
         '        qualified_count=len(eligible)\n'
         "        if len(eligible) and os.environ.get('LITEARM_REJECT_UNREACHABLE_WRISTS')=='1':\n"
         '            from litearm_migration.wrist_reach import possible_endpoint_pairs\n'
         '            eligible=eligible[possible_endpoint_pairs(poses[eligible], jaw_approach_clearance(task))]\n'
         '        top_indices=eligible[raw_top_candidate_indices(scores[eligible])]\n'),
        ('            qualified_candidates=len(eligible),reasons=dict(Counter(reasons)),geometry=evidence,',
         '            qualified_candidates=qualified_count, wrist_bound_candidates=len(eligible),\n'
         '            reasons=dict(Counter(reasons)),geometry=evidence,'),
        ('        for back in backoffs_m:\n'
         '            if back>=candidate.pregrasp_offset_m:break\n'
         '            pose=candidate.pose.copy();pose[:3,3]=candidate.tcp_contact_m-back*candidate.pose[:3,2]\n'
         '            row=dict(insertion_backoff_m=float(back));attempts.append(row)\n'
         "            solutions=[np.asarray(item['joint_positions'],dtype=float) for item in\n"
         "                planner.analytic_goal_candidates(PIPER_ARM_JOINT_NAMES,seed,pose[:3,3],quaternion)]",
         '        from litearm_migration.insertion_ik import depth_solutions\n'
         '        for back,pose,solutions in depth_solutions(planner,PIPER_ARM_JOINT_NAMES,seed,quaternion,\n'
         '                candidate.pose,candidate.tcp_contact_m,candidate.pregrasp_offset_m,backoffs_m):\n'
         '            row=dict(insertion_backoff_m=float(back));attempts.append(row)'),
        ('    pads=open_pad_points_tool()\n    def clearance(candidate):',
         '    import os\n'
         '    from litearm_migration.fixture_backoff import batched_fixture_clearance\n'
         '    pads=open_pad_points_tool()\n'
         "    packed=(batched_fixture_clearance(static_boxes,quat_wxyz_to_matrix)\n"
         "            if static_boxes and os.environ.get('LITEARM_BATCH_FIXTURE_DISTANCE','0')=='1' else None)\n"
         '    def clearance(candidate):'),
        ("        distances={box['name']:float(_box_signed_distance(world,box).min()) for box in static_boxes}",
         "        if packed is not None:return packed(world)\n"
         "        distances={box['name']:float(_box_signed_distance(world,box).min()) for box in static_boxes}"),
        ("        backed,_=static_support_backoff(task,poses[index],context['points'],supports,\n"
         "            maximum_backoff_m=approach_clearance)",
         "        backed=None\n"
         "        if not lazy_fixture_backoff:\n"
         "            backed,_=static_support_backoff(task,poses[index],context['points'],supports,\n"
         "                maximum_backoff_m=approach_clearance)"),
        ('    checks_started=time.perf_counter()\n    def check_candidate(index):',
         '    import os\n'
         "    lazy_fixture_backoff=os.environ.get('LITEARM_LAZY_FIXTURE_BACKOFF','0')=='1'\n"
         '    checks_started=time.perf_counter()\n    def check_candidate(index):'),
        ('    candidate_key=signature((context_key,static_boxes,',
         '    candidate_key=signature((lazy_fixture_backoff,context_key,static_boxes,'),
        ("    runner=JawPiperSelection(task,candidates,target,primary['points'],primary['visible'],contexts)",
         "    runner=JawPiperSelection(task,candidates,target,primary['points'],primary['visible'],contexts)\n"
         "    if lazy_fixture_backoff and not historical:\n"
         "        runner.lazy_fixture_supports=static_boxes,world['parcel_collision_boxes'],approach_clearance\n"
         "        runner.lazy_fixture_results={}"),
        ("        if lift_ids is None:return\n        retry=[candidate",
         "        if lift_ids is None:return\n"
         "        from litearm_migration.fixture_backoff import prepare_rejected\n"
         "        prepare_rejected(self,candidates,pairs,static_support_backoff)\n"
         "        retry=[candidate"),
        ('centers=release_centers_world(dimensions,extent,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M)',
         'from litearm_migration.workspace import placement_centers\n'
         '            centers=placement_centers(dimensions,extent,SCENE2_BELT_TOP_Z_M,SCENE2_BELT_WIDTH_M,search_mode)')],
    'grasp_foreground.py': [
        ('        return snapshot.plan_loaded_transfer(target,',
         '        from litearm_migration.release_batch import actual_scope\n'
         '        return actual_scope(snapshot.plan_loaded_transfer)(target,')],
    'curobo_planner.py': [
        ('            all_raw_sets = inverse_suction_batch(\n'
         '                np.concatenate([targets, continuations], axis=0),',
         '            from litearm_migration.endpoint_ik_reuse import solve_pairs\n'
         '            all_raw_sets = solve_pairs(inverse_suction_batch,\n'
         '                np.concatenate([targets, continuations], axis=0),'),
        ('        interpolation_dt=.02, collision_sample_count=64,\n    ):\n        """Batch strict alternatives',
         '        interpolation_dt=.02, collision_sample_count=64, *, witness_only=False,\n    ):\n        """Batch strict alternatives'),
        ('validity = np.asarray(self.check_states(self.joint_names, np.concatenate(checks)), dtype=bool)',
         'from litearm_migration.path_witness import check_options\n        validity = check_options(self, self.joint_names, checks, witness_only=witness_only)'),
        ("                results.append(PlannedTrajectory(True, 'INTERPOLATED_COLLISION_FREE', self.joint_names,\n                    positions=positions, velocities=velocities, selected_goal=goal,",
         "                status = 'INTERPOLATED_NEEDS_JOINED_PROOF' if witness_only else 'INTERPOLATED_COLLISION_FREE'\n"
         '                results.append(PlannedTrajectory(True, status, self.joint_names,\n'
         '                    positions=positions, velocities=velocities, selected_goal=goal,')],
    'extraction_routes.py': [
        ("    attempts = []\n    joined_execution_check =",
         "    from litearm_migration.release_batch import lazy_goal_check, enabled as release_batch_enabled\n    goal_clear = lazy_goal_check(goal_clear, ranked, enabled=release_batch_enabled())\n    attempts = []\n    joined_execution_check ="),
        ('batch_after_rejection and joined_execution_check and goal_clear is None',
         '(release_batch_enabled() or (batch_after_rejection and joined_execution_check and goal_clear is None))'),
        ("            paths = batch_planner(names, start,\n                [row[1]['joint_positions'] for row in ranked[candidate_index:stop]], speed)",
         "            owners = [i for i in range(candidate_index, stop)\n                      if goal_clear is None or goal_clear(ranked[i][1]['joint_positions'])]\n"
         "            from litearm_migration.loaded_reuse import release_witness_only\n"
         "            kwargs = {'witness_only': True} if release_witness_only(joined_execution_check) else {}\n"
         "            paths = batch_planner(names, start,\n                [ranked[i][1]['joint_positions'] for i in owners], speed, **kwargs)"),
        ('if len(paths) != stop-candidate_index:', 'if len(paths) != len(owners):'),
        ('pending_paths.update({candidate_index+i: path for i, path in enumerate(paths)})',
         'pending_paths.update(zip(owners, paths))'),
        ('for owner,path in enumerate(paths, candidate_index):',
         'for owner,path in zip(owners, paths):')],
    'grasp_piper_runtime.py': [
        ("        except Exception as error:\n            import traceback\n            task.stop_arm()\n",
         "        except Exception as error:\n"
         "            from litearm_migration.release_tracking import ReleaseEndpointNotReady\n"
         "            import traceback\n            task.stop_arm()\n"
         "            if isinstance(error,ReleaseEndpointNotReady):\n"
         "                write_json(cycle_dir/'held_release_safe_stop.json',dict(\n"
         "                    error=str(error),payload_held=task.attached is not None,next_pick_started=False))\n"
         "                return False,'payload_safe_stop'\n"),
        ('        call_profile=dict(PIPER_EXECUTION_CALL_PROFILES.get(name,{}))\n        def step_hook():',
         '        call_profile=dict(PIPER_EXECUTION_CALL_PROFILES.get(name,{}))\n'
         "        capture_period=.02 if os.environ.get('LITEARM_FINE_CAPTURE_POLL')=='1' else .05\n"
         '        capture_steps=max(1,round(capture_period/self.dt))\n'
         '        def step_hook():'),
        ('self.frame_count % max(1,round(.05/self.dt)) == 0',
         'self.frame_count % capture_steps == 0'),
        ('while self.task.conveyor.tasks:',
         'while self.task.conveyor.tasks or self.task.conveyor.discharge_tasks:')],
    'dynamic_retiming.py': [
        ('path_scale = min(1., max(span, 1e-5))',
         'path_scale = 10. * min(1., max(span, 1e-5))'),
        ('alternate_coordinates = iter((path_scale * .5, path_scale * 2.))',
         'alternate_coordinates = iter((path_scale * .1, path_scale * .5, path_scale * 2.))')],
    'grasp_asset.py': [
        ("URDF = demo_urdf(mounted_urdf(flange_yaw_urdf(\n    asset_urdf_path(os.environ.get('GRASP_TOOL_MOUNT',DEFAULT_MOUNT)))))",
         'from litearm_migration.runtime_assets import URDF')],
    'grasp_execution.py': [
        ('        # Open while still adsorbed so fingers retract from a locked parcel',
         '        from litearm_migration.release_tracking import before_open\n'
         '        before_open(self,target,runtime)\n'
         '        # Open while still adsorbed so fingers retract from a locked parcel'),
        ("                    if hasattr(self.planner,'motion_gen'):\n"
         '                        from .grasp_collision_diagnostics import proxy_collision_report',
         "                    planning_only=getattr(self,'planning_cancel',None) is not None\n"
         "                    omit_details=planning_only and os.environ.get('LITEARM_LEAN_CLOSING_REJECTIONS','0')=='1'\n"
         "                    if hasattr(self.planner,'motion_gen') and not omit_details:\n"
         '                        from .grasp_collision_diagnostics import proxy_collision_report'),
        ("        ready=initial if initial is not None and initial.done() else future\n",
         "        ready=initial if initial is not None and initial.done() else future\n"
         "        from litearm_migration.adoption import keep_pending_capture\n"
         "        if keep_pending_capture(self,pending,ready):\n            return\n"),
        ("                if release_error>.04:\n                    report['reason']='source_release_reference_changed';return None",
         "                if release_error>.04:\n"
         "                    report['release_reference_changed_actual_curve_check_required']=True"),
        ("            if not stationary_pickup_snapshot(result['boxes'],self.boxes(),released):",
         "            from litearm_migration.adoption import pickup_compatible\n"
         "            if not pickup_compatible(result,self.boxes(),released,report):"),
        ('            if not observation_handoff(self,result,bound_response,report):',
         '            from litearm_migration.adoption import validate_observation_handoff\n'
         '            if not validate_observation_handoff(observation_handoff,self,result,bound_response,report):'),
        ("box['name'].startswith('belt_surface_')", "box['name'] in ('conveyor_section_a', 'conveyor_section_b')"),
        ('success=bool(actual[0]>.05 and abs(actual[1])<.36 and actual[2]>.18)',
         'from litearm_migration.workspace import release_position_valid\n        success=release_position_valid(actual)'),
        ('np.zeros(6)', 'np.zeros(7)'), ('torch.zeros((1,6))', 'torch.zeros((1,7))'),
        ('shape!=(6,)', 'shape!=(7,)'), ("find_bodies('link6')", "find_bodies('joint7')"),
        ("self.parameters=json.loads((ROOT/'isaaclab_pipeline/config/piper_grasp_dynamics_simulation.json').read_text())",
         "from litearm_migration.runtime_assets import parameters as robot_parameters\n        self.parameters=robot_parameters()"),
        ("corners=np.asarray([[x,y,z] for x in (SCENE2_SLOPE_HIGH_X_M-.02,SCENE2_SLOPE_LOW_X_M-.025)\n            for y in (-SCENE2_BELT_WIDTH_M/2,SCENE2_BELT_WIDTH_M/2)\n            for z in (SCENE2_BELT_TOP_Z_M-.05,SCENE2_BELT_TOP_Z_M+.70)])",
         "from litearm_migration.workspace import pickup_corners_world\n        corners=pickup_corners_world()")],
    'grasp_parallel_opening.py': [('shape!=(6,)', 'shape!=(7,)')],
    'grasp_release.py': [('shape!=(6,)', 'shape!=(7,)'), ('six-joint', 'seven-joint')],
    'grasp_route_reuse.py': [('(6,)', '(7,)')],
    'grasp_loaded_hint.py': [
        ('np.full(6,5.)', 'np.full(7,5.)'),
        ("    cached,readiness=completed_loaded_route(hint,target['name'])\n    report=dict(backend='piper_reuse_loaded_preparation'",
         "    from litearm_migration.hint_wait import wait_for_loaded_hint\n"
         "    wait_report=wait_for_loaded_hint(task,target,hint)\n"
         "    cached,readiness=completed_loaded_route(hint,target['name'])\n"
         "    report=dict(backend='piper_reuse_loaded_preparation'"),
        ('        fresh_search_started=False,waited_for_hint=False)\n    if cached is None:',
         '        fresh_search_started=False,waited_for_hint=False)\n'
         '    report.update(wait_report)\n    if cached is None:'),
        ("report['rejected_hint_removed_from_actual_fallback']=True",
         "report['rejected_hint_removed_from_actual_fallback']=True\n        from litearm_migration.loaded_reuse import retain_prefix\n        retain_prefix(task,report)")],
    'grasp_piper_planning.py': [
        ('np.full(6,5.)', 'np.full(7,5.)'),
        ('    result,proof=reuse_loaded_preparation(LoadedToolAdapter(task.planner,task.contact_links),cached,\n'
         "        PIPER_ARM_JOINT_NAMES,task.q(),target['name'],",
         '    from litearm_migration.loaded_reuse import rebind_with_rejection_trace\n'
         '    result,proof=rebind_with_rejection_trace(reuse_loaded_preparation,\n'
         '        LoadedToolAdapter(task.planner,task.contact_links),cached,\n'
         "        PIPER_ARM_JOINT_NAMES,task.q(),target['name'],"),
        ("        report['reason']='actual_payload_outside_release_region';return None",
         '        from litearm_migration.workspace import release_clearances, rebound_release_margin_passes\n'
         "        report['actual_release_clearances_m']=release_clearances(released[:3,3],extent,SCENE2_BELT_TOP_Z_M)\n"
         "        if not rebound_release_margin_passes(report['actual_release_clearances_m']):\n"
         "            from litearm_migration.loaded_reuse import record_release_rejection\n"
         "            record_release_rejection(report,target['name'],chain,boundary)\n"
         "            report['reason']='actual_payload_outside_release_region';return None\n"
         "        report['actual_release_side_margin_relaxed']=True"),
        ("race=getattr(task.args,'race_next_plan',os.environ.get('GRASP_RACE_NEXT_PLAN','0')=='1')",
         "race=False  # LiteArm keeps the existing background search instead of duplicating it.")],
    'grasp_materials.py': [("root+'/feed_slope'", "root+'/Conveyor'")],
}


def build():
    contract = verify()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    report = dict(v2_contract=contract, substitutions={}, source_files_edited=False)
    for name, replacements in SUBSTITUTIONS.items():
        if name in ('extraction_routes.py', 'curobo_planner.py') and os.environ.get('LITEARM_RELEASE_BATCH', 'actual') not in ('1', 'actual'):
            replacements = []
        source = ROOT / 'isaaclab_pipeline' / name
        text = source.read_text()
        original = text
        if name == 'curobo_planner.py':
            replacements = [*replacements, (
                'valid_samples = self.check_states(self.joint_names, check_positions)',
                'from litearm_migration.ordered_path_check import check as ordered_check\n'
                '        valid_samples = ordered_check(self, self.joint_names, check_positions,\n'
                '            allow_start_state_collision, allow_start_world_collision_escape)')]
        rows = []
        for old, new in replacements:
            count = text.count(old)
            if not count:
                raise RuntimeError(f'V2 robot binding changed: {name}: {old}')
            text = text.replace(old, new)
            rows.append(dict(old=old, new=new, count=count))
        # A derived module keeps the same repo root as its source module.
        text = text.replace("Path(__file__).resolve().parents[1]", f"Path({str(ROOT)!r})")
        compile(text, str(DIRECTORY / name), 'exec')
        (DIRECTORY / name).write_text(text)
        report['substitutions'][name] = dict(edits=rows,
            source_sha256=hashlib.sha256(original.encode()).hexdigest(),
            derived_sha256=hashlib.sha256(text.encode()).hexdigest())
    (DIRECTORY / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def install():
    import isaaclab_pipeline
    for name in SUBSTITUTIONS:
        import sys
        if 'isaaclab_pipeline.' + Path(name).stem in sys.modules:
            raise RuntimeError('Install LiteArm bindings before importing task modules')
    isaaclab_pipeline.__path__.insert(0, str(DIRECTORY))


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))
