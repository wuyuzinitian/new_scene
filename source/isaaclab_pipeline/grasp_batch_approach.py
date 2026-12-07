"""Stage every grasp's analytic approach before a single GPU trajopt batch."""
import copy
import math
import os
import time
from types import SimpleNamespace

import numpy as np

from .cartesian_batch import cartesian_pose_samples
from .curobo_planner import PlannedTrajectory, continuous_analytic_route


def pose_key(start, position, quaternion):
    # Keys are private to one frozen package selection, never reused next frame.
    return tuple(np.round(np.concatenate([start, position, quaternion]), 9))


def joint_key(start, goal):
    return tuple(np.round(np.concatenate([start, goal]), 9))


def interpolate_route(route, speed, minimum_duration, dt=.02):
    route = np.asarray(route, dtype=float)
    travel = float(np.max(np.sum(abs(np.diff(route, axis=0)), axis=0)))
    duration = max(minimum_duration, 1.875 * travel / speed)
    samples = max(2, int(math.ceil(duration / dt)) + 1)
    t = np.linspace(0., 1., samples)
    phase = t**3 * (10. - 15.*t + 6.*t*t)
    positions = np.column_stack([np.interp(phase, np.linspace(0., 1., len(route)), column)
        for column in route.T])
    return positions, np.gradient(positions, dt, axis=0)


def check_paths(planner, names, paths, *, sample_limit=None,cancel=None,progressive=None):
    from .grasp_collision_cache import state_checker
    check_states=state_checker(planner,names)
    if progressive is None:
        progressive=os.environ.get('GRASP_PROGRESSIVE_COLLISION','1')=='1'
    result = np.zeros(len(paths), dtype=bool)
    owners, states = [], []
    for index, path in enumerate(paths):
        if path is None:
            continue
        if sample_limit is not None:
            path = path[np.unique(np.linspace(0, len(path)-1,
                min(len(path), sample_limit), dtype=int))]
        owners.extend([index]*len(path))
        states.extend(path)
        result[index] = True
    if states:
        states=np.asarray(states)
        owners=np.asarray(owners)
        if progressive and len(states)>512:
            # A rejected path needs no further proof. Survivors must still
            # cover EVERY original sample; the sparse pass never accepts one.
            spans=np.flatnonzero(np.r_[True,owners[1:]!=owners[:-1],True])
            starts=spans[:-1]
            shared_start=(len(starts)>1 and
                np.array_equal(states[starts],np.broadcast_to(states[0],states[starts].shape)))
            if shared_start:
                if cancel is not None:cancel()
                valid=np.asarray(check_states(states[:1]),dtype=bool)
                if valid.shape!=(1,):
                    raise RuntimeError('Incomplete batch approach collision result')
                if not valid[0]:
                    result[np.unique(owners)]=False
                    return result
            screen=np.concatenate([first+np.unique(np.linspace(0,last-first-1,
                min(16,last-first),dtype=int)) for first,last in zip(spans[:-1],spans[1:])])
            remaining=np.ones(len(states),dtype=bool);remaining[screen]=False
            if shared_start:
                screen=screen[~np.isin(screen,starts)]
            def check(indices):
                for first in range(0,len(indices),512):
                    if cancel is not None:cancel()
                    batch=indices[first:first+512]
                    batch=batch[result[owners[batch]]]
                    if not len(batch):continue
                    valid=np.asarray(check_states(states[batch]),dtype=bool)
                    if valid.shape!=(len(batch),):
                        raise RuntimeError('Incomplete batch approach collision result')
                    result[np.unique(owners[batch[~valid]])]=False
            check(screen)
            check(np.flatnonzero(remaining & result[owners]))
            return result
        parts=[]
        for first in range(0,len(states),512):
            if cancel is not None:cancel()
            parts.extend(check_states(states[first:first+512]))
        validity = np.asarray(parts,dtype=bool)
        if len(validity) != len(states):
            raise RuntimeError('Incomplete batch approach collision result')
        result[np.unique(owners[~validity])] = False
    return result


def batch_joint_trajopt(raw, names, start, goals):
    """Fixed analytic joint goals; no repeated numerical IK or retry loop."""
    from curobo.rollout.rollout_base import Goal
    from curobo.types.state import JointState

    order = [names.index(name) for name in raw.joint_names]
    goals = np.ascontiguousarray(np.asarray(goals, dtype=float)[:, order])
    starts = np.broadcast_to(np.asarray(start)[order], goals.shape).copy()
    initial = JointState.from_position(raw.tensor_args.to_device(starts), joint_names=list(raw.joint_names))
    final = JointState.from_position(raw.tensor_args.to_device(goals), joint_names=list(raw.joint_names))
    result = raw.motion_gen.js_trajopt_solver.solve_batch(
        Goal(current_state=initial, goal_state=final), return_all_solutions=False)
    success = result.success.detach().cpu().numpy().reshape(-1)
    if len(success) != len(goals):
        raise RuntimeError('Incomplete GPU trajopt batch')
    # A single-goal batch comes back without its batch axis.
    paths = result.interpolated_solution.position.detach().cpu().numpy().reshape(
        len(goals), -1, goals.shape[1]).copy()
    velocities = result.interpolated_solution.velocity.detach().cpu().numpy().reshape(
        len(goals), -1, goals.shape[1]).copy()
    last = result.path_buffer_last_tstep
    last = [int(value) for value in (last if isinstance(last, (list, tuple)) else [last])]
    if len(last) != len(goals):
        raise RuntimeError('Incomplete GPU trajopt batch')
    output = []
    for index, passed in enumerate(success):
        count = int(last[index])
        output.append(PlannedTrajectory(bool(passed),
            'BATCH_ANALYTIC_GOAL_TRAJOPT_SUCCESS' if passed else 'BATCH_ANALYTIC_GOAL_TRAJOPT_FAIL',
            tuple(raw.joint_names), positions=paths[index, :count].copy() if passed else None,
            velocities=velocities[index, :count].copy() if passed else None,
            selected_goal=goals[index].copy(), interpolation_dt=.02))
    return output


def prove_complete_approaches(raw,adapter,names,plans,contact_paths):
    from .dynamics_client import source_cubic_collision_samples
    from .motion_profiles import blend_joint_path_through_waypoint
    interpolation=getattr(getattr(adapter.batch_context,'args',None),'piper_dynamics_interpolation','natural')
    owners=list(plans)
    released=getattr(raw,'release_departure_obstacle',None)
    args=getattr(adapter.batch_context,'args',None)
    exhaustive=bool(getattr(args,'strict_predicted_grip_preflight',False) or
        getattr(args,'check_empty_closing_sweep',False))
    result={};checked=0;rejected=0
    for first in range(0,len(owners),8):
        batch=owners[first:first+8]
        sources=[np.vstack([plans[index].positions,contact_paths[index][1:]]) for index in batch]
        proposed=[values.copy() for values in sources];blends={}
        if os.environ.get('GRASP_BLEND_APPROACH','1')=='1':
            for local,index in enumerate(batch):
                boundary=len(plans[index].positions)-1
                left=min(12,boundary);right=min(12,len(sources[local])-boundary-3)
                if min(left,right)<2:continue
                try:
                    values,window=blend_joint_path_through_waypoint(sources[local],boundary,
                        half_window=left,right_window=right,tangent_scale=1.)
                except ValueError:continue
                egress_boundary=getattr(plans[index],'egress_boundary',None)
                egress_window=None
                if egress_boundary is not None:
                    lo=min(8,egress_boundary);hi=min(12,boundary-egress_boundary-2)
                    if min(lo,hi)>=2:
                        try:
                            values,egress_window=blend_joint_path_through_waypoint(values,egress_boundary,
                                half_window=lo,right_window=hi,tangent_scale=1.)
                        except ValueError:pass
                limits=getattr(raw,'check_source_joint_limits',None)
                if callable(limits) and not limits(names,values,interpolation)['passed']:continue
                proposed[local]=values
                blends[local]=dict(boundary=boundary,window=list(window),
                    egress_boundary=egress_boundary,egress_window=egress_window,
                    grasp_endpoint_preserved=True,complete_curve_validation_required=True)
        curves=[source_cubic_collision_samples(values,interpolation=interpolation) for values in proposed]
        clear=check_paths(raw,names,curves,cancel=getattr(adapter,'check_cancel',None))
        if released is not None:
            failed=np.flatnonzero(~clear)
            if len(failed):
                proofs=raw.check_release_departures(names,[curves[i] for i in failed],released)
                if len(proofs)!=len(failed):raise RuntimeError('Incomplete complete-curve departure batch')
                for index,proof in zip(failed,proofs):clear[index]=bool(proof['passed'])
        failed_blends=[i for i in blends if not clear[i]]
        if failed_blends:
            original_curves=[source_cubic_collision_samples(sources[i],interpolation=interpolation)
                for i in failed_blends]
            original_clear=check_paths(raw,names,original_curves,cancel=getattr(adapter,'check_cancel',None))
            if released is not None:
                failed=np.flatnonzero(~original_clear)
                if len(failed):
                    proofs=raw.check_release_departures(names,[original_curves[i] for i in failed],released)
                    if len(proofs)!=len(failed):raise RuntimeError('Incomplete original-curve departure batch')
                    for i,proof in zip(failed,proofs):original_clear[i]=bool(proof['passed'])
            for local,valid in zip(failed_blends,original_clear):
                clear[local]=valid;proposed[local]=sources[local];blends[local]['accepted']=False
        for local,index in enumerate(batch):
            if not clear[local] or local not in blends:continue
            accepted=local not in failed_blends
            blends[local]['accepted']=accepted
            plan=copy.copy(plans[index]);plan.corner_blend=blends[local]
            if accepted:
                boundary=blends[local]['boundary']
                plan.positions=proposed[local][:boundary+1].copy()
                plan.velocities=np.gradient(plan.positions,plan.interpolation_dt,axis=0)
                contact_paths[index]=proposed[local][boundary:].copy()
            plans[index]=plan
        checked+=len(batch);rejected+=int((~clear).sum())
        result.update({owner:plans[owner] for owner,valid in zip(batch,clear) if valid})
        if result and not exhaustive:break
    return result,checked,rejected


def _contact_clear_branch_groups(rows, contact_clear):
    """Preserve continuity rank: first branch index per candidate stays first."""
    groups = {}
    for index in np.flatnonzero(contact_clear):
        groups.setdefault(rows[index]['candidate'], []).append(int(index))
    return [groups[candidate] for candidate in sorted(groups)]


def actual_departure_shortcut(task,approach,contact,report):
    """Replace a forecast detour only after checking the actual unloaded world."""
    metric=getattr(task.planner,'trajectory_tcp_path_geometry',None)
    if (os.environ.get('GRASP_ACTUAL_DIRECT_DEPARTURE','1')!='1' or
            getattr(task,'released_departure_target',None) is None or not callable(metric)):
        return None
    began=time.perf_counter()
    rows,velocities=interpolate_route([task.q(),approach.positions[-1]],5.,1.1)
    proposal=PlannedTrajectory(True,'ACTUAL_DIRECT_RELEASE_DEPARTURE',tuple(approach.joint_names),
        rows,velocities,np.asarray(approach.positions[-1]).copy(),interpolation_dt=.02)
    old=metric(approach)['path_length_m'];new=metric(proposal)['path_length_m']
    report.update(attempted=True,old_tcp_path_m=old,proposed_tcp_path_m=new,
        grasp_pose_unchanged=True)
    if old is None or new is None or new>=old-1e-6:
        report.update(accepted=False,reason='no_shorter_cartesian_departure',wall_s=time.perf_counter()-began)
        return None
    from .grasp_runtime_signals import raise_pending_interrupt
    adapter=SimpleNamespace(batch_context=SimpleNamespace(args=task.args),check_cancel=raise_pending_interrupt)
    contacts=[np.asarray(contact.positions).copy()]
    found,_,_=prove_complete_approaches(task.planner,adapter,proposal.joint_names,{0:proposal},contacts)
    if not found:
        report.update(accepted=False,reason='actual_complete_curve_collision',wall_s=time.perf_counter()-began)
        return None
    chosen=found[0]
    limits=task.planner.check_source_joint_limits(chosen.joint_names,
        np.vstack([chosen.positions,contacts[0][1:]]),'natural')
    length=metric(chosen)['path_length_m']
    if not limits['passed'] or length is None or length>=old-1e-6:
        report.update(accepted=False,reason='joint_limits_or_no_final_path_gain',
            wall_s=time.perf_counter()-began)
        return None
    tail=copy.copy(contact);tail.positions=contacts[0]
    tail.velocities=np.gradient(tail.positions,tail.interpolation_dt,axis=0)
    for plan in (chosen,tail):
        for field in ('prepared_dynamics','prepared_approach_timing','prepared_transport_timing','command_start_reference'):
            if hasattr(plan,field):setattr(plan,field,None)
    report.update(accepted=True,final_tcp_path_m=length,complete_curve_collision_checked=True,
        timing_must_be_recomputed=True,wall_s=time.perf_counter()-began)
    return chosen,tail


def _trajopt_waves(groups, plans, rows):
    """Batch independent analytic branches, without sharing mutable GPU solvers."""
    pending = [group for group in groups
        if not any(rows[index]['candidate'] == rows[group[0]]['candidate'] for index in plans)]
    if not pending:
        return []
    ordered=[group[0] for group in pending]+[index for group in pending for index in group[1:]]
    return [ordered[first:first+32] for first in range(0,len(ordered),32)]


RELEASE_EGRESS_RISES_M = (.04, .08, .12)


def release_egress_paths(adapter, names, start):
    """Piper's checked release retreat: open jaws straddle the just-released
    parcel, so a next-pick path first backs out along the tool approach axis
    (fingers stay parallel to the gripped faces of a leaning parcel) or rises
    along world up before turning. A start already touching that parcel uses
    the same monotonic contact-exit proof as every other departure."""
    from .geometry import quat_wxyz_to_matrix
    from .piper_analytic_ik import inverse_suction_batch

    raw = adapter.planner
    task = getattr(getattr(adapter, 'batch_context', None), 'task', None)
    cache = getattr(adapter, 'release_egress_cache', None)
    if (getattr(adapter, 'release_egress_obstacle', None) is None or cache is None
            or not callable(getattr(task, 'frame', None))):
        return []
    key = tuple(np.round(start, 9))
    if key in cache:
        return cache[key]
    up = task.frame()[:3, :3].T @ np.array([0., 0., 1.])
    position, quaternion = (np.asarray(value, dtype=float) for value in raw.tcp_pose(names, start))
    directions = [-quat_wxyz_to_matrix(quaternion)[:, 2], up]
    if float(directions[0] @ up) > .995:
        directions = directions[1:]
    released = getattr(raw, 'release_departure_obstacle', None)
    candidates = []
    for rise in RELEASE_EGRESS_RISES_M:
        for direction in directions:
            samples, orientations, _ = cartesian_pose_samples(position, quaternion,
                position + rise*direction, quaternion, .005)
            route = continuous_analytic_route(inverse_suction_batch(np.asarray(samples),
                np.asarray(orientations), start), start, names, raw.joint_limits)
            if route is not None:
                candidates.append((rise, interpolate_route(route, .65, .08)[0]))
    paths = [path for _, path in candidates]
    if released is None:
        clear = check_paths(raw, names, paths, cancel=getattr(adapter, 'check_cancel', None))
    else:
        clear = [bool(proof['passed']) for proof in
            raw.check_release_departures(names, paths, released)] if paths else []
    egress = [candidate for candidate, valid in zip(candidates, clear) if valid]
    cache[key] = egress
    return egress


def package_budget_s(adapter):
    """Piper select_plan's soft per-package budget: min(3 s, total search budget)."""
    args = getattr(adapter.batch_context, 'args', None)
    return min(3., float(getattr(args, 'suction_plan_total_timeout', 3.)))


def egress_priority_tails(groups,egress):
    """The prefix already has an exit proof; rank tails without recontacting it.

    These are priority samples only. Full joined cubics still require proof.
    """
    tails=[]
    for options in groups:
        if len(options)!=len(egress):raise ValueError('Unpaired release-egress variants')
        for (_,path),(_,prefix) in zip(options,egress):
            tails.append(path[len(prefix)-1:])
    return tails


def _prepare_package_chunk(adapter, names, start, pre_positions, quaternions, contacts, records,
                    contact_obstacles, deadline=None):
    """Contact-clear first; prove the joined cubic before any trajopt batch."""
    from .piper_analytic_ik import inverse_suction_batch
    from curobo.types.state import JointState

    raw = adapter.planner
    began = time.perf_counter()
    args = getattr(adapter.batch_context, 'args', None)
    exhaustive = bool(getattr(args, 'strict_predicted_grip_preflight', False) or
        getattr(args, 'check_empty_closing_sweep', False))
    report = dict(schedule='joined_curve_then_progressive_trajopt', input_candidates=len(records),
        numeric_ik_calls=0, trajopt_batch_calls=0, timings_s={})
    rows = []
    for candidate, record in enumerate(records):
        for branch, pair in enumerate(record.get('pair_candidates', [])):
            rows.append(dict(candidate=candidate, branch=branch, pair=pair,
                pre=np.asarray(pair['joint_positions'], dtype=float)))
    if not rows:
        report['timings_s']['total'] = time.perf_counter()-began
        return records, report
    names = tuple(names)
    start = np.asarray(start, dtype=float)
    stage = time.perf_counter()
    order = [names.index(name) for name in raw.joint_names]
    state = JointState.from_position(raw.tensor_args.to_device(
        np.asarray([row['pre'][order] for row in rows])), joint_names=list(raw.joint_names))
    fk = raw.motion_gen.compute_kinematics(state)
    positions = fk.ee_pose.position.detach().cpu().numpy()
    rotations = fk.ee_pose.quaternion.detach().cpu().numpy()
    queries, attitudes, spans = [], [], []
    for row, position, quaternion in zip(rows, positions, rotations):
        index = row['candidate']
        samples, orientations, _ = cartesian_pose_samples(position, quaternion,
            contacts[index], quaternions[index], .005)
        spans.append((len(queries), len(queries)+len(samples)))
        queries.extend(samples)
        attitudes.extend(orientations)
    solutions = inverse_suction_batch(np.asarray(queries), np.asarray(attitudes), start)
    report['timings_s']['contact_batch_analytic_ik'] = time.perf_counter()-stage
    stage = time.perf_counter()
    direct_first=os.environ.get('GRASP_DIRECT_DEPARTURE_FIRST','1')=='1' and not exhaustive
    egress = [] if direct_first else release_egress_paths(adapter, names, start)
    report['direct_departure_first']=direct_first
    report['release_egress_rises_m'] = [rise for rise, _ in egress]
    contact_paths, pre_paths, variants = [], [], []
    for row, (first, last) in zip(rows, spans):
        route = continuous_analytic_route(solutions[first:last], row['pre'], names, raw.joint_limits)
        row['contact_velocity'] = None
        path = None
        if route is not None:
            path, row['contact_velocity'] = interpolate_route(route, .65, .08)
        contact_paths.append(path)
        pre, velocity = interpolate_route([start, row['pre']], 5., 1.1)
        pre_paths.append(pre)
        row['pre_velocity'] = velocity
        options = [(0., pre)]
        for rise, lift in egress:
            tail, _ = interpolate_route([lift[-1], row['pre']], 5., 1.1)
            options.append((rise, np.vstack([lift, tail[1:]])))
        variants.append(options)
    report['timings_s']['route_generation'] = time.perf_counter()-stage
    stage = time.perf_counter()
    # Use the same contact exclusions as the established selection runtime.
    checker = raw.motion_gen.world_collision
    flags = checker._cube_tensor_list[2][0].detach().cpu().numpy().copy()
    previous = [(name, bool(flags[i])) for i, name in enumerate(checker._env_obbs_names[0])
        if name in contact_obstacles]
    adapter.set_obstacle_states([(name, False) for name in contact_obstacles])
    try:
        contact_clear = check_paths(raw, names, contact_paths,cancel=adapter.check_cancel)
    finally:
        raw.set_obstacle_states(previous)
    report['timings_s']['contact_batch_collision'] = time.perf_counter()-stage
    stage = time.perf_counter()
    # Sparse pregrasp is only a cheap priority filter. It previously hard-gated
    # joined-curve proof and dropped false-negative branches that were later
    # lost again in trajopt; keep those branches eligible for joined proof.
    eligible_paths = [path if valid else None for path, valid in zip(pre_paths, contact_clear)]
    pre_clear = check_paths(raw, names, eligible_paths, sample_limit=24, cancel=adapter.check_cancel)
    if egress:
        # Direct departure first; else the lowest checked rise that clears.
        pending = [index for index, path in enumerate(eligible_paths)
            if path is not None and not pre_clear[index]]
        lifted = [variants[index][1:] for index in pending]
        clear = check_paths(raw, names, egress_priority_tails(lifted,egress),
            sample_limit=24, cancel=adapter.check_cancel)
        offset = 0
        for index, options in zip(pending, lifted):
            passed = [k for k in range(len(options)) if clear[offset+k]]
            selected=passed[0] if passed else len(options)-1
            rise, path = options[selected]
            offset += len(options)
            pre_paths[index] = path
            rows[index]['pre_velocity'] = np.gradient(path, .02, axis=0)
            rows[index]['release_egress_rise_m'] = rise
            rows[index]['egress_boundary']=len(egress[selected][1])-1
            pre_clear[index] = bool(passed)
        report['release_egress_branches'] = sum('release_egress_rise_m' in rows[index] for index in pending)
    released = getattr(raw, 'release_departure_obstacle', None)
    if released is not None:
        departing = [index for index, path in enumerate(eligible_paths)
            if path is not None and not pre_clear[index]]
        if departing:
            proofs = raw.check_release_departures(names, [pre_paths[index] for index in departing], released)
            if len(proofs) != len(departing):
                raise RuntimeError('Incomplete release departure batch')
            for index, proof in zip(departing, proofs):
                if proof['passed']:
                    pre_clear[index] = True
            report['release_departure_branches'] = sum(bool(proof['passed']) for proof in proofs)
    report['timings_s']['pregrasp_batch_collision'] = time.perf_counter() - stage
    report['skipped_sparse_pregrasp_collision'] = False
    groups = _contact_clear_branch_groups(rows, contact_clear)
    preferred = [index for group in groups for index in group if pre_clear[index]]
    remainder = [index for group in groups for index in group if not pre_clear[index]]
    motion_keys={}
    if os.environ.get('GRASP_IK_BRANCH_RANKING','continuity')=='motion-bound':
        from .grasp_branch_ranking import motion_branch_key
        ranked_started=time.perf_counter()
        for index in np.flatnonzero(contact_clear):
            motion_keys[int(index)]=motion_branch_key(pre_paths[index],contact_paths[index],
                np.full(len(names),5.),np.full(len(names),5.))
        rank=lambda index:(rows[index]['candidate'],motion_keys[index],index)
        preferred.sort(key=rank);remainder.sort(key=rank)
        groups=[sorted(group,key=rank) for group in groups]
        report['branch_ranking']=dict(mode='motion-bound',raw_candidate_order_unchanged=True,
            ranking_wall_s=time.perf_counter()-ranked_started)
    provisional = {}
    for index in np.flatnonzero(contact_clear):
        row = rows[index]
        provisional[index] = PlannedTrajectory(True, 'BATCH_ANALYTIC_BRANCH_INTERPOLATED_COLLISION_FREE',
            names, pre_paths[index], row['pre_velocity'], row['pre'].copy(),
            [{'selected_candidate_index': 0}])
        if 'egress_boundary' in row:provisional[index].egress_boundary=row['egress_boundary']
    plans = {}
    checked = 0
    rejected = 0
    stage = time.perf_counter()
    # Preferred sparse survivors first; then every contact-clear false-negative.
    # The recorded next-plan frame needed a non-first remainder branch for
    # parcel_00, which trajopt alone did not recover.
    for wave in (preferred, remainder):
        if not wave:
            continue
        if plans and not exhaustive:
            break
        found, wave_checked, wave_rejected = prove_complete_approaches(
            raw, adapter, names, {index: provisional[index] for index in wave}, contact_paths)
        checked += wave_checked
        rejected += wave_rejected
        plans.update(found)
    report['direct_complete_candidates_before_egress']=len({rows[i]['candidate'] for i in plans})
    if direct_first and not plans:
        egress=release_egress_paths(adapter,names,start)
        report['release_egress_rises_m']=[rise for rise,_ in egress]
        if egress:
            candidates=list(np.flatnonzero(contact_clear));options=[]
            for index in candidates:
                variants=[]
                for rise,lift in egress:
                    tail,_=interpolate_route([lift[-1],rows[index]['pre']],5.,1.1)
                    variants.append((rise,np.vstack([lift,tail[1:]])))
                options.append(variants)
            sparse=check_paths(raw,names,egress_priority_tails(options,egress),
                sample_limit=24,cancel=adapter.check_cancel)
            offset=0;fallback={}
            for index,group in zip(candidates,options):
                passed=[i for i in range(len(group)) if sparse[offset+i]];offset+=len(group)
                selected=passed[0] if passed else len(group)-1
                rise,path=group[selected]
                rows[index]['release_egress_rise_m']=rise
                pre_paths[index]=path
                rows[index]['pre_velocity']=np.gradient(path,.02,axis=0)
                fallback[index]=PlannedTrajectory(True,'CHECKED_EGRESS_CANDIDATE',names,
                    path,rows[index]['pre_velocity'],rows[index]['pre'].copy(),
                    [{'selected_candidate_index':0}])
                fallback[index].egress_boundary=len(egress[selected][1])-1
            found,wave_checked,wave_rejected=prove_complete_approaches(
                raw,adapter,names,fallback,contact_paths)
            plans.update(found);checked+=wave_checked;rejected+=wave_rejected
            report['release_egress_branches']=len(candidates)
    report['timings_s']['complete_execution_curve_batch'] = time.perf_counter()-stage
    report['complete_curve_branches_checked'] = checked
    report['complete_curve_branches_rejected'] = rejected
    report['fast_complete_approach_candidates'] = len({rows[index]['candidate'] for index in plans})
    report['direct_clear_branches'] = int(pre_clear.sum())
    report['joined_clear_branches'] = report['fast_complete_approach_candidates']
    trajopt_waves = [] if (plans and not exhaustive) else _trajopt_waves(groups, plans, rows)
    pending = [index for wave in trajopt_waves for index in wave]
    report.update(analytic_branches=len(rows), contact_clear_branches=int(contact_clear.sum()),
        trajopt_candidates=len({rows[index]['candidate'] for index in pending}),
        trajopt_branches=len(pending), trajopt_wave_sizes=[len(wave) for wave in trajopt_waves])
    stage = time.perf_counter()
    trajopt_checked = 0
    trajopt_rejected = 0
    for wave in trajopt_waves:
        if plans and not exhaustive:
            break
        if not wave:
            continue
        if deadline is not None and not plans and time.perf_counter() >= deadline:
            report['package_planning_budget_exhausted'] = True
            break
        adapter.check_cancel()
        lift = egress[-1][1] if egress else None
        batch = batch_joint_trajopt(raw, names, start if lift is None else lift[-1],
            [rows[index]['pre'] for index in wave])
        if lift is not None:
            for plan in batch:
                if plan.success:
                    plan.positions = np.vstack([lift, plan.positions[1:]])
                    plan.velocities = np.gradient(plan.positions, .02, axis=0)
                    plan.egress_boundary=len(lift)-1
        report['trajopt_batch_calls'] += 1
        good = [plan.positions if plan.success else None for plan in batch]
        waypoint_clear = check_paths(raw, names, good, cancel=adapter.check_cancel)
        wave_plans = {}
        for index, plan, valid in zip(wave, batch, waypoint_clear):
            if plan.success and valid:
                plan.ik_candidates = [{'selected_candidate_index': 0}]
                wave_plans[index] = plan
        if not wave_plans:
            continue
        prove_stage = time.perf_counter()
        found, wave_checked, wave_rejected = prove_complete_approaches(
            raw, adapter, names, wave_plans, contact_paths)
        report['timings_s']['complete_execution_curve_batch'] += time.perf_counter() - prove_stage
        trajopt_checked += wave_checked
        trajopt_rejected += wave_rejected
        plans.update(found)
    report['timings_s']['trajopt_batch_and_proof'] = time.perf_counter()-stage
    report['complete_curve_branches_checked'] += trajopt_checked
    report['complete_curve_branches_rejected'] += trajopt_rejected
    output = copy.deepcopy(records)
    for candidate, record in enumerate(output):
        record['endpoint_success'] = record['success']
        choices = [index for index in plans if rows[index]['candidate'] == candidate]
        if not choices:
            record.update(success=False, batch_approach_status='NO_COMPLETE_BATCH_APPROACH')
            continue
        index = min(choices,key=lambda index:(motion_keys[index],index)) if motion_keys else min(choices)
        row, plan = rows[index], plans[index]
        pair = dict(row['pair'], contact_joint_positions=contact_paths[index][-1].tolist())
        record.update(pair)
        record.update(pair_candidates=[pair], batch_approach_status=plan.status)
        adapter.batch_joint_plans[joint_key(start, row['pre'])] = plan
        contact_status=('CHECKED_BLENDED_CONTACT_ENTRY' if getattr(plan,'corner_blend',{}).get('accepted')
            else 'BATCH_ANALYTIC_CARTESIAN_LINE_COLLISION_FREE')
        contact_plan = PlannedTrajectory(True, contact_status,
            names, contact_paths[index], np.gradient(contact_paths[index],.02,axis=0), contact_paths[index][-1].copy())
        adapter.batch_contact_plans[pose_key(row['pre'], contacts[candidate], quaternions[candidate])] = contact_plan
    report['complete_approach_candidates'] = sum(bool(row['success']) for row in output)
    report['timings_s']['total'] = time.perf_counter()-began
    return output, report


def prepare_package(adapter,names,start,pre_positions,quaternions,contacts,records,contact_obstacles):
    """Piper-style fast frontier: five reachable poses, then expand if needed."""
    began=time.perf_counter()
    output=copy.deepcopy(records)
    for row in output:
        row['endpoint_success']=row['success']
        row.update(success=False,batch_approach_status='NOT_CHECKED_AFTER_EARLIER_VALID_ROUTE')
    eligible=[index for index,row in enumerate(records) if row.get('pair_candidates')]
    report=dict(schedule='parallel_frontiers_first_complete_execution_curve',
        input_candidates=len(records),endpoint_feasible_candidates=len(eligible),
        candidate_frontier_size=5,attempted_candidates=0,numeric_ik_calls=0,
        trajopt_batch_calls=0,timings_s={},frontiers=[])
    args=getattr(adapter.batch_context,'args',None)
    exhaustive=bool(getattr(args,'strict_predicted_grip_preflight',False) or
        getattr(args,'check_empty_closing_sweep',False))
    budget=package_budget_s(adapter);deadline=began+budget
    report['package_planning_budget_s']=budget
    # Admission mutates returned records. Keep endpoints private so a later
    # frontier can reuse the original IK branches, not the rejected tool rows.
    state=dict(names=tuple(names),start=copy.deepcopy(start),
        pre_positions=copy.deepcopy(pre_positions),quaternions=copy.deepcopy(quaternions),
        contacts=copy.deepcopy(contacts),records=copy.deepcopy(records),
        contact_obstacles=tuple(contact_obstacles),output=output,eligible=eligible,
        next_index=0,began=began,deadline=deadline,exhaustive=exhaustive,report=report)
    object.__setattr__(adapter,'batch_approach_frontier',state)
    return resume_package(adapter)


def resume_package(adapter):
    """Continue one frozen endpoint batch under its original soft deadline."""
    state=adapter.batch_approach_frontier
    output=state['output'];report=state['report'];eligible=state['eligible']
    for first in range(state['next_index'],len(eligible),5):
        adapter.check_cancel()
        if first and time.perf_counter()>=state['deadline']:
            report['package_planning_budget_exhausted']=True
            break
        ids=eligible[first:first+5]
        rows,detail=_prepare_package_chunk(adapter,state['names'],state['start'],
            [state['pre_positions'][i] for i in ids],[state['quaternions'][i] for i in ids],
            [state['contacts'][i] for i in ids],[state['records'][i] for i in ids],
            state['contact_obstacles'],state['deadline'])
        state['next_index']=first+len(ids)
        if detail.get('package_planning_budget_exhausted'):
            report['package_planning_budget_exhausted']=True
        for index,row in zip(ids,rows):output[index]=row
        report['attempted_candidates']+=len(ids)
        report['trajopt_batch_calls']+=detail['trajopt_batch_calls']
        report['frontiers'].append(dict(candidate_indices=ids,**detail))
        for name,seconds in detail['timings_s'].items():
            if name!='total':report['timings_s'][name]=report['timings_s'].get(name,0.)+seconds
        if any(row['success'] for row in rows) and not state['exhaustive']:break
    report['complete_approach_candidates']=sum(bool(row['success']) for row in output)
    report['timings_s']['total']=time.perf_counter()-state['began']
    return output,report
