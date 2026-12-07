"""Use actual cuRobo path optimization when a loaded joint chord is blocked."""
import functools
import os
import time

import numpy as np


def warm_loaded_trajopt(snapshot):
    if (os.environ.get('LITEARM_WARM_LOADED_TRAJOPT') != '1'
            or snapshot.cycle_dir.name != 'startup_loaded_route_geometry'):
        return None
    return warm_trajopt_solver(snapshot.planner, snapshot.q())


def warm_trajopt_solver(planner, q):
    names = tuple(planner.joint_names)
    start = np.asarray(q, dtype=float)
    goal = start.copy()
    center = float(np.mean(planner.joint_limits[names[-1]]))
    goal[-1] += .02 if goal[-1] <= center else -.02
    began = time.perf_counter()
    try:
        path = planner.plan_joint_positions(names, start, goal, max_attempts=1, timeout=2.)
    finally:
        planner.reset_seed()
    return dict(wall_s=time.perf_counter()-began, success=bool(path.success),
                status=str(path.status), execution_authorized=False)


def optimized_release(planner, names, start, options, target_name, maximum_efficiency,
                      collision_positions=None, complete_check=None, goal_clear=None,
                      interpolation='natural', **unused):
    from isaaclab_pipeline.extraction_routes import _direct_release_result
    from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
    records = planner.analytic_batch_goal_candidates(names, start,
        [option['release_position'] for option in options],
        [option['drop_quaternion_wxyz'] for option in options])
    ranked = [(option, candidate) for option, group in zip(options, records) for candidate in group]
    ranked.sort(key=lambda row: np.linalg.norm(np.asarray(row[1]['joint_positions'])-start))
    attempts = []

    def certify(path, option, backend, wall_s):
        report = dict(release_position=option['release_position'], status=path.status,
                      backend=backend, wall_s=wall_s)
        attempts.append(report)
        if not path.success:
            return None
        efficiency = planner.trajectory_tcp_path_efficiency(path)
        report['tcp_path_efficiency'] = efficiency
        if not np.isfinite(efficiency) or efficiency > maximum_efficiency:
            return None
        limit = planner.check_source_joint_limits(names, path.positions, interpolation)
        report['joint_limit_check'] = limit
        if not limit['passed']:
            return None
        samples = (collision_positions(path.positions) if collision_positions else
                   source_cubic_collision_samples(path.positions, interpolation=interpolation))
        proof = planner.check_attached_transfer(names, samples, target_name)
        report['complete_payload_check'] = proof
        if not proof['passed']:
            return None
        result = _direct_release_result(path, option, attempts, dict(accepted=True,
            mode='curobo_trajopt_after_blocked_joint_interpolation',
            tcp_path_efficiency=efficiency, complete_payload_check=proof))
        if complete_check is not None:
            joined = complete_check(result)
            report['complete_curve_check'] = joined
            if not joined['passed']:
                return None
            result['complete_curve_check'] = joined
        return result

    preferred = [(option, candidate['joint_positions']) for option, candidate in ranked[:4]]
    batch_trajopt = os.environ.get('LITEARM_BATCH_LOADED_TRAJOPT') == '1'
    if batch_trajopt:
        preferred = [(option, goal) for option, goal in preferred
                     if goal_clear is None or goal_clear(goal)]
        if preferred:
            from isaaclab_pipeline.grasp_batch_approach import batch_joint_trajopt
            raw = getattr(planner, 'planner', planner)
            began = time.perf_counter()
            with raw._motion_gen_lock:
                proposals = batch_joint_trajopt(raw, names, start, [goal for _, goal in preferred])
            elapsed = time.perf_counter() - began
            for (option, goal), path in zip(preferred, proposals, strict=True):
                if not path.success:
                    continue
                positions = np.asarray(path.positions)
                order = [tuple(path.joint_names).index(name) for name in names]
                if (len(positions) < 2 or not np.isfinite(positions).all()
                        or not np.allclose(positions[[0, -1]][:, order], [start, goal], atol=.001, rtol=0.)):
                    continue
                result = certify(path, option, 'curobo_batch_joint_trajopt', elapsed)
                if result is not None:
                    return result
    for option, goal in preferred:
        if not batch_trajopt and goal_clear is not None and not goal_clear(goal):
            continue
        began = time.perf_counter()
        path = planner.plan_joint_positions(names, start, goal, max_attempts=2, timeout=2.)
        result = certify(path, option, 'curobo_joint_trajopt', time.perf_counter() - began)
        if result is not None:
            return result
    return None


def install():
    from isaaclab_pipeline import extraction_routes as source
    if getattr(source.plan_direct_loaded_release, '_litearm_trajopt_fallback', False):
        return
    original = source.plan_direct_loaded_release

    @functools.wraps(original)
    def wrapped(planner, names, start, options, target_name, speed, maximum_efficiency, **kwargs):
        result = original(planner, names, start, options, target_name, speed,
                          maximum_efficiency, **kwargs)
        from .release_batch import enabled
        if result is not None or not options or not enabled():
            return result
        return optimized_release(planner, names, start, options, target_name,
                                 maximum_efficiency, **kwargs)

    wrapped._litearm_trajopt_fallback = True
    source.plan_direct_loaded_release = wrapped
