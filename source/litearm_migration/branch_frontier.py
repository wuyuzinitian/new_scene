"""Try the continuity-ranked IK branch first; retain the full checked fallback."""
import copy
import os


def candidate_frontier_size(exhaustive):
    if exhaustive:
        return 5
    size = int(os.environ.get('LITEARM_APPROACH_FRONTIER_SIZE', '5'))
    if not 1 <= size <= 5:
        raise ValueError('LiteArm approach frontier size must be between 1 and 5')
    return size


def prepare(function, adapter, names, start, pre_positions, quaternions, contacts,
            records, contact_obstacles, deadline=None):
    args = getattr(getattr(adapter, 'batch_context', None), 'args', None)
    exhaustive = (getattr(args, 'strict_predicted_grip_preflight', False)
                  or getattr(args, 'check_empty_closing_sweep', False))
    arguments = (adapter, names, start, pre_positions, quaternions, contacts)
    if exhaustive or not any(len(row.get('pair_candidates', [])) > 1 for row in records):
        return function(*arguments, records, contact_obstacles, deadline)
    first = copy.deepcopy(records)
    for row in first:
        row['pair_candidates'] = row.get('pair_candidates', [])[:1]
    result, report = function(*arguments, first, contact_obstacles, deadline)
    report['litearm_ranked_branch_frontier'] = True
    report['all_ik_branches_retained_for_fallback'] = True
    if any(row.get('success') for row in result):
        report['full_branch_fallback_required'] = False
        return result, report
    fallback, full = function(*arguments, copy.deepcopy(records), contact_obstacles, deadline)
    full['first_branch_wave'] = report
    full['litearm_ranked_branch_frontier'] = True
    full['all_ik_branches_retained_for_fallback'] = True
    full['full_branch_fallback_required'] = True
    for name, duration in report.get('timings_s', {}).items():
        full['timings_s'][name] = full['timings_s'].get(name, 0.) + duration
    for name in ('numeric_ik_calls', 'trajopt_batch_calls'):
        full[name] = full.get(name, 0) + report.get(name, 0)
    return fallback, full


def install():
    from isaaclab_pipeline import grasp_batch_approach as source
    if getattr(source, '_litearm_branch_frontier_installed', False):
        return
    original = source._prepare_package_chunk

    def wrapped(*args, **kwargs):
        raw = args[0].planner if args else kwargs['adapter'].planner
        previous = getattr(raw, '_litearm_curve_profile', None)
        raw._litearm_curve_profile = profile = []
        try:
            result, report = prepare(original, *args, **kwargs)
            report['complete_curve_checks'] = profile
            return result, report
        finally:
            raw._litearm_curve_profile = previous

    source._prepare_package_chunk = wrapped
    source._litearm_branch_frontier_installed = True
