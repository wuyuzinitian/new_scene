"""Carry rejected measured-route prefixes, never rejected executable routes."""
import copy
import os


def join_release_proof():
    return os.environ.get('LITEARM_JOIN_LOADED_RELEASE_PROOF', '0') == '1'


def release_witness_only(joined_execution_check):
    return bool(joined_execution_check and
                os.environ.get('LITEARM_RELEASE_WITNESS_ONLY', '0') == '1')


def record_release_rejection(report, target, chain, boundary):
    if os.environ.get('LITEARM_REUSE_REJECTED_PREFIX', '0') != '1':
        return
    proof = report.get('actual_loaded_reuse') or {}
    if proof.get('accepted') is not True or not 0 < boundary < len(chain.positions):
        return
    # The binder checked the joined curve, not the independently fitted lift.
    # Only preserve geometry; the fallback validates the standalone prefix.
    proof['lift_prefix_proposal'] = dict(target=target, joint_names=list(chain.joint_names),
        positions_rad=chain.positions[:boundary+1].tolist(),
        interpolation_dt=float(chain.interpolation_dt), checked=False)
    proof['release_suffix_rejected'] = True


def retain_prefix(task, report):
    validation = report.get('actual_loaded_reuse') or {}
    prefix = validation.get('lift_prefix_proposal')
    collision = validation.get('collision_check') or {}
    task._litearm_rejected_prefix = None
    if (os.environ.get('LITEARM_REUSE_REJECTED_PREFIX', '0') == '1'
            and prefix and (collision.get('litearm_prefix_revalidation_required')
                            or validation.get('release_suffix_rejected'))):
        task._litearm_rejected_prefix = copy.deepcopy(validation)


def consume_prefix(runner, target):
    if (os.environ.get('LITEARM_REUSE_REJECTED_PREFIX', '0') != '1'
            or not hasattr(runner, 'actual_load_parameters')):
        return None
    task = getattr(runner, 'task', None)
    report = getattr(task, '_litearm_rejected_prefix', None)
    if task is not None:
        task._litearm_rejected_prefix = None
    if report and report.get('lift_prefix_proposal', {}).get('target') == target:
        return copy.deepcopy(report)
    return None


def can_revalidate_prefix(cached_block, cached_validation):
    return bool(cached_block.get('litearm_prefix_revalidation_required')
                or (cached_validation or {}).get('release_suffix_rejected'))


def rebind_with_rejection_trace(reuse, adapter, *args, **kwargs):
    planner = adapter.planner
    before = getattr(planner, '_litearm_cylinder_rows_rescued', 0)
    capture = os.environ.get('LITEARM_CAPTURE_LOADED_REJECTIONS') == '1'
    previous = getattr(planner, 'record_loaded_reuse_failure', False)
    if capture:
        planner.record_loaded_reuse_failure = True
    try:
        outcome = reuse(adapter, *args, **kwargs)
        rescued = getattr(planner, '_litearm_cylinder_rows_rescued', 0) - before
        if rescued:
            outcome[1]['physical_cylinder_rows_rescued'] = rescued
        return outcome
    finally:
        if capture:
            planner.record_loaded_reuse_failure = previous


def record_prefix(runner, report):
    from isaaclab_pipeline.grasp_runtime_io import write_json
    task = getattr(runner, 'task', None)
    if task is not None:
        write_json(task.cycle_dir / 'litearm_prefix_revalidation.json', dict(
            target=report.get('lift_prefix_proposal', {}).get('target'),
            check=report.get('lift_prefix_check'), rejected_route_reused=False,
            complete_delivery_still_required=True))
