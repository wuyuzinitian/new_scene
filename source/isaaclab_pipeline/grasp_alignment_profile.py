"""Validate effective shared scheduling, independently of tool physics."""
import os
from .piper_task_runtime import (PIPER_RUNTIME_ARGUMENT_DEFAULTS,apply_piper_runtime_arguments,
    PIPER_PLANNING_ARGUMENT_DEFAULTS)


SOURCE_HANDOFF_ENV={
    'GRASP_RACE_NEXT_PLAN':'1',
    'GRASP_LOADED_RELEASE_FORECAST':'1',
    'GRASP_RETAIN_PENDING_LOADED_HINT':'1',
    'GRASP_PROGRESSIVE_RELEASE_COLLISION':'1',
    'GRASP_SOURCE_HANDOFF_OBSERVATION':'1',
    'GRASP_PARALLEL_OPENING':'1',
    'GRASP_ACTUAL_DIRECT_DEPARTURE':'0',
    'GRASP_OPEN_VALIDATION_OVERLAP':'0',
    'GRASP_PRESTART_NEXT_LOADED_HINT':'0',
}


def apply_handoff_profile(args,report,environ=None):
    """One effective source policy, instead of hidden environment ablations."""
    environment=os.environ if environ is None else environ
    mode=getattr(args,'piper_profile','source')
    supplied={name:environment[name] for name in SOURCE_HANDOFF_ENV if name in environment}
    mismatch={name:dict(expected=SOURCE_HANDOFF_ENV[name],actual=value)
        for name,value in supplied.items() if value!=SOURCE_HANDOFF_ENV[name]}
    if mode=='source' and mismatch:
        raise ValueError('Source handoff profile mismatch: '+str(mismatch)+
            '. Remove overrides or use --piper-profile experiment for explicit ablations.')
    if mode=='source':
        for name,value in SOURCE_HANDOFF_ENV.items():environment.setdefault(name,value)
    report['handoff_policy']=dict(expected=SOURCE_HANDOFF_ENV.copy(),
        effective={name:environment.get(name) for name in SOURCE_HANDOFF_ENV},
        source_policy_matches=mode=='source' and not mismatch,
        scope='Scheduling/tool handoff policy, not a zero-wait or hardware certification')
    return report


def resolve_alignment_profile(args):
    for name,value in PIPER_PLANNING_ARGUMENT_DEFAULTS.items():
        if not hasattr(args,name):setattr(args,name,value)
    apply_piper_runtime_arguments(args)
    expected=dict(PIPER_PLANNING_ARGUMENT_DEFAULTS)
    expected.update({name:value for name,value in PIPER_RUNTIME_ARGUMENT_DEFAULTS.items()
        if name not in ('max_picks','max_cycles','dynamics_timing')})
    # Match the source's effective post-parse dynamics mode, not store_true's
    # unprocessed False default. Actual Piper acceleration remains5rad/s2.
    expected['dynamics_timing']=True
    expected.update(planning_backend='piper',jaw_release_search='fixed',
        disable_next_pick_planning=False,
        grasp_insertion_mode='original',grasp_ranking='learned')
    actual={name:getattr(args,name,value) for name,value in expected.items()}
    differences={name:dict(expected=value,actual=actual[name])
        for name,value in expected.items() if actual[name]!=value}
    mode=getattr(args,'piper_profile','source')
    if mode not in ('source','experiment'):raise ValueError('Unknown Piper profile')
    report=dict(profile=mode,source_strategy_matches=not differences,
        expected_shared_arguments=expected,effective_shared_arguments=actual,
        differences=differences,
        scope='Shared scheduling/execution configuration only, not physical task or latency acceptance',
        tool_specific_arguments={name:getattr(args,name,None) for name in (
            'grasp_capture_policy','jaw_pregrasp_mode','gripper_controller','gripper_force_model','max_grasp_width',
            'parcel_reposition','parcel_edge_access','parcel_edge_push')})
    from .grasp_demo_limits import demo_metadata
    report['simulation_joint_position_override'] = demo_metadata()
    if mode=='source' and differences:
        detail=', '.join(f'{name}={row["actual"]!r} (source {row["expected"]!r})'
            for name,row in differences.items())
        raise ValueError('Piper source profile mismatch: '+detail+
            '. Remove these overrides; use --piper-profile experiment only for explicit ablations.')
    return report
