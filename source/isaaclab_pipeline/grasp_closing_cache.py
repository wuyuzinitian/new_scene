"""Reuse exact same-world jaw sweeps; changed geometry always misses."""
from collections import OrderedDict
import copy

import numpy as np

from .piper_asset import PIPER_ARM_JOINT_NAMES


def closing_sweep(task,joints,target_name,compute):
    planner=task.planner
    key_function=getattr(planner,'_collision_proof_key',None)
    lock=getattr(planner,'_motion_gen_lock',None)
    if not callable(key_function) or not hasattr(lock,'__enter__'):return compute()
    with lock:
        original=float(task.robot.data.joint_pos[0,task.drive_ids[0]])
        try:
            # The tested stroke is independent of the current hand encoder.
            task.hand.set_angle(0.)
            args=task.args;refiner=getattr(planner,'grasp_pad_refiner',None)
            targets=list(getattr(refiner,'scene_targets',()))
            target=getattr(refiner,'target',None)
            if target is not None:targets=targets+[target]
            policy=dict(type='jaw_closing_sweep_v1',target=target_name,
                full_empty=bool(getattr(args,'check_empty_closing_sweep',False)),
                disabled=bool(getattr(args,'skip_first_contact_closing_sweep',False)),
                source_hulls=[{k:row[k] for k in
                    ('name','index','center','rotation','native_dimensions','native_inverse') if k in row}
                    for row in targets])
            key=key_function(PIPER_ARM_JOINT_NAMES,np.atleast_2d(joints),policy)
        finally:task.hand.set_angle(original)
        if key is None:return compute()
        cache=getattr(planner,'_jaw_closing_cache',None)
        if cache is None:cache=planner._jaw_closing_cache=OrderedDict()
        stats=getattr(planner,'jaw_closing_cache_stats',None)
        if stats is None:stats=planner.jaw_closing_cache_stats=dict(queries=0,hits=0)
        stats['queries']+=1
        if key in cache:
            stats['hits']+=1;cache.move_to_end(key)
            return copy.deepcopy(cache[key])
        result=compute();cache[key]=copy.deepcopy(result)
        while len(cache)>128:cache.popitem(last=False)
        return result
