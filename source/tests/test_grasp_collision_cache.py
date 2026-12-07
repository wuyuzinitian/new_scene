from types import SimpleNamespace
import numpy as np
import pytest
from isaaclab_pipeline.grasp_collision_cache import collision_cache_scope,state_checker


def planner():
    p=SimpleNamespace(world='a',calls=0,grasp_pad_refiner=None)
    p._collision_proof_key=lambda names,q,policy:p.world
    def check(names,q):
        p.calls+=len(q)
        return (np.asarray(q)[:,0]>=0).tolist()
    p.check_states=check
    return p


def test_exact_reuse_and_world_invalidation():
    p=planner()
    with collision_cache_scope(p) as report:
        assert state_checker(p,['j'])([[1.],[-1.],[1.]])==[True,False,True]
        assert p.calls==2
        assert state_checker(p,['j'])([[1.],[-1.]])==[True,False]
        assert p.calls==2
        p.world='b'
        state_checker(p,['j'])([[1.]])
        assert p.calls==3
        assert report['hits']==3
    assert p._grasp_state_cache is None


def test_no_rounding_and_scope_restored_on_error():
    p=planner()
    with pytest.raises(ValueError),collision_cache_scope(p):
        state_checker(p,['j'])([[1.],[1.+1e-12]])
        assert p.calls==2
        raise ValueError()
    assert p._grasp_state_cache is None


def test_unknown_world_never_reuses():
    p=planner();p._collision_proof_key=lambda *args:None
    with collision_cache_scope(p):
        check=state_checker(p,['j']);check([[1.]]);check([[1.]])
    assert p.calls==2


def test_target_and_clearance_are_part_of_cache_identity():
    p=planner()
    p.grasp_pad_refiner=SimpleNamespace(target='a',scene_targets=[],minimum_gap_m=0.,
        neighbor_gap_m=0.,refine_neighbors=True)
    p._collision_proof_key=lambda names,q,policy:repr((p.world,policy))
    with collision_cache_scope(p):
        state_checker(p,['j'])([[1.]])
        p.grasp_pad_refiner.target='b'
        state_checker(p,['j'])([[1.]])
        p.grasp_pad_refiner.minimum_gap_m=.001
        state_checker(p,['j'])([[1.]])
    assert p.calls==3


def test_fresh_planner_payload_initialized_without_overwriting_attachment():
    from isaaclab_pipeline.grasp_piper_planning import configure_planner
    p=SimpleNamespace()
    configure_planner(p)
    assert p._attached_payload_box is None
    payload={'name':'held'};p._attached_payload_box=payload
    configure_planner(p)
    assert p._attached_payload_box is payload
