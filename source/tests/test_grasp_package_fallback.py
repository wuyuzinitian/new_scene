import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaaclab_pipeline.grasp_source_planning import select_with_piper_source
from isaaclab_pipeline.grasp_batch_approach import prove_complete_approaches


def test_failed_highest_package_tries_next_package_in_same_frame(tmp_path):
    task=SimpleNamespace(cycle_dir=tmp_path,args=SimpleNamespace(),assets=[None]*8,
        finished={5},deferred=set())
    response=dict(predictions='same_saved_predictions.npz')
    calls=[];choice=dict(candidate=23)
    def select(task,received,excluded):
        assert received is response
        calls.append(excluded)
        target='parcel_04' if not excluded else 'parcel_03'
        task._source_attempt_target=target
        (tmp_path/'raw_candidate_budget.json').write_text(json.dumps(dict(
            selected_package=target,remaining_candidates=2)))
        return None if target=='parcel_04' else choice
    with patch('isaaclab_pipeline.grasp_source_planning._select_with_piper_source',side_effect=select):
        assert select_with_piper_source(task,response) is choice
    assert calls==[frozenset(),frozenset({'parcel_04'})]
    assert task.finished=={5} and task.deferred==set()
    report=json.loads((tmp_path/'package_fallback.json').read_text())
    assert [row['target'] for row in report['attempts']]==['parcel_04','parcel_03']
    assert report['attempts'][0]['failure']=='no_complete_approach'
    assert report['attempts'][1]['failure'] is None


def test_trajopt_waves_batch_independent_branches_in_one_gpu_call():
    from isaaclab_pipeline.grasp_batch_approach import _trajopt_waves
    rows=[{'candidate':0},{'candidate':0},{'candidate':1},{'candidate':1},{'candidate':1}]
    groups=[[0,1],[2,3,4]]
    assert _trajopt_waves(groups,{},rows)==[[0,2,1,3,4]]
    assert _trajopt_waves(groups,{0:object()},rows)==[[2,3,4]]


def test_complete_curve_rejection_retains_other_branch():
    adapter=SimpleNamespace(batch_context=SimpleNamespace(args=SimpleNamespace(
        piper_dynamics_interpolation='natural')))
    pre={i:SimpleNamespace(positions=np.full((2,6),i)) for i in range(2)}
    contacts=[np.full((2,6),i) for i in range(2)]
    captured=[]
    def check(planner,names,paths,**kwargs):
        captured.extend(paths)
        return np.array([False,True])
    raw=SimpleNamespace(release_departure_obstacle=None)
    with patch('isaaclab_pipeline.grasp_batch_approach.check_paths',side_effect=check),patch(
            'isaaclab_pipeline.dynamics_client.source_cubic_collision_samples',side_effect=lambda x,**kw:x):
        plans,count,rejected=prove_complete_approaches(raw,adapter,tuple('abcdef'),pre,contacts)
    assert list(plans)==[1]
    assert count==2 and rejected==1
    assert all(path.shape==(3,6) for path in captured)


def test_single_approach_does_not_reselect_from_virtual_pregrasp():
    from unittest.mock import Mock
    from isaaclab_pipeline.grasp_source_planning import JawPiperSelection
    runner=JawPiperSelection.__new__(JawPiperSelection)
    selected=(object(),None,None,object(),object(),[])
    runner.select_plan=Mock(return_value=selected)
    q=np.zeros(6);candidates=[object()];boxes=[];names=tuple('abcdef')
    transit=runner._candidate_transit(candidates,boxes,names,q)
    runner.select_plan.assert_called_once_with(candidates,boxes,names,q)
    assert runner.lookahead_full_selection is selected
    assert transit[0] is None and transit[3] is q


def test_collision_batch_cancellation_does_not_publish_partial_validity():
    from concurrent.futures import CancelledError
    from isaaclab_pipeline.grasp_batch_approach import check_paths
    calls=[]
    def cancel():
        if calls:raise CancelledError('new observation')
    def check(names,rows):
        calls.append(len(rows));return [True]*len(rows)
    import pytest
    for progressive,first_batch in [(False,512),(True,16)]:
        calls.clear()
        with pytest.raises(CancelledError):
            check_paths(SimpleNamespace(check_states=check),tuple('abcdef'),[np.zeros((1200,6))],
                cancel=cancel,progressive=progressive)
        assert calls==[first_batch]


def test_frontiers_expand_only_until_a_complete_approach_is_found():
    from isaaclab_pipeline.grasp_batch_approach import prepare_package
    adapter=SimpleNamespace(batch_context=SimpleNamespace(args=SimpleNamespace()),check_cancel=lambda:None)
    records=[dict(success=True,pair_candidates=[{}]) for _ in range(12)]
    calls=[]
    def chunk(adapter,names,start,positions,quaternions,contacts,subset,obstacles,deadline=None):
        calls.append(list(positions))
        output=[dict(row,success=(position==7)) for row,position in zip(subset,positions)]
        return output,dict(trajopt_batch_calls=0,timings_s=dict(total=0.))
    with patch('isaaclab_pipeline.grasp_batch_approach._prepare_package_chunk',side_effect=chunk):
        output,report=prepare_package(adapter,tuple('abcdef'),np.zeros(6),list(range(12)),
            [None]*12,[None]*12,records,[])
    assert calls==[list(range(5)),list(range(5,10))]
    assert [i for i,row in enumerate(output) if row['success']]==[7]
    assert report['attempted_candidates']==10 and len(output)==12


def test_static_hull_cache_invalidates_on_asset_scale_change(tmp_path):
    from unittest.mock import Mock
    from isaaclab_pipeline.grasp_lookahead import bind_planning_resources
    path=tmp_path/'parcel.obj';path.write_text('asset fixture')
    asset=SimpleNamespace(obj_path=path,dimensions_m=(1.,1.,1.),dimension_scale=(1.,1.,1.),mesh_center_m=(0.,0.,0.))
    resources=SimpleNamespace(planner=SimpleNamespace(detach_object=Mock()),hand=object(),dynamics=object())
    built=[]
    def snapshot():
        row=SimpleNamespace(args=SimpleNamespace(),assets=[asset])
        def configure():
            row.pad_refiner=SimpleNamespace(clear=Mock());built.append(row.pad_refiner)
        row.configure_pad_refiner=configure
        return row
    first=snapshot();bind_planning_resources(first,resources)
    second=snapshot();bind_planning_resources(second,resources)
    assert len(built)==1 and second.pad_refiner is first.pad_refiner
    first.pad_refiner.clear.assert_called_once()
    asset.dimension_scale=(.9,.9,.9)
    third=snapshot();bind_planning_resources(third,resources)
    assert len(built)==2 and third.pad_refiner is not first.pad_refiner


