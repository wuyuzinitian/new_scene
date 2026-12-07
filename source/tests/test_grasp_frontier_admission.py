"""Frozen endpoint batches must continue after tool admission rejects a route."""
import copy
import json
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from isaaclab_pipeline import grasp_batch_approach as batch
from isaaclab_pipeline.grasp_source_planning import (
    JawCollisionAdapter, JawPiperSelection, LearnedCandidate, select_with_piper_source)


class Array:
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return np.ones(2, dtype=bool)


def frontier_fixture(tmp_path, failure='sweep', passing_index=7, timeout=3.):
    clock=[0.]
    candidates=[];endpoints=[]
    for index in range(50):
        pose=np.eye(4);pose[0,3]=index*.01
        candidates.append(LearnedCandidate(100+3*index,1.-index*.01,pose,'parcel_04',
            dict(name='parcel_04'),dict(supported=True),{}))
        branch=dict(joint_positions=[index,0.,0.,0.,0.,0.],
            contact_joint_positions=[index,0.,0.,0.,0.,0.])
        endpoints.append(dict(success=True,pair_candidates=[branch],raw_index=index))
    raw=SimpleNamespace(_motion_gen_lock=RLock(),_attached_payload_box=None,
        analytic_batch_continuous_goal_pairs=Mock(side_effect=lambda *a,**kw:copy.deepcopy(endpoints)),
        set_obstacle_states=Mock(),motion_gen=SimpleNamespace(world_collision=SimpleNamespace(
            _cube_tensor_list=[None,None,[Array()]],_env_obbs_names=[['parcel_04','fixture']])))
    task=SimpleNamespace(planner=raw,contact_links=(),q=lambda:np.zeros(6),cycle_dir=tmp_path)
    runner=JawPiperSelection.__new__(JawPiperSelection)
    runner.task=task;runner.args=SimpleNamespace(suction_plan_total_timeout=timeout,
        piper_precommit_delivery=(failure=='payload'))
    runner.approach_batch_reports=[];runner.tool_records=[]
    runner.contact_approach_obstacle_names=lambda:('fixture',)
    runner.superseded=lambda:False
    runner.tool_fixed_drop_option=lambda option:option
    runner.tool_insertion_backoff=Mock(return_value=dict(branch=None,attempts=[]))
    runner.retry_fixture_backoff_pairs=Mock()
    runner.closed_payload_eligibility=Mock(side_effect=lambda c,q:dict(
        passed=failure!='payload' or int(q[0])>=passing_index))
    task.closing_sweep_clear=Mock(side_effect=lambda q,target:(
        failure!='sweep' or int(q[0])>=passing_index,[]))
    adapter=JawCollisionAdapter(task,'parcel_04');runner.planner=adapter
    object.__setattr__(adapter,'batch_context',runner)
    chunks=[];deadlines=[]
    def chunk(adapter,names,start,pre,quats,contacts,records,obstacles,deadline):
        assert obstacles==('parcel_04','fixture')
        indices=[r['raw_index'] for r in records]
        chunks.append(indices);deadlines.append(deadline);clock[0]+=.1
        output=[]
        for record in records:
            assert record['success'] and record['pair_candidates']
            row=copy.deepcopy(record)
            row['endpoint_success']=True
            row['success']=record['raw_index'] in {0,5,7,10}
            output.append(row)
        return output,dict(trajopt_batch_calls=0,timings_s=dict(total=.1))
    return SimpleNamespace(runner=runner,adapter=adapter,raw=raw,candidates=candidates,
        endpoints=endpoints,clock=clock,chunk=chunk,chunks=chunks,deadlines=deadlines)


def prepare(fixture):
    candidates=fixture.candidates
    records=fixture.adapter.analytic_batch_continuous_goal_pairs(tuple('abcdef'),np.zeros(6),
        [c.pregrasp_m for c in candidates],[c.orientations_wxyz[0] for c in candidates],
        [c.tcp_contact_m for c in candidates],[c.orientations_wxyz[0] for c in candidates])
    return {(c.source_index,0):r for c,r in zip(candidates,records)}


@pytest.mark.parametrize('failure',['sweep','payload'])
def test_later_raw_top50_candidate_admitted_after_first_routes_rejected(tmp_path,failure):
    f=frontier_fixture(tmp_path,failure)
    poses=np.array([c.pose.copy() for c in f.candidates]);scores=[c.score for c in f.candidates]
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]),patch(
            'isaaclab_pipeline.grasp_source_planning.reachable_jaw_lift_ids',
            side_effect=lambda cs,*a,**kw:{c.source_index for c in cs}) as lift:
        pairs=prepare(f)
        assert f.chunks==[list(range(5))]
        assert pairs[(f.candidates[7].source_index,0)]['batch_approach_status'].startswith('NOT_CHECKED')
        admitted=f.runner.tool_admitted_candidate_ids(f.candidates,pairs)
    selected=next(c for c in f.candidates if c.source_index in admitted)
    assert selected is f.candidates[7]
    assert admitted=={selected.source_index}
    assert f.chunks==[list(range(5)),list(range(5,10))]
    assert f.raw.analytic_batch_continuous_goal_pairs.call_count==1
    assert f.deadlines==[3.,3.]
    assert [int(call.args[0][0]) for call in f.runner.task.closing_sweep_clear.call_args_list]==[0,5,7]
    assert f.runner.closed_payload_eligibility.call_count==(3 if failure=='payload' else 1)
    if failure=='payload':assert [len(call.args[0]) for call in lift.call_args_list]==[1,2]
    f.runner.retry_fixture_backoff_pairs.assert_not_called()
    np.testing.assert_array_equal([c.pose for c in f.candidates],poses)
    assert [c.score for c in f.candidates]==scores
    assert all(c.insertion_backoff_m==0. for c in f.candidates)
    assert all(r['success'] and r['pair_candidates'] for r in f.endpoints)
    assert len(f.runner.approach_batch_reports)==1
    report=json.loads((tmp_path/'batch_approach_profile.json').read_text())
    assert report['attempted_candidates']==10
    assert len(report['frontiers'])==2


def test_first_admitted_route_does_not_scan_more_frontiers(tmp_path):
    f=frontier_fixture(tmp_path,passing_index=0)
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]):
        pairs=prepare(f)
        admitted=f.runner.tool_admitted_candidate_ids(f.candidates,pairs)
    assert admitted=={f.candidates[0].source_index}
    assert f.chunks==[list(range(5))]
    f.raw.analytic_batch_continuous_goal_pairs.assert_called_once()
    f.runner.task.closing_sweep_clear.assert_called_once()
    f.runner.retry_fixture_backoff_pairs.assert_not_called()


def test_two_failed_admissions_continue_to_third_frontier(tmp_path):
    f=frontier_fixture(tmp_path,passing_index=10)
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]):
        pairs=prepare(f)
        assert f.runner.tool_admitted_candidate_ids(f.candidates,pairs)=={f.candidates[10].source_index}
    assert f.chunks==[list(range(5)),list(range(5,10)),list(range(10,15))]
    assert f.deadlines==[3.,3.,3.]
    f.raw.analytic_batch_continuous_goal_pairs.assert_called_once()
    assert [int(call.args[0][0]) for call in f.runner.task.closing_sweep_clear.call_args_list]==[0,5,7,10]
    f.runner.retry_fixture_backoff_pairs.assert_not_called()


def test_exhaustive_approach_mode_is_preserved(tmp_path):
    f=frontier_fixture(tmp_path,passing_index=0)
    f.runner.args.check_empty_closing_sweep=True
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]):
        pairs=prepare(f)
        assert len(f.chunks)==10
        assert f.runner.tool_admitted_candidate_ids(f.candidates,pairs)=={
            f.candidates[i].source_index for i in (0,5,7,10)}
    assert len(f.chunks)==10
    f.raw.analytic_batch_continuous_goal_pairs.assert_called_once()


@pytest.mark.parametrize('timeout',[3.,.25,10.])
def test_admission_time_counts_against_original_capped_budget(tmp_path,timeout):
    f=frontier_fixture(tmp_path,timeout=timeout)
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]):
        pairs=prepare(f)
        f.clock[0]=min(3.,timeout)+.01
        assert f.runner.tool_admitted_candidate_ids(f.candidates,pairs)==set()
    assert f.chunks==[list(range(5))]
    assert f.adapter.batch_approach_frontier['report']['package_planning_budget_exhausted']
    assert f.deadlines==[min(3.,timeout)]
    f.raw.analytic_batch_continuous_goal_pairs.assert_called_once()
    f.runner.retry_fixture_backoff_pairs.assert_called_once()


def test_resume_rejects_unrelated_pair_cache(tmp_path):
    f=frontier_fixture(tmp_path)
    with patch.object(batch,'_prepare_package_chunk',f.chunk),patch.object(
            batch.time,'perf_counter',lambda:f.clock[0]):
        pairs=prepare(f)
        assert not f.adapter.resume_batch_approaches(copy.deepcopy(pairs))
    assert f.chunks==[list(range(5))]


def test_fallback_archives_each_target_without_changing_final_files(tmp_path):
    task=SimpleNamespace(cycle_dir=tmp_path,args=SimpleNamespace(),assets=[None]*8)
    clock=[0.];choice=dict(candidate=123,score=.7)
    def select(task,response,excluded):
        target='parcel_04' if not excluded else 'parcel_03'
        task._source_attempt_target=target
        clock[0]+=1.25 if not excluded else .5
        for filename in ('raw_candidate_budget.json','planning_world.json','candidate_plans_rank_0.json'):
            (tmp_path/filename).write_text(json.dumps(dict(target=target,remaining_candidates=50)))
        if excluded:
            (tmp_path/'candidate_plans.json').write_text(json.dumps([dict(candidate=123,selected=True)]))
        return choice if excluded else None
    # This artifact was not produced by either attempt and must not be attributed to one.
    (tmp_path/'jaw_tool_eligibility.json').write_text('[]')
    with patch('isaaclab_pipeline.grasp_source_planning._select_with_piper_source',select),patch.object(
            batch.time,'perf_counter',lambda:clock[0]):
        assert select_with_piper_source(task,dict(predictions='frozen.npz')) is choice
    report=json.loads((tmp_path/'package_fallback.json').read_text())
    assert report['total_wall_s']==1.75
    assert [a['wall_s'] for a in report['attempts']]==[1.25,.5]
    assert [a['target'] for a in report['attempts']]==['parcel_04','parcel_03']
    for attempt in report['attempts']:
        assert 'jaw_tool_eligibility.json' not in attempt['artifacts']
        for name,path in attempt['artifacts'].items():
            saved=json.loads((tmp_path/path).read_text())
            if name!='candidate_plans.json':assert saved['target']==attempt['target']
    assert json.loads((tmp_path/'planning_world.json').read_text())['target']=='parcel_03'
    assert json.loads((tmp_path/'candidate_plans.json').read_text())==[dict(candidate=123,selected=True)]
