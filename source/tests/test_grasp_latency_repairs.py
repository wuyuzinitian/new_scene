import copy
import hashlib
import threading
import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_batch_approach import _trajopt_waves
from isaaclab_pipeline.grasp_closing_cache import closing_sweep
from isaaclab_pipeline.grasp_lookahead import after_release_retry_snapshot
from isaaclab_pipeline.grasp_parallel_opening import check_opening_curve,source_reference_matches
from isaaclab_pipeline.execution_failures import FailedExtractionRegistry


def test_trajopt_batches_all_branches_without_duplicates_or_missing_candidates():
    groups=[list(range(6)),list(range(6,12))]
    rows=[dict(candidate=i//6) for i in range(12)]
    waves=_trajopt_waves(groups,{},rows)
    assert len(waves)==1 and sorted(waves[0])==list(range(12))
    assert _trajopt_waves(groups,{0:object()},rows)==[list(range(6,12))]
    large=_trajopt_waves([list(range(70))],{},[dict(candidate=0)]*70)
    assert [len(w) for w in large]==[32,32,6]


def test_post_release_retry_prediction_does_not_change_live_failure_history():
    live=SimpleNamespace(failed_poses=[np.eye(4)],source_failed_extractions=FailedExtractionRegistry())
    live.source_failed_extractions.records=[dict(attempts=2)]
    predicted=copy.deepcopy(live);after_release_retry_snapshot(predicted)
    assert predicted.failed_poses==[]
    assert predicted.source_failed_extractions.records[0]['attempts']==1
    assert len(live.failed_poses)==1 and live.source_failed_extractions.records[0]['attempts']==2


def test_closing_cache_hits_only_exact_world_pose_target_and_policy():
    world=[0.]
    planner=SimpleNamespace(_motion_gen_lock=threading.RLock())
    planner._collision_proof_key=lambda names,q,policy:hashlib.sha256(
        q.tobytes()+repr((policy,world)).encode()).hexdigest()
    task=SimpleNamespace(planner=planner,args=SimpleNamespace(),drive_ids=[0],
        hand=SimpleNamespace(set_angle=Mock()),
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))))
    compute=Mock(return_value=(True,[dict(clear=True)]))
    result=closing_sweep(task,np.zeros(6),'a',compute);result[1][0]['clear']=False
    assert closing_sweep(task,np.zeros(6),'a',compute)[1][0]['clear']
    assert compute.call_count==1
    world[0]=.001;closing_sweep(task,np.zeros(6),'a',compute)
    closing_sweep(task,np.ones(6),'a',compute)
    closing_sweep(task,np.ones(6),'b',compute)
    task.args.check_empty_closing_sweep=True;closing_sweep(task,np.ones(6),'b',compute)
    assert compute.call_count==5


def test_exact_opening_refinement_is_scoped_and_does_not_override_failed_geometry():
    native=dict(passed=False,reason='contact_penetration_increased',obstacle='released')
    planner=SimpleNamespace(check_execution_curve=Mock(return_value=native),
        check_recovery_curve=Mock(return_value=dict(passed=True,hand_hull_certificates={'released':{}})),
        grasp_pad_refiner=SimpleNamespace(refine_neighbors=True))
    task=SimpleNamespace(planner=planner,released_departure_target='released',contact_links=('pad',))
    assert check_opening_curve(task,np.zeros((2,6)))['passed']
    planner.check_recovery_curve.return_value=dict(passed=False,reason='source_hull_intersection')
    assert not check_opening_curve(task,np.zeros((2,6)))['passed']
    planner.check_recovery_curve.reset_mock()
    planner.check_execution_curve.return_value=dict(native,obstacle='other')
    assert not check_opening_curve(task,np.zeros((2,6)))['passed']
    planner.check_recovery_curve.assert_not_called()


def test_parallel_opening_accepts_only_the_shared_no_bridge_certificate():
    from isaaclab_pipeline.command_continuity import continuous_reference_snapshot,bind_checked_reference
    from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES
    positions=np.array([[0.]*6,[.1]*6,[.2]*6])
    measured=np.full(6,-.01);target=np.zeros(6);velocity=np.zeros(6)
    snapshot=continuous_reference_snapshot(PIPER_ARM_JOINT_NAMES,positions,measured,target,velocity)
    proof=dict(passed=True,complete_contact_tail_checked=True,repair_attempted=False,
        original_curve=dict(passed=True),measured_lead_check=dict(passed=True))
    reference=bind_checked_reference(snapshot,positions,proof)
    choice=dict(pregrasp=SimpleNamespace(positions=positions[:2],command_start_reference=reference),
        contact=SimpleNamespace(positions=positions[1:]))
    task=SimpleNamespace(arm_ids=list(range(6)),robot=SimpleNamespace(data=SimpleNamespace(
        joint_pos_target=torch.zeros((1,6)),joint_vel_target=torch.zeros((1,6)))))
    assert source_reference_matches(task,choice,measured)
    assert not source_reference_matches(task,choice,measured-.001)
    task.robot.data.joint_vel_target[0,0]=.001
    assert not source_reference_matches(task,choice,measured)


def test_short_forecast_gets_first_result_but_expired_search_allows_parallel_actual(tmp_path):
    from isaaclab_pipeline.grasp_piper_planning import await_existing_next_plan
    final=Future();initial=Future();now=[1.]
    pending=dict(cycle=1,planning_future=final,initial_plan_future=initial,
        planning_submitted_monotonic=0.)
    def await_result(ready,stage,step_hook):
        assert not ready.done()
        now[0]=3.01;step_hook()
        return ready.result(),2.01,10
    task=SimpleNamespace(args=SimpleNamespace(planning_backend='piper',race_next_plan=True),
        ready_next_planning=pending,cycle_dir=tmp_path,
        piper_runtime=lambda:SimpleNamespace(_await_planner_while_rendering=await_result))
    with patch('isaaclab_pipeline.grasp_piper_planning.time.perf_counter',side_effect=lambda:now[0]):
        await_existing_next_plan(task,1,0)
    report=json.loads((tmp_path/'existing_planning_wait.json').read_text())
    assert report['outcome']=='background_pending_actual_state_race'
    assert not final.done() and not initial.done()
