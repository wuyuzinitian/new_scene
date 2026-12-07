from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from isaaclab_pipeline.grasp_parallel_opening import (
    approach_prefix,may_defer_opening,playback_controls,prove_opening_departure,source_key,timed_prefix)
from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples,source_cubic_path,DynamicsCurve


def choice():
    q=np.arange(7.)[:,None]*np.array([[.1,.05,.02,-.02,.03,.01]])
    fields=dict(success=True,joint_names=('j1','j2','j3','j4','j5','j6'),interpolation_dt=.02)
    return dict(planning_implementation='PiperSelectionRuntime',
        pregrasp=SimpleNamespace(positions=q[:4],**fields),contact=SimpleNamespace(positions=q[3:],**fields))


def task(tmp_path):
    def timing(plan,label,parameters):
        knots,rows,spline=source_cubic_path(plan.positions,'natural')
        plan.prepared_dynamics=dict(values=dict(timing_grid=[0.,1.],timing_times=[0.,2.],
            timing_speeds=[.5,.5],path_knots=knots,path_positions=rows,path_spline_coefficients=spline.c))
        return True
    return SimpleNamespace(robot=SimpleNamespace(data=SimpleNamespace(
        joint_pos=torch.tensor([[.12]]),joint_pos_target=torch.zeros((1,1))),
        _grasp_aperture_speed_m_s=.25,set_joint_position_target=Mock(),set_joint_velocity_target=Mock()),drive_ids=[0],
        attached=None,released_departure_target='released',q=lambda:np.zeros(6),
        args=SimpleNamespace(piper_control_mode='acceleration',physics_dt=.01),sim=SimpleNamespace(current_time=0.),
        timing_parameters=lambda:{},prepare_plan_timing=timing,
        hand=SimpleNamespace(set_angle=Mock()),stop_arm=Mock(),cycle_dir=tmp_path,
        planner=SimpleNamespace(check_execution_curve=Mock(return_value=dict(passed=True))))


def test_prefix_uses_same_joined_cubic_coefficients():
    c=choice();prefix,boundary=approach_prefix(c['pregrasp'],c['contact'])
    full=source_cubic_collision_samples(np.vstack([c['pregrasp'].positions,
        c['contact'].positions[1:]]),interpolation='natural')
    np.testing.assert_array_equal(prefix,full[:len(prefix)])
    assert boundary==3


def test_time_prefix_ends_at_exact_timed_pose_not_a_later_waypoint(tmp_path):
    t=task(tmp_path);c=choice()
    from isaaclab_pipeline.grasp_piper_runtime import join_checked_paths
    joined,_=join_checked_paths(c['pregrasp'],c['contact'])
    t.prepare_plan_timing(joined,'test',{})
    curve=DynamicsCurve(joined.prepared_dynamics['values'])
    for elapsed in [0.,.031,.17,.31,.91,2.]:
        prefix=timed_prefix(curve,elapsed)
        np.testing.assert_allclose(prefix[-1],curve.sample(elapsed)[0],atol=1e-12)


def test_defer_requires_actual_open_command_and_known_unloaded_release(tmp_path,monkeypatch):
    t=task(tmp_path);monkeypatch.setenv('GRASP_PARALLEL_OPENING','1')
    assert may_defer_opening(t,choice())
    t.robot.data.joint_pos_target[0,0]=.1
    assert not may_defer_opening(t,choice())
    t.robot.data.joint_pos_target[0,0]=0.;t.attached=2
    assert not may_defer_opening(t,choice())


def test_each_opening_configuration_checks_complete_prefix(tmp_path):
    t=task(tmp_path);c=choice();proof=prove_opening_departure(t,c)
    assert proof['passed']
    assert len(proof['angles_rad'])==t.planner.check_execution_curve.call_count
    sizes=[len(call.args[1]) for call in t.planner.check_execution_curve.call_args_list]
    assert sizes==[row['prefix_samples'] for row in proof['checks']]
    assert sizes[0]>=sizes[-1]
    t.hand.set_angle.assert_called_with(0.)


def test_any_collision_rejects_overlap(tmp_path):
    t=task(tmp_path);t.planner.check_execution_curve.return_value=dict(passed=False)
    assert not prove_opening_departure(t,choice())['passed']
    t.hand.set_angle.assert_called_with(0.)


def test_residual_feedback_band_is_checked_through_contact_gate(tmp_path):
    t=task(tmp_path);proof=prove_opening_departure(t,choice())
    full_count=proof['checks'][0]['prefix_samples']
    for row in proof['checks']:
        if row['angle_rad']<=proof['angle_slack_rad']+proof['angular_spacing_rad']:
            assert row['prefix_samples']==full_count


def test_contact_gate_never_waits_or_accepts_unopened_hand(tmp_path):
    t=task(tmp_path);c=choice();c['parallel_opening_certificate']=prove_opening_departure(t,c)
    guard,gate=playback_controls(t,c);guard()
    with pytest.raises(RuntimeError,match='did not open'):gate()
    t.stop_arm.assert_called_once()


def test_gate_accepts_only_open_feedback_and_exact_source(tmp_path):
    t=task(tmp_path);c=choice();c['parallel_opening_certificate']=prove_opening_departure(t,c)
    guard,gate=playback_controls(t,c);t.robot.data.joint_pos[0,0]=0.
    assert gate()['ok'];guard()
    c['pregrasp'].positions[1,0]+=.001
    with pytest.raises(RuntimeError,match='does not match'):playback_controls(t,c)


def test_outside_proved_angle_interval_stops_motion(tmp_path):
    t=task(tmp_path);c=choice();c['parallel_opening_certificate']=prove_opening_departure(t,c)
    guard,_=playback_controls(t,c);t.robot.data.joint_pos[0,0]=.2
    with pytest.raises(RuntimeError,match='checked hand interval'):guard()
    t.stop_arm.assert_called_once()


def test_simulation_optout_skips_only_opening_sweep_and_keeps_encoder_gate(tmp_path):
    t=task(tmp_path);t.args.check_jaw_opening_sweep=False;c=choice()
    t.prepare_plan_timing=Mock(side_effect=AssertionError('No extra opening timing pass'))
    c['parallel_opening_certificate']=proof=prove_opening_departure(t,c)
    assert proof['passed'] and proof['skipped'] and not proof['collision_sweep_checked']
    assert proof['simulation_only'] and proof['open_encoder_feedback_required']
    t.planner.check_execution_curve.assert_not_called()
    t.hand.set_angle.assert_called_once_with(0.)
    guard,gate=playback_controls(t,c);guard()
    with pytest.raises(RuntimeError,match='did not open'):gate()
    t.robot.data.joint_pos[0,0]=0.
    assert gate()['ok']
    t.args.check_jaw_opening_sweep=True
    with pytest.raises(RuntimeError,match='explicit simulation opt-out'):playback_controls(t,c)


def test_simulation_optout_still_rejects_nonfinite_opening_feedback(tmp_path):
    t=task(tmp_path);t.args.check_jaw_opening_sweep=False;c=choice()
    c['parallel_opening_certificate']=prove_opening_departure(t,c)
    guard,_=playback_controls(t,c);t.robot.data.joint_pos[0,0]=float('nan')
    with pytest.raises(RuntimeError):guard()
    t.stop_arm.assert_called_once()
