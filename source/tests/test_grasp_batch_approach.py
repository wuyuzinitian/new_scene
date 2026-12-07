import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np

from isaaclab_pipeline.grasp_asset import link_poses
from isaaclab_pipeline.grasp_batch_fk import BatchLinkPoses
from isaaclab_pipeline.grasp_batch_approach import batch_joint_trajopt, check_paths, interpolate_route


def test_single_goal_trajopt_keeps_the_whole_path_not_its_first_state():
    import sys
    import types
    from unittest.mock import patch
    import torch
    names = [f'j{i}' for i in range(6)]
    path = np.linspace(0., 1., 7)[:, None]*np.ones(6)
    solved = SimpleNamespace(success=torch.tensor([True]), path_buffer_last_tstep=[5],
        interpolated_solution=SimpleNamespace(position=torch.tensor(path), velocity=torch.zeros(7, 6)))
    raw = SimpleNamespace(joint_names=names, tensor_args=SimpleNamespace(to_device=torch.tensor),
        motion_gen=SimpleNamespace(js_trajopt_solver=SimpleNamespace(solve_batch=lambda *a, **k: solved)))
    rollout = types.ModuleType('curobo.rollout.rollout_base')
    rollout.Goal = lambda **kwargs: kwargs
    state = types.ModuleType('curobo.types.state')
    state.JointState = SimpleNamespace(from_position=lambda position, **kwargs: position)
    with patch.dict(sys.modules, {'curobo.rollout.rollout_base': rollout, 'curobo.types.state': state}):
        plan, = batch_joint_trajopt(raw, names, np.zeros(6), [np.ones(6)])
    assert plan.success and plan.positions.shape == (5, 6)
    np.testing.assert_allclose(plan.positions, path[:5])
    checked = check_paths(SimpleNamespace(check_states=lambda n, rows: [True]*len(rows)), names, [plan.positions])
    assert checked.tolist() == [True]


def test_batch_fk_matches_scalar_with_mimic_and_mount():
    root = ET.fromstring('''<robot name="sample">
      <link name="root"/><link name="mount"/><link name="arm"/><link name="finger"/>
      <joint name="base" type="fixed"><parent link="root"/><child link="mount"/>
        <origin xyz=".1 .2 .3" rpy="3.141592653589793 -1.570796326794897 0"/></joint>
      <joint name="arm" type="revolute"><parent link="mount"/><child link="arm"/>
        <origin xyz=".3 0 .1" rpy=".2 .1 0"/><axis xyz="0 0 1"/></joint>
      <joint name="finger" type="revolute"><parent link="arm"/><child link="finger"/>
        <origin xyz="0 .1 0"/><axis xyz="1 0 0"/>
        <mimic joint="drive" multiplier="-1" offset=".1"/></joint></robot>''')
    rows = np.random.default_rng(42).normal(size=(30, 1))
    frames = BatchLinkPoses(root)(['arm'], rows, {'drive': .4})
    for i, row in enumerate(rows):
        scalar = link_poses(root, {'arm': row[0], 'drive': .4})
        for name in scalar:
            np.testing.assert_allclose(frames[name][i], scalar[name], atol=1e-12)


def test_path_batch_uses_one_query_and_keeps_failed_owners():
    calls = []
    def check(names, rows):
        calls.append(rows.copy())
        return (rows[:, 0] < .5).tolist()
    planner = SimpleNamespace(check_states=check)
    paths = [np.zeros((3, 6)), None, np.ones((4, 6)), np.zeros((2, 6))]
    assert check_paths(planner, ['j']*6, paths).tolist() == [True, False, False, True]
    assert len(calls) == 1
    assert len(calls[0]) == 9


def test_egress_priority_uses_checked_prefix_endpoint_without_changing_full_path():
    from isaaclab_pipeline.grasp_batch_approach import egress_priority_tails
    prefix=np.array([[0.],[.01],[.04]])
    whole=np.vstack([prefix,[[.1],[.2]]]);original=whole.copy()
    tails=egress_priority_tails([[(.04,whole)]],[(.04,prefix)])
    np.testing.assert_array_equal(tails[0],[[.04],[.1],[.2]])
    np.testing.assert_array_equal(whole,original)


def test_egress_join_is_blended_as_part_of_the_same_complete_curve(monkeypatch):
    from isaaclab_pipeline.grasp_batch_approach import prove_complete_approaches
    monkeypatch.setenv('GRASP_BLEND_APPROACH','1')
    plan,tail,adapter=corner_fixture();plan.egress_boundary=15
    raw=SimpleNamespace(check_states=lambda names,rows:[True]*len(rows))
    result,_,_=prove_complete_approaches(raw,adapter,plan.joint_names,{0:plan},[tail])
    assert result[0].corner_blend['accepted']
    assert result[0].corner_blend['egress_window'] is not None
    np.testing.assert_array_equal(result[0].positions[15],plan.positions[15])


def corner_fixture():
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    q=np.zeros(6);end=q.copy();end[0]=.3
    contact=end.copy();contact[1]=.08
    pre=interpolate_route([q,end],5.,1.1)[0]
    tail=interpolate_route([end,contact],.65,.08)[0]
    plan=PlannedTrajectory(True,'source',tuple('abcdef'),positions=pre,
        selected_goal=end.copy(),interpolation_dt=.02)
    adapter=SimpleNamespace(batch_context=SimpleNamespace(args=SimpleNamespace()),check_cancel=lambda:None)
    return plan,tail,adapter


def test_approach_blend_preserves_endpoints_and_proves_the_complete_new_curve(monkeypatch):
    from isaaclab_pipeline.grasp_batch_approach import prove_complete_approaches
    monkeypatch.setenv('GRASP_BLEND_APPROACH','1')
    plan,tail,adapter=corner_fixture();original_tail=tail.copy();queries=[]
    raw=SimpleNamespace(check_states=lambda names,rows:queries.append(rows.copy()) or [True]*len(rows))
    contacts=[tail];result,_,_=prove_complete_approaches(raw,adapter,plan.joint_names,{0:plan},contacts)
    chosen=result[0]
    assert chosen.corner_blend['accepted']
    np.testing.assert_array_equal(chosen.positions[[0,-1]],plan.positions[[0,-1]])
    np.testing.assert_array_equal(contacts[0][-1],original_tail[-1])
    assert not np.array_equal(contacts[0],original_tail)
    assert queries and sum(len(q) for q in queries)>len(plan.positions)


def test_rejected_corner_blend_uses_original_only_after_its_own_complete_proof(monkeypatch):
    from isaaclab_pipeline.grasp_batch_approach import prove_complete_approaches
    monkeypatch.setenv('GRASP_BLEND_APPROACH','1')
    plan,tail,adapter=corner_fixture();calls=[]
    def check(names,rows):
        calls.append(len(rows))
        return [len(calls)>1]*len(rows)
    contacts=[tail.copy()]
    result,_,_=prove_complete_approaches(SimpleNamespace(check_states=check),adapter,
        plan.joint_names,{0:plan},contacts)
    assert not result[0].corner_blend['accepted'] and len(calls)==2
    np.testing.assert_array_equal(result[0].positions,plan.positions)
    np.testing.assert_array_equal(contacts[0],tail)


def test_actual_departure_shortcut_requires_actual_collision_proof_and_new_timing(monkeypatch):
    from unittest.mock import Mock
    from isaaclab_pipeline.grasp_batch_approach import actual_departure_shortcut
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    monkeypatch.setenv('GRASP_ACTUAL_DIRECT_DEPARTURE','1')
    plan,tail,_=corner_fixture()
    contact=PlannedTrajectory(True,'contact',plan.joint_names,positions=tail,selected_goal=tail[-1])
    contact.prepared_dynamics={'stale':True}
    lengths=iter([2.,1.,1.])
    planner=SimpleNamespace(trajectory_tcp_path_geometry=lambda p:dict(path_length_m=next(lengths)),
        check_states=Mock(side_effect=lambda names,rows:[True]*len(rows)),
        check_source_joint_limits=lambda *args:dict(passed=True))
    task=SimpleNamespace(planner=planner,args=SimpleNamespace(),q=lambda:plan.positions[0],
        released_departure_target='released')
    report={};chosen,new_contact=actual_departure_shortcut(task,plan,contact,report)
    assert report['accepted'] and report['complete_curve_collision_checked']
    np.testing.assert_array_equal(chosen.positions[-1],plan.positions[-1])
    np.testing.assert_array_equal(new_contact.positions[-1],tail[-1])
    assert new_contact.prepared_dynamics is None and contact.prepared_dynamics=={'stale':True}
    planner.check_states.assert_called()


def test_actual_departure_shortcut_never_uses_a_colliding_proposal(monkeypatch):
    from isaaclab_pipeline.grasp_batch_approach import actual_departure_shortcut
    from isaaclab_pipeline.curobo_planner import PlannedTrajectory
    monkeypatch.setenv('GRASP_ACTUAL_DIRECT_DEPARTURE','1')
    plan,tail,_=corner_fixture()
    contact=PlannedTrajectory(True,'contact',plan.joint_names,positions=tail,selected_goal=tail[-1])
    lengths=iter([2.,1.])
    planner=SimpleNamespace(trajectory_tcp_path_geometry=lambda p:dict(path_length_m=next(lengths)),
        check_states=lambda names,rows:[False]*len(rows))
    task=SimpleNamespace(planner=planner,args=SimpleNamespace(),q=lambda:plan.positions[0],
        released_departure_target='released')
    report={}
    assert actual_departure_shortcut(task,plan,contact,report) is None
    assert not report['accepted']


def test_progressive_collision_rejects_early_but_checks_every_survivor_sample():
    calls=[]
    paths=[np.column_stack([np.full(900,index),np.arange(900)]) for index in range(3)]
    def check(names,rows):
        calls.extend(map(tuple,rows))
        # One screened collision and one collision only in the dense remainder.
        return ~((rows[:,0]==1)&(rows[:,1]==0) | (rows[:,0]==2)&(rows[:,1]==431))
    planner=SimpleNamespace(check_states=check)
    assert check_paths(planner,['owner','sample'],paths,progressive=True).tolist()==[True,False,False]
    assert {sample for owner,sample in calls if owner==0}==set(range(900))
    assert len([row for row in calls if row[0]==1])==16
    assert len(calls)==len(set(calls))
    assert len(calls)<sum(map(len,paths))


def test_progressive_collision_matches_full_check_and_honors_chunk_limit():
    rng=np.random.default_rng(44)
    paths=[rng.normal(size=(size,6)) for size in [0,1,20,530,987]]
    paths[0]=None
    calls=[]
    def check(names,rows):
        calls.append(len(rows))
        return (rows[:,0]>-2.7).tolist()
    planner=SimpleNamespace(check_states=check)
    expected=check_paths(planner,['j']*6,paths,progressive=False)
    actual=check_paths(planner,['j']*6,paths,progressive=True)
    np.testing.assert_array_equal(actual,expected)
    assert max(calls)<=512


def test_progressive_collision_never_accepts_incomplete_checker_output():
    import pytest
    planner=SimpleNamespace(check_states=lambda names,rows:[True])
    with pytest.raises(RuntimeError,match='Incomplete'):
        check_paths(planner,['j']*6,[np.zeros((600,6))],progressive=True)


def test_shared_invalid_start_rejects_paths_but_not_an_absent_path():
    calls=[]
    def check(names,rows):
        calls.append(rows.copy())
        return [False]*len(rows)
    planner=SimpleNamespace(check_states=check)
    paths=[np.zeros((700,6)),None,np.zeros((900,6))]
    assert check_paths(planner,['j']*6,paths,progressive=True).tolist()==[False,False,False]
    assert len(calls)==1 and len(calls[0])==1


def test_shared_clear_start_does_not_accept_later_collision_or_recheck_start():
    calls=[]
    def check(names,rows):
        calls.extend(map(tuple,rows))
        return rows[:,0]<1.
    paths=[np.linspace(0.,end,800)[:,None] for end in [.5,1.5]]
    planner=SimpleNamespace(check_states=check)
    assert check_paths(planner,['j'],paths,progressive=True).tolist()==[True,False]
    assert calls.count((0.,))==1
    assert {row[0] for row in calls}.issuperset(paths[0][:,0])


def test_release_egress_rises_only_after_a_release_and_keeps_checked_rises():
    from unittest.mock import patch
    import isaaclab_pipeline.grasp_batch_approach as batch
    queries = []
    def check(names, rows):
        queries.append(len(rows))
        return (rows[:, 0] < .1).tolist()
    planner = SimpleNamespace(check_states=check, joint_limits={},
        tcp_pose=lambda names, q: (np.zeros(3), np.array([0., 1., 0., 0.])))
    task = SimpleNamespace(frame=lambda: np.eye(4))
    adapter = SimpleNamespace(planner=planner, batch_context=SimpleNamespace(task=task),
        release_egress_obstacle=None, release_egress_cache={}, check_cancel=lambda: None)
    start = np.zeros(6)
    assert batch.release_egress_paths(adapter, ['j']*6, start) == []
    adapter.release_egress_obstacle = 'parcel_01'
    lift = lambda samples, orientations, seed: np.pad(np.asarray(samples)[:, 2:3], ((0, 0), (0, 5)))
    route = lambda solutions, seed, names, limits: np.vstack([seed, solutions])
    with patch('isaaclab_pipeline.piper_analytic_ik.inverse_suction_batch', lift), \
            patch.object(batch, 'continuous_analytic_route', route):
        egress = batch.release_egress_paths(adapter, ['j']*6, start)
        assert [rise for rise, _ in egress] == [.04, .08]
        for rise, path in egress:
            np.testing.assert_allclose(path[0], start, atol=1e-12)
            np.testing.assert_allclose(path[-1, 0], rise, atol=1e-9)
        count = len(queries)
        assert batch.release_egress_paths(adapter, ['j']*6, start) is egress
        assert len(queries) == count


def test_contact_route_interpolation_preserves_all_joint_knots():
    route = np.array([[0., 0.], [.1, -.1], [.2, -.15]])
    positions, velocities = interpolate_route(route, .65, .08)
    np.testing.assert_allclose(positions[[0, -1]], route[[0, -1]], atol=1e-12)
    assert positions.shape == velocities.shape
    assert np.isfinite(velocities).all()


def test_grasp_release_progressive_callback_is_explicitly_configured(monkeypatch):
    from types import SimpleNamespace
    from isaaclab_pipeline.grasp_piper_planning import configure_planner
    from isaaclab_pipeline.grasp_batch_approach import check_paths
    planner=SimpleNamespace()
    monkeypatch.setenv('GRASP_PROGRESSIVE_RELEASE_COLLISION','0')
    configure_planner(planner)
    assert planner.release_path_feasibility_checker is None
    monkeypatch.setenv('GRASP_PROGRESSIVE_RELEASE_COLLISION','1')
    configure_planner(planner)
    assert planner.release_path_feasibility_checker is check_paths


def test_batch_pad_sat_matches_complete_scalar_decisions():
    from scipy.spatial.transform import Rotation
    from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
    rng=np.random.default_rng(12)
    hull=ConvexSeparationProbe(rng.normal(size=(32,3))*.03)
    centers=rng.uniform(-.08,.08,(270,3))
    rotations=Rotation.random(270,random_state=rng).as_matrix()
    dimensions=np.array([.02,.03,.04])
    for margin in [0.,.0005,.003]:
        batch=hull.sufficient_gaps(centers,rotations,dimensions,minimum_gap_m=margin)
        scalar=np.array([hull.sufficient_gap(c,r,dimensions,minimum_gap_m=margin)
            for c,r in zip(centers,rotations)])
        np.testing.assert_array_equal(batch>=margin,scalar>=margin)


def test_aabb_pad_certificate_matches_full_sat_and_keeps_near_margin_fallback(monkeypatch):
    from scipy.spatial.transform import Rotation
    from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
    rng=np.random.default_rng(512)
    hull=ConvexSeparationProbe(rng.normal(size=(48,3))*.03)
    for centers in (rng.uniform(.2,.4,(100,3)),rng.uniform(-.08,.08,(100,3))):
        rotations=Rotation.random(100,random_state=rng).as_matrix()
        monkeypatch.setenv('GRASP_PAD_AABB_CERTIFICATE','0')
        full=hull.sufficient_gaps(centers,rotations,np.array([.02,.03,.04]),minimum_gap_m=.003)
        monkeypatch.setenv('GRASP_PAD_AABB_CERTIFICATE','1')
        fast=hull.sufficient_gaps(centers,rotations,np.array([.02,.03,.04]),minimum_gap_m=.003)
        np.testing.assert_array_equal(full>=.003,fast>=.003)
        if np.any(full<.003):np.testing.assert_array_equal(full,fast)


def test_separated_pad_batch_returns_before_overlap_witness_work():
    from unittest.mock import Mock
    from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
    vertices=np.array([[x,y,z] for x in (-.1,.1) for y in (-.1,.1) for z in (-.1,.1)])
    hull=ConvexSeparationProbe(vertices)
    centers=np.tile([1.,1.,1.],(257,1));rotations=np.tile(np.eye(3),(257,1,1))
    expected=hull.sufficient_gaps(centers,rotations,np.full(3,.02),minimum_gap_m=.003)
    # A separated face/box axis suffices; overlap-corner construction must not run.
    hull.box_signs=Mock()
    np.testing.assert_array_equal(
        hull.sufficient_gaps(centers,rotations,np.full(3,.02),minimum_gap_m=.003),expected)
    assert hull.sufficient_gaps(np.empty((0,3)),np.empty((0,3,3)),np.full(3,.02)).shape==(0,)


def test_batched_convex_certificates_match_scalar_gaps():
    from scipy.spatial.transform import Rotation
    from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
    rng=np.random.default_rng(56)
    first=ConvexSeparationProbe(rng.normal(size=(24,3))*.04)
    second=ConvexSeparationProbe(rng.normal(size=(32,3))*.02)
    centers=rng.uniform(-.2,.2,(131,3));rotations=Rotation.random(131,random_state=rng).as_matrix()
    for margin in [.0005,.005]:
        batch=first.sufficient_convex_gaps(second,centers,rotations,minimum_gap_m=margin)
        scalar=np.array([first.sufficient_convex_gap(second,c,r,minimum_gap_m=margin)
            for c,r in zip(centers,rotations)])
        np.testing.assert_allclose(batch,scalar,rtol=0.,atol=1e-15)
        np.testing.assert_array_equal(batch>=margin,scalar>=margin)


def test_loaded_tool_batch_cache_matches_scalar_fk():
    from isaaclab_pipeline.grasp_loaded_hull import source_tool_poses
    root=ET.fromstring('''<robot name="loaded">
      <link name="root"/><link name="graspgen_base"/>
      <joint name="arm" type="revolute"><parent link="root"/><child link="graspgen_base"/>
        <origin xyz=".2 .1 .4" rpy=".1 -.2 .3"/><axis xyz="0 1 0"/></joint></robot>''')
    batch=BatchLinkPoses(root);calls=[]
    def query(names,rows):
        calls.append(len(rows))
        return batch(names,rows)
    refiner=SimpleNamespace(root=root,batch_link_poses=query)
    rows=np.linspace(-2.,2.,40)[:,None]
    expected=np.array([link_poses(root,{'arm':row[0]})['graspgen_base'] for row in rows])
    np.testing.assert_allclose(source_tool_poses(refiner,['arm'],rows),expected,atol=1e-12)
    np.testing.assert_allclose(source_tool_poses(refiner,['arm'],rows[::-1]),expected[::-1],atol=1e-12)
    assert calls==[40]


def test_ready_batch_is_not_discarded_by_expired_package_budget():
    import ast
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    tree=ast.parse((root/'isaaclab_pipeline/piper_selection_runtime.py').read_text())
    function=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef)
        and node.name=='package_planning_budget_exhausted')
    code=compile(ast.Module(body=[function],type_ignores=[]),'<package budget>','exec')
    scope=dict(ACTIVE_SCENE_NAME='conveyor',active_package_planning_started=0.,label_collection=False,
        package_planning_budget_s=3.,time=SimpleNamespace(perf_counter=lambda:4.))
    for ready in [False,True]:
        scope['self']=SimpleNamespace(tool_batch_approach_ready=lambda:ready)
        exec(code,scope)
        assert scope['package_planning_budget_exhausted']() is (not ready)


def test_expired_package_budget_stops_new_frontiers_but_keeps_the_first():
    from unittest.mock import patch
    import isaaclab_pipeline.grasp_batch_approach as batch
    calls=[]
    def chunk(adapter,names,start,pre,quats,contacts,records,obstacles,deadline):
        calls.append(len(records))
        return ([dict(row,success=False) for row in records],
            dict(trajopt_batch_calls=0,timings_s={'total':0.}))
    adapter=SimpleNamespace(check_cancel=lambda:None,batch_context=SimpleNamespace(
        args=SimpleNamespace(suction_plan_total_timeout=10.)))
    records=[dict(success=True,pair_candidates=[{}]) for _ in range(12)]
    clock=iter([0.,5.,5.,5.,5.])
    with patch.object(batch,'_prepare_package_chunk',chunk),patch.object(batch.time,'perf_counter',lambda:next(clock)):
        output,report=batch.prepare_package(adapter,['j'],None,[None]*12,[None]*12,[None]*12,records,())
    assert calls==[5]
    assert report['package_planning_budget_exhausted'] and report['package_planning_budget_s']==3.
    assert not any(row['success'] for row in output)


def test_release_gate_batch_matches_scalar_torque_region_and_opening_checks():
    import sys
    import types
    import torch
    from contextlib import contextmanager
    from unittest.mock import patch
    from isaaclab_pipeline.grasp_source_planning import JawPiperSelection
    names=tuple(f'joint{i}' for i in range(1,7))
    def fixture():
        runner=JawPiperSelection.__new__(JawPiperSelection)
        runner.release_goal_cache={}
        runner.release_check_counts=dict(queries=0,region_rejected=0,opening_rejected=0,accepted=0)
        angle=[.15];calls=[]
        @contextmanager
        def closed():
            try:yield .15
            finally:angle[0]=.15
        runner.closed_tool=closed
        runner.payload_local=np.eye(4);runner.target=dict(dimensions=[.1,.1,.1])
        runner.task=SimpleNamespace(frame=lambda:np.eye(4),hand=SimpleNamespace(set_angle=lambda x:angle.__setitem__(0,x)),
            dynamics=SimpleNamespace(static_reports=lambda rows,*args:[dict(passed=row[1]<.8) for row in rows]))
        def check(names,rows):
            calls.append(len(rows))
            return [bool(row[0]+angle[0]<.5) for row in rows]
        raw=SimpleNamespace(joint_names=names,tensor_args=SimpleNamespace(to_device=lambda rows:torch.tensor(rows)),
            motion_gen=SimpleNamespace(compute_kinematics=lambda state:SimpleNamespace(ee_pose=SimpleNamespace(
                position=state.position[:,:3],quaternion=torch.tensor([[1.,0.,0.,0.]]).repeat(len(state.position),1)))))
        runner.planner=SimpleNamespace(planner=raw,gravity_parameters={},check_states=check,
            tcp_pose=lambda names,row:(row[:3],[1.,0.,0.,0.]))
        return runner,calls
    state=types.ModuleType('curobo.types.state')
    state.JointState=SimpleNamespace(from_position=lambda position,**kwargs:SimpleNamespace(position=position))
    rows=np.zeros((5,6));rows[:,0]=[.1,.4,.2,.1,.1];rows[:,1]=[0.,0.,.9,0.,0.];rows[3,2]=2.
    scalar,scalar_calls=fixture();batch,batch_calls=fixture()
    with patch.dict(sys.modules,{'curobo.types.state':state}),patch(
            'isaaclab_pipeline.grasp_source_planning.release_center_is_safe',side_effect=lambda p,*args:p[2]<1.):
        expected=[scalar.tool_release_goal_clear(row) for row in rows]
        actual=batch.tool_release_goals_clear(rows)
    assert actual==expected==[True,False,False,False,True]
    assert len(batch_calls)<len(scalar_calls)
