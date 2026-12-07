import ast
import os
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np


def test_lift_screen_delegates_once_to_v2_batch_without_full_planning(monkeypatch):
    monkeypatch.setenv('LITEARM_BATCH_LIFT_SCREEN', '1')
    # Execute the real adapter method without loading the GPU planner.
    path = Path(__file__).resolve().parents[1] / 'litearm_migration/planner.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'analytic_constant_attitude_lines')
    class Source:
        def analytic_constant_attitude_lines(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return [True, False], {'path_and_payload_checks_still_required': True}
        def plan_cartesian_line_interpolated(self, *args, **kwargs):
            raise AssertionError('Pre-screen must not perform full path planning')
    module = ast.Module(body=[ast.ClassDef(name='Adapter', bases=[ast.Name(id='Source', ctx=ast.Load())],
        keywords=[], body=[method], decorator_list=[])], type_ignores=[])
    namespace = {'Source': Source, 'os': os}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    planner = namespace['Adapter']()
    planner.calls = []
    mask, report = planner.analytic_constant_attitude_lines(['q'], [0], [[1], [2]], [1, 0, 0, 0])
    assert mask == [True, False]
    assert len(planner.calls) == 1
    assert report['path_and_payload_checks_still_required']
    assert planner.calls[0][1] == {'sample_spacing_m': .005}


def test_graph_padding_preserves_goal_order_reference_and_result_count(monkeypatch):
    from litearm_migration.native_ik import LiteArmBatchIK
    module = ModuleType('curobo.types.math')
    module.Pose = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, 'curobo.types.math', module)
    class Tensor:
        def __init__(self, value): self.value = value
        def cpu(self): return self
        def numpy(self): return self.value
    calls = []
    def solve_batch(pose, retract_config, seed_config, return_seeds):
        calls.append((pose.position.copy(), retract_config.copy()))
        count = len(pose.position)
        return SimpleNamespace(success=Tensor(np.ones((count, return_seeds), bool)),
            solution=Tensor(np.repeat(retract_config[:, None], return_seeds, axis=1)),
            position_error=Tensor(np.zeros((count, return_seeds))),
            rotation_error=Tensor(np.zeros((count, return_seeds))))
    solver = LiteArmBatchIK.__new__(LiteArmBatchIK)
    solver.batch_limit = 32
    solver.use_cuda_graph = True
    solver.lock = threading.RLock()
    solver.tensor_args = SimpleNamespace(to_device=lambda value: value)
    solver.solver = SimpleNamespace(solve_batch=solve_batch)
    poses = np.tile(np.eye(4), (35, 1, 1))
    poses[:, 0, 3] = np.arange(35)
    refs = np.repeat(np.arange(35)[:, None], 7, axis=1)
    result = solver.solve(poses, refs, return_seeds=8)
    assert [len(call[0]) for call in calls] == [32, 32]
    assert result['joints'].shape == (35, 8, 7)
    np.testing.assert_array_equal(result['joints'][:, 0], refs)
    np.testing.assert_array_equal(calls[1][0][3:], np.repeat(poses[-1:, :3, 3], 29, axis=0))
    np.testing.assert_array_equal(calls[1][1][3:], np.repeat(refs[-1:], 29, axis=0))


def test_goal_candidates_batch_collision_preserves_grouping(monkeypatch):
    import os
    import sys
    import types
    from litearm_migration import ik_compat
    rows = [[[.1]*7, [.2]*7], [], [[.3]*7]]
    monkeypatch.setattr(ik_compat, 'inverse_suction_batch', lambda *args: rows)
    path = Path(__file__).resolve().parents[1] / 'litearm_migration/planner.py'
    cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'analytic_batch_goal_candidates')
    source_path = path.parent.parent / 'isaaclab_pipeline/curobo_planner.py'
    source_cls = next(n for n in ast.parse(source_path.read_text()).body
                      if isinstance(n, ast.ClassDef) and n.name == 'Ur10CuroboPlanner')
    source_method = next(n for n in source_cls.body if isinstance(n, ast.FunctionDef)
                         and n.name == method.name)
    source_method.decorator_list = []
    module = ast.Module(body=[
        ast.ClassDef(name='Source', bases=[], keywords=[], body=[source_method], decorator_list=[]),
        ast.ClassDef(name='Adapter', bases=[ast.Name(id='Source', ctx=ast.Load())], keywords=[],
        body=[method], decorator_list=[])], type_ignores=[])
    monkeypatch.setitem(sys.modules, 'isaaclab_pipeline.piper_analytic_ik', ik_compat)
    monkeypatch.delenv('LITEARM_V2_BRANCH_ORDER', raising=False)
    namespace = {'np': np, 'os': os, 'nearest_equivalent_angle': lambda value, *_: value,
                 '__name__': 'litearm_migration.planner', '__package__': 'litearm_migration'}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    planner = namespace['Adapter']()
    names = ['q'+str(i) for i in range(7)]
    planner.robot_family = 'piper'
    planner.joint_names = names
    reference = types.SimpleNamespace(detach=lambda: types.SimpleNamespace(
        cpu=lambda: types.SimpleNamespace(numpy=lambda: np.zeros(7))))
    planner.joint_state = lambda *args: types.SimpleNamespace(position=[reference])
    planner.joint_limits = {name: (-1, 1) for name in names}
    calls = []
    def check(joints, states):
        calls.append(states)
        return np.array([True, False, True])
    planner.check_states = check
    result = planner.analytic_batch_goal_candidates(names, [0]*7, [[0]*3]*3, [[1, 0, 0, 0]]*3)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], rows[0] + rows[2])
    assert [len(row) for row in result] == [1, 0, 1]
    assert result[2][0]['joint_positions'] == [.3]*7


def test_belt_cache_returns_copies_and_invalidates_on_asset_change(monkeypatch, tmp_path):
    from litearm_migration import workspace
    path = tmp_path / 'urdf/conveyor_scene.urdf'
    path.parent.mkdir()
    def asset(width):
        return f'<robot name="test"><link name="placement_belt"><visual><geometry><box size="1 {width} .01"/></geometry></visual></link></robot>'
    path.write_text(asset('.3'))
    monkeypatch.setattr(workspace, 'OUTPUT', tmp_path)
    workspace._belt_geometry.cache_clear()
    pose, size = workspace.belt_geometry('placement_belt')
    pose[0, 3] = 99
    size[1] = 99
    again, dims = workspace.belt_geometry('placement_belt')
    assert again[0, 3] == 0 and dims[1] == .3
    assert workspace._belt_geometry.cache_info().misses == 1
    path.write_text(asset('.45'))
    assert workspace.belt_geometry('placement_belt')[1][1] == .45
    assert workspace._belt_geometry.cache_info().misses == 2


def test_fixed_base_prefilter_matches_original_exact_predicate():
    from litearm_migration.fixed_mount import fixed_center_mask
    rng = np.random.default_rng(42)
    centers = rng.uniform(-.1, .1, (37, 3))
    balls = rng.uniform(-1, 1, (19, 971, 4))
    balls[:, :37, :3] = centers
    balls[:, 37:74, :3] = centers + 1e-7
    balls[:, 74:111, :3] = centers - .99e-7
    expected = np.any(np.all(abs(balls[..., None, :3]-centers) < 1e-7, axis=-1), axis=-1)
    np.testing.assert_array_equal(fixed_center_mask(balls, centers), expected)
