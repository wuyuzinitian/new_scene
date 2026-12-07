import ast
import os
import textwrap
import xml.etree.ElementTree as ET

import numpy as np

from litearm_migration import ik_compat
from litearm_migration.assets import JOINT_NAMES, ROOT, frames
from litearm_migration.runtime_assets import URDF, joint_limits


def test_fk_chain_matches_original_tree_and_is_not_reparsed(monkeypatch):
    root = ET.parse(URDF).getroot()
    limits = joint_limits()
    rng = np.random.default_rng(42)
    rows = rng.uniform([limits[n][0] for n in JOINT_NAMES],
                       [limits[n][1] for n in JOINT_NAMES], size=(64, 7))
    expected = [frames(root, dict(zip(JOINT_NAMES, row)))['graspgen_base'] for row in rows]
    ik_compat._fk_chain.cache_clear()
    original = ET.parse
    calls = []
    def parse(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(ET, 'parse', parse)
    actual = [ik_compat.forward_suction(row) for row in rows]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-12)
    assert len(calls) == 1
    actual[0][:] = 0.
    np.testing.assert_allclose(ik_compat.forward_suction(rows[0]), expected[0], rtol=0., atol=1e-12)


def test_adapter_keeps_source_branch_scores_and_order(monkeypatch):
    monkeypatch.setenv('LITEARM_V2_BRANCH_ORDER', '1')
    tree = ast.parse((ROOT/'litearm_migration/planner.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'analytic_batch_goal_candidates')
    class Source:
        def analytic_batch_goal_candidates(self, *args):
            self.arguments = args
            return [[dict(joint_positions=[.1]*7, score=2., limit_penalty=0.),
                     dict(joint_positions=[.2]*7, score=82., limit_penalty=80.)]]
    namespace = {'Source': Source, 'os': os}
    exec('class Adapter(Source):\n'+textwrap.indent(ast.unparse(method), '    '), namespace)
    planner = namespace['Adapter']()
    args = (list(JOINT_NAMES), [0.]*7, [[0., 0., 0.]], [[1., 0., 0., 0.]])
    records = planner.analytic_batch_goal_candidates(*args)[0]
    assert planner.arguments == args
    assert [record['score'] for record in records] == [2., 82.]
    assert [record['limit_penalty'] for record in records] == [0., 80.]
    assert all(record['ik_solver'] == 'litearm_curobo_numerical_7dof' for record in records)


def test_endpoint_screen_delegates_without_duplicate_collision(monkeypatch):
    monkeypatch.setenv('LITEARM_V2_ENDPOINT_SCREEN', '1')
    tree = ast.parse((ROOT/'litearm_migration/planner.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'cartesian_line_endpoint_mask')
    class Source:
        def cartesian_line_endpoint_mask(self, *args):
            self.arguments = args
            return [True, False]
        def analytic_batch_goal_candidates(self, *args):
            raise AssertionError('Endpoint screen must not duplicate collision screening')
    namespace = {'Source': Source, 'os': os}
    exec('class Adapter(Source):\n'+textwrap.indent(ast.unparse(method), '    '), namespace)
    planner = namespace['Adapter']()
    args = (list(JOINT_NAMES), [0.]*7, [[0., 0., 0.], [0., 0., 1.]], [1., 0., 0., 0.])
    assert planner.cartesian_line_endpoint_mask(*args) == [True, False]
    assert planner.arguments == args
