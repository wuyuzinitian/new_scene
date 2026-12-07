import ast
import math
from pathlib import Path

import numpy as np
import pytest

from litearm_migration.continuous_route import continuous_route


def original_route():
    source = Path(__file__).resolve().parents[1] / 'isaaclab_pipeline/curobo_planner.py'
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('nearest_equivalent_angle', 'continuous_analytic_route')]
    namespace = dict(np=np, math=math)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['continuous_analytic_route']


@pytest.mark.parametrize('seed', range(12))
def test_same_branches_costs_wraps_and_tie_order(seed):
    rng = np.random.default_rng(seed)
    names = tuple(f'j{i}' for i in range(7))
    limits = {name: (-3.1, 3.1) for name in names}
    start = rng.uniform(-2.9, 2.9, 7)
    current = start.copy()
    layers = []
    for _ in range(14):
        current = np.clip(current + rng.normal(0., .035, 7), -3., 3.)
        values = np.vstack([current, current, current + rng.normal(0., .03, (6, 7))])
        values[2] += 2 * np.pi
        layers.append(values)
    expected = original_route()(layers, start, names, limits)
    actual = continuous_route(layers, start, names, limits)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0.)


def test_failed_empty_and_invalid_shape():
    names = ('j',)
    limits = {'j': (-1., 1.)}
    for layers in ([], [[]], [[[.8]]], [[[3.]]]):
        expected = original_route()(layers, [0.], names, limits)
        actual = continuous_route(layers, [0.], names, limits)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        continuous_route([], [0., 0.], names, limits)
