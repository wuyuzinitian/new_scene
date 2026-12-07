from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock,patch

import numpy as np
import pytest

from isaaclab_pipeline.grasp_lookahead import warm_planning_geometry


def test_geometry_warmup_populates_private_resources_without_authorizing_motion():
    future=Future()
    planner=SimpleNamespace(model_provenance={'model':'same'},check_states=Mock(return_value=[True]*64))
    resources=SimpleNamespace(planner=planner);future.set_result(resources)
    snapshot=SimpleNamespace(expected_model_provenance={'model':'same'},planner=planner,
        sync_world=Mock(),q=lambda:np.arange(6),execute=Mock(side_effect=AssertionError('No motion')))
    with patch('isaaclab_pipeline.grasp_lookahead.bind_planning_resources') as bind:
        report=warm_planning_geometry(future,snapshot)
        bind.assert_called_once_with(snapshot,resources)
    snapshot.sync_world.assert_called_once()
    snapshot.execute.assert_not_called()
    assert planner.check_states.call_args.args[1].shape==(64,6)
    assert report['world_rebound_per_real_query'] and not report['execution_authorized']


def test_geometry_warmup_rejects_mismatched_robot_model():
    future=Future();future.set_result(SimpleNamespace(planner=SimpleNamespace(model_provenance={'a':1})))
    with pytest.raises(RuntimeError,match='model differs'):
        warm_planning_geometry(future,SimpleNamespace(expected_model_provenance={'a':2}))
