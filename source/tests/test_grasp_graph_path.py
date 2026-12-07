from threading import RLock
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
import torch
from isaaclab_pipeline.grasp_graph_path import graph_joint_path


class GraphPathTests(unittest.TestCase):
    def planner(self):
        names=tuple(f'j{i}' for i in range(6))
        values=np.linspace(np.zeros(6),np.full(6,.1),96)
        result=SimpleNamespace(success=torch.tensor([True]),path_buffer_last_tstep=[96],
            interpolated_plan=SimpleNamespace(position=torch.tensor(values[None],dtype=torch.float32)))
        return names,SimpleNamespace(_motion_gen_lock=RLock(),joint_names=names,
            check_state=Mock(return_value=(True,None)),
            joint_state=lambda n,q:SimpleNamespace(position=torch.tensor(np.asarray(q)[None])),
            motion_gen=SimpleNamespace(graph_search=Mock(return_value=result),
                graph_planner=SimpleNamespace(reset_buffer=Mock())),
            check_source_joint_limits=Mock(return_value=dict(passed=True)),
            check_states=Mock(side_effect=lambda names,rows:[True]*len(rows)))

    def test_graph_source_has_exact_endpoints_and_strict_curve_check(self):
        names,planner=self.planner()
        start=np.zeros(6);goal=np.full(6,.1)
        plan=graph_joint_path(planner,names,start,goal)
        self.assertTrue(plan.success)
        np.testing.assert_array_equal(plan.positions[0],start)
        np.testing.assert_array_equal(plan.positions[-1],goal)
        planner.check_states.assert_called_once()
        planner.check_source_joint_limits.assert_called_once()
        self.assertEqual(planner.motion_gen.graph_search.call_args.kwargs['interpolation_steps'],96)
        planner.motion_gen.graph_planner.reset_buffer.assert_called_once_with()

    def test_colliding_cubic_is_never_returned_for_execution(self):
        names,planner=self.planner()
        planner.check_states.side_effect=lambda names,rows:[False]*len(rows)
        plan=graph_joint_path(planner,names,np.zeros(6),np.full(6,.1))
        self.assertFalse(plan.success)
        self.assertEqual(plan.status,'GRAPH_SOURCE_CUBIC_COLLISION')

    def test_invalid_start_skips_graph_search(self):
        names,planner=self.planner();planner.check_state.return_value=(False,'collision')
        self.assertFalse(graph_joint_path(planner,names,np.zeros(6),np.ones(6)).success)
        planner.motion_gen.graph_search.assert_not_called()
        planner.motion_gen.graph_planner.reset_buffer.assert_not_called()

    def test_each_independent_query_resets_previous_hand_payload_graph(self):
        names,planner=self.planner()
        for _ in range(2):
            self.assertTrue(graph_joint_path(planner,names,np.zeros(6),np.full(6,.1)).success)
        self.assertEqual(planner.motion_gen.graph_planner.reset_buffer.call_count,2)
