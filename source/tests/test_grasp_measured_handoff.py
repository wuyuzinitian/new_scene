from concurrent.futures import Future
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np

from isaaclab_pipeline.piper_selection_runtime import measured_piper_lift_handoff
from isaaclab_pipeline.grasp_source_planning import (LearnedCandidate,JawPiperSelection,
    jaw_lift_displacement_candidates)
from isaaclab_pipeline.lookahead import ProgressiveLoadedHint


class MeasuredSourceHandoff(unittest.TestCase):
    def runner(self):
        return SimpleNamespace(tool_fixed_drop_option=lambda option:dict(option,
            release_position=[.4,-.2,option['release_position'][2]]),
            tool_lift_displacement_candidates=jaw_lift_displacement_candidates)

    def test_three_dimensional_selected_delta_is_not_replaced_with_vertical_length(self):
        measured=np.array([.1,.2,.3]);delta=np.array([.08,-.04,.11]);normal=np.array([0.,0.,1.])
        before=delta.copy();runner=self.runner()
        with tempfile.TemporaryDirectory() as directory:
            result=measured_piper_lift_handoff(runner,measured,measured+delta+.001,
                delta,normal,None,'parcel',Path(directory))
        np.testing.assert_allclose(result['lift_position'],measured+delta)
        np.testing.assert_array_equal(delta,before)
        expected=[]
        for _,direction in jaw_lift_displacement_candidates(normal,
                transport_direction=np.array([.4,-.2,.3])-measured):
            point=measured+direction
            if not any(np.allclose(point,old,atol=1e-6,rtol=0.) for old in [measured+delta,*expected]):
                expected.append(point)
        np.testing.assert_allclose(result['lift_position_alternatives'],expected)
        self.assertIsNone(result['prepared_route'])

    def test_pending_hint_is_forwarded_without_blocking(self):
        future=Mock();future.done.return_value=False
        future.result.side_effect=AssertionError('Pending hint must not be awaited')
        with tempfile.TemporaryDirectory() as directory:
            result=measured_piper_lift_handoff(self.runner(),np.zeros(3),np.array([0,0,.11]),
                np.array([0,0,.11]),np.array([0.,0.,1.]),future,'parcel',Path(directory))
        future.result.assert_not_called()
        self.assertIs(result['prepared_route_future'],future)

    def test_ready_initial_hint_retains_final_refinement_future_for_actual_binding(self):
        initial=Future();final=Future();route=dict(target='parcel',preparation={})
        initial.set_result(dict(ok=True,target='parcel',hint_stage='initial',
            prepared_route=route,lift_delta_m=[.05,0.,.12]))
        hint=ProgressiveLoadedHint(final,initial)
        with tempfile.TemporaryDirectory() as directory:
            result=measured_piper_lift_handoff(self.runner(),np.zeros(3),np.array([0,0,.11]),
                np.array([0,0,.11]),np.array([0.,0.,1.]),hint,'parcel',Path(directory))
        self.assertEqual(result['prepared_route'],route)
        self.assertIs(result['prepared_route_future'],final)
        self.assertFalse(final.done())

    def test_cached_raw_orientation_is_computed_once_without_pose_mutation(self):
        candidate=LearnedCandidate(0,.9,np.eye(4),'parcel',{},dict(supported=True),{})
        with patch('isaaclab_pipeline.grasp_source_planning.matrix_to_quat_wxyz',
                return_value=np.array([1.,0.,0.,0.])) as quaternion:
            first=candidate.orientations_wxyz
            self.assertIs(candidate.orientations_wxyz,first)
        quaternion.assert_called_once();np.testing.assert_array_equal(candidate.pose,np.eye(4))

    def test_identical_observed_support_is_deferred_until_source_reachability_boundary(self):
        candidate=LearnedCandidate(0,.9,np.eye(4),'parcel',{},dict(supported=None),{})
        runner=JawPiperSelection.__new__(JawPiperSelection)
        points=np.arange(36,dtype=float).reshape(12,3)*.001
        runner.target_contexts={'parcel':dict(points=points)}
        runner.task=SimpleNamespace(jaw_gaps=[.128,0.],pad_z_centers=[.18,.2],pad_half_extents=[.004,.015,.035])
        runner.args=SimpleNamespace(max_grasp_width=.128);runner.tool_records=[]
        with patch('isaaclab_pipeline.grasp_source_planning.observed_sweep_support',
                return_value=dict(supported=True,evidence='same')) as support:
            support.assert_not_called()
            self.assertTrue(runner.tool_candidate_quality(candidate))
            self.assertTrue(runner.tool_candidate_quality(candidate))
        support.assert_called_once();np.testing.assert_array_equal(support.call_args.args[0],points)


if __name__=='__main__':unittest.main()
