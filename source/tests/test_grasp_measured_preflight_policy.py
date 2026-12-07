from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from isaaclab_pipeline.grasp_source_planning import JawPiperSelection,predicted_grip_gates_enabled
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class MeasuredPreflightPolicyTests(unittest.TestCase):
    def test_predicted_closed_state_cannot_reject_default_candidate(self):
        task=SimpleNamespace(screen_predicted_payload=Mock(side_effect=AssertionError('prediction gate called')),
            dynamics=SimpleNamespace(static_reports=Mock(side_effect=AssertionError('prediction torque gate called'))))
        candidate=SimpleNamespace(source_index=7,target_name='parcel',
            geometry=dict(width_source='observed',contact_aperture_m=.07))
        runner=SimpleNamespace(task=task,args=SimpleNamespace(),closed_payload_checks={},tool_records=[],
            target_contexts={'parcel':dict(target=dict(name='parcel'))})
        report=JawPiperSelection.closed_payload_eligibility(runner,candidate,np.zeros(6))
        self.assertTrue(report['skipped']);self.assertTrue(report['actual_loaded_route_required'])
        task.screen_predicted_payload.assert_not_called();task.dynamics.static_reports.assert_not_called()

    def test_defer_is_unverified_hint_and_keeps_world_up_lift_in_rotated_base(self):
        frame=np.eye(4);frame[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
        runner=SimpleNamespace(task=SimpleNamespace(frame=lambda:frame),args=SimpleNamespace(lift_rise_m=.12))
        attempt={}
        self.assertTrue(JawPiperSelection.tool_defer_loaded_preflight(runner,None,'parcel',None,attempt))
        self.assertTrue(attempt['actual_loaded_route_required'])
        self.assertFalse(attempt['physical_grip_verified'])
        self.assertIsNone(attempt['short_lift_validation_success'])
        np.testing.assert_allclose(frame[:3,:3]@attempt['planned_lift_delta_m'],[0.,0.,.12])

    def test_legacy_or_explicit_precommit_requires_predicted_preflight(self):
        for values in (dict(strict_predicted_grip_preflight=True),dict(piper_precommit_delivery=True)):
            runner=SimpleNamespace(args=SimpleNamespace(**values))
            self.assertTrue(predicted_grip_gates_enabled(runner))
            self.assertFalse(JawPiperSelection.tool_defer_loaded_preflight(runner,None,'parcel',None,{}))

    def test_nonphysical_path_length_cutoff_removed_but_invalid_geometry_rejected(self):
        runner=SimpleNamespace(args=SimpleNamespace())
        self.assertTrue(JawPiperSelection.tool_pregrasp_path_acceptable(runner,dict(path_length_m=2.)))
        for value in (float('nan'),-1.):
            self.assertFalse(JawPiperSelection.tool_pregrasp_path_acceptable(runner,dict(path_length_m=value)))
        runner.args.strict_predicted_grip_preflight=True
        self.assertFalse(JawPiperSelection.tool_pregrasp_path_acceptable(runner,dict(path_length_m=2.)))

    def test_shutdown_without_optional_lookahead_cancel_still_closes_workers(self):
        cancel=Mock()
        task=SimpleNamespace(loaded_hint_requests=[],compliant_contact_audit=None,
            lookahead_requests=[{},dict(planning_cancel=cancel)],
            foreground_executor=None,planning_executor=None,executor=Mock(),worker=Mock(),dynamics=Mock())
        GraspSortingTask.close(task)
        cancel.set.assert_called_once();task.executor.shutdown.assert_called_once_with(wait=True)
        task.worker.close.assert_called_once();task.dynamics.close.assert_called_once()
