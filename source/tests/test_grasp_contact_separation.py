import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from isaaclab_pipeline.grasp_contact_separation import active_contact_separation


class ActiveSeparationContract(unittest.TestCase):
    def test_compliant_monitor_requires_detailed_buffers_without_wrench_audit(self):
        from isaaclab_pipeline.grasp_contact_separation import detailed_contact_tracking_required
        self.assertFalse(detailed_contact_tracking_required(False,'rigid'))
        self.assertTrue(detailed_contact_tracking_required(True,'rigid'))
        self.assertTrue(detailed_contact_tracking_required(False,'spring-100k'))
        self.assertTrue(detailed_contact_tracking_required(True,'spring-100k'))
        with self.assertRaises(ValueError):
            detailed_contact_tracking_required(False,'unknown')

    def test_only_active_ranges_not_nan_or_deep_stale_capacity(self):
        result=active_contact_separation([np.nan,-.001,.0002,-1.],
            np.array([[2,0]]),np.array([[1,999]]))
        self.assertEqual(result['active_contacts'],2)
        self.assertAlmostEqual(result['maximum_penetration_m'],.001)

    def test_no_contact_has_no_fabricated_separation(self):
        result=active_contact_separation([np.nan],np.zeros((2,2),int),np.ones((2,2),int)*999)
        self.assertIsNone(result['minimum_separation_m'])
        self.assertEqual(result['maximum_penetration_m'],0.)

    def test_bad_active_data_is_rejected(self):
        for values,counts,starts in (([np.nan],[[1]],[[0]]),([0.],[[2]],[[0]]),
                ([0.],[[1.]],[[0]]),([0.],[[1]],[[-1]]),([0.],[[1]],[[0,1]])):
            with self.assertRaises(ValueError):
                active_contact_separation(values,np.asarray(counts),np.asarray(starts))

    def test_native_monitor_stops_at_bound_and_on_missing_measurement(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task=GraspSortingTask.__new__(GraspSortingTask)
            task.out=Path(directory);task.args=SimpleNamespace(physics_dt=.002)
            task.scene={};task.sim=SimpleNamespace(current_time_step_index=15)
            task.conveyor=SimpleNamespace(after_step=Mock());task.stop_arm=Mock()
            task.compliant_contact_audit=dict(ticks=0,active_contact_ticks=0,
                maximum_penetration_m=0.,maximum_allowed_penetration_m=.00375,passed=True)
            with patch('isaaclab_pipeline.grasp_contact_separation.observe_finger_separation',
                    return_value=dict(active_contacts=2,maximum_penetration_m=.001)):
                task.after_physics_step()
            self.assertEqual(task.compliant_contact_audit['active_contact_ticks'],1)
            task.stop_arm.assert_not_called()
            with patch('isaaclab_pipeline.grasp_contact_separation.observe_finger_separation',
                    return_value=dict(active_contacts=2,maximum_penetration_m=.004)):
                with self.assertRaises(RuntimeError):task.after_physics_step()
            task.stop_arm.assert_called_once()
            report=json.loads((task.out/'compliant_contact_audit.json').read_text())
            self.assertFalse(report['passed'])
            self.assertEqual(report['maximum_penetration_m'],.004)
            task.stop_arm.reset_mock()
            with patch('isaaclab_pipeline.grasp_contact_separation.observe_finger_separation',
                    side_effect=ValueError('missing sensor')):
                with self.assertRaises(ValueError):task.after_physics_step()
            task.stop_arm.assert_called_once()

    def test_rigid_default_does_not_request_extra_native_contact_data(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        task=GraspSortingTask.__new__(GraspSortingTask)
        task.compliant_contact_audit=None;task.conveyor=SimpleNamespace(after_step=Mock())
        with patch('isaaclab_pipeline.grasp_contact_separation.observe_finger_separation') as observe:
            task.after_physics_step()
        observe.assert_not_called();task.conveyor.after_step.assert_called_once()
