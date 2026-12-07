import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.grasp_candidates import observed_sweep_support
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_route_reuse import load_selected_route, joint_boundary_matches
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class ContactSupportContract(unittest.TestCase):
    def check(self, points):
        return observed_sweep_support(np.asarray(points), [.128, 0.], [.18, .20], [.00375, .015, .035])

    def test_empty_depth_sweep_is_not_an_unknown_width_grasp(self):
        self.assertFalse(self.check([[0., 0., .26]])['supported'])
        self.assertFalse(self.check([[.15, 0., .195]])['supported'])
        self.assertFalse(self.check([[0., .02, .195]])['supported'])

    def test_one_visible_side_can_supply_support_without_requiring_hidden_side_or_normals(self):
        result = self.check([[.04, .005, .195]])
        self.assertTrue(result['supported'])
        self.assertEqual(result['observed_points'], 1)
        self.assertFalse(result['bilateral_contact_verified'])


class SelectedRouteReuseContract(unittest.TestCase):
    def test_only_exact_native_float32_conversion_is_accepted_at_boundaries(self):
        expected = np.full(6, .123456789)
        rounded = expected.astype(np.float32).astype(float)
        self.assertTrue(joint_boundary_matches(expected, rounded))
        self.assertFalse(joint_boundary_matches(expected, rounded+1e-9))
        self.assertFalse(joint_boundary_matches(expected, np.full(6, .124)))

    def fixture(self, directory):
        root = Path(directory)
        lift = np.stack([np.zeros(6), np.full(6, .12)])
        transport = np.stack([lift[-1], np.full(6, .20)])
        source = root/'loaded_transfer_preflight.npz'
        np.savez(source, lift_positions=lift, transport_positions=transport,
            predicted_object_from_tool=np.eye(4), joint_names=PIPER_ARM_JOINT_NAMES)
        report = dict(passed=True, checked_before_physical_grip=True, lift_checked=True,
            transport_checked=True, target='parcel', start_joints_rad=lift[0].tolist(),
            source_paths=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        report_path = root/'loaded_transfer_preflight.json'
        report_path.write_text(json.dumps(report))
        choice = dict(loaded_transfer_preflight=str(report_path), target=dict(name='parcel', index=0),
                      contact=SimpleNamespace(positions=np.zeros((2, 6))))
        obj = np.eye(4);obj[:3, 3] = [.35, 0., .35]
        def prepare(plan, label, parameters=None):
            plan.prepared_dynamics = {'test': True}
            return True
        task = SimpleNamespace(attached=0, cycle_dir=root, q=lambda:np.full(6, .00001),
            frame=lambda:np.eye(4), carried_pose=lambda:(obj.copy(), obj.copy(), np.eye(4)),
            assets=[SimpleNamespace(dimensions_m=(.1, .1, .1))], contact_links=('pad',),
            opening_sweep_at=Mock(return_value=dict(passed=True)),
            timing_parameters=lambda:dict(actual_payload=True), prepare_plan_timing=Mock(side_effect=prepare),
            dynamics=SimpleNamespace(model_signature='test'),
            plan_loaded_transfer=Mock(side_effect=AssertionError('No complete search during cache adoption')),
            planner=SimpleNamespace(check_source_joint_limits=Mock(return_value=dict(passed=True)),
                tcp_pose=lambda names, q:([.35, 0., .35+q[0]], [1., 0., 0., 0.]),
                check_attached_transfer=Mock(return_value=dict(passed=True))))
        return task, choice, lift, transport

    def test_source_binding_and_original_arrays_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            task, choice, lift, transport = self.fixture(directory)
            positions, boundary, _ = load_selected_route(choice, PIPER_ARM_JOINT_NAMES)
            self.assertEqual(boundary, 1)
            np.testing.assert_array_equal(positions, np.vstack([lift, transport[1:]]))
            choice['target']['name'] = 'other'
            with self.assertRaises(ValueError):
                load_selected_route(choice, PIPER_ARM_JOINT_NAMES)

    def test_modified_sources_or_selected_contact_do_not_bind(self):
        for fault in ('hash', 'contact'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                task, choice, _, _ = self.fixture(directory)
                if fault == 'hash':
                    source=Path(directory)/'loaded_transfer_preflight.npz'
                    source.write_bytes(source.read_bytes()+b'changed')
                else:
                    choice['contact'].positions[-1] = .001
                with self.assertRaises(ValueError):
                    load_selected_route(choice, PIPER_ARM_JOINT_NAMES)

    def test_actual_payload_retimes_one_combined_route_without_route_search(self):
        with tempfile.TemporaryDirectory() as directory:
            task, choice, lift, _ = self.fixture(directory)
            curve = SimpleNamespace(collision_samples=lambda:np.zeros((3, 6)))
            with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics', return_value=(curve, {})):
                result, boundary = GraspSortingTask.reuse_preflight_loaded_transfer(task, choice)
            self.assertEqual(boundary, len(lift)-1)
            np.testing.assert_array_equal(result.positions[0], task.q())
            self.assertEqual(result.velocities.shape, result.positions.shape)
            self.assertTrue(np.isfinite(result.velocities).all())
            task.plan_loaded_transfer.assert_not_called()
            task.prepare_plan_timing.assert_called_once()
            self.assertEqual(task.planner.check_attached_transfer.call_count, 2)
            self.assertTrue(json.loads((Path(directory)/'preflight_route_reuse.json').read_text())['passed'])

    def test_actual_limits_payload_opening_and_retimed_curve_remain_required(self):
        for fault in ('limits', 'payload', 'opening', 'timing', 'retimed'):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                task, choice, _, _ = self.fixture(directory)
                if fault == 'limits': task.planner.check_source_joint_limits.return_value=dict(passed=False)
                elif fault == 'payload': task.attached=1
                elif fault == 'opening': task.opening_sweep_at.return_value=dict(passed=False)
                elif fault == 'timing':
                    task.prepare_plan_timing.side_effect=None;task.prepare_plan_timing.return_value=False
                else: task.planner.check_attached_transfer.side_effect=[dict(passed=True), dict(passed=False)]
                curve = SimpleNamespace(collision_samples=lambda:np.zeros((3, 6)))
                with patch('isaaclab_pipeline.grasp_execution.reuse_prepared_dynamics', return_value=(curve, {})):
                    self.assertIsNone(GraspSortingTask.reuse_preflight_loaded_transfer(task, choice))
                task.plan_loaded_transfer.assert_not_called()
                self.assertFalse(json.loads((Path(directory)/'preflight_route_reuse.json').read_text())['passed'])


if __name__ == '__main__':
    unittest.main()
