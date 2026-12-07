import unittest
import numpy as np
import torch
from types import SimpleNamespace
from unittest.mock import Mock,patch
from isaaclab_pipeline.grasp_surface_alignment import surface_alignment_goal,align_loaded_tip_source
from isaaclab_pipeline.geometry import quat_wxyz_to_matrix


class SurfaceAlignmentContract(unittest.TestCase):
    def fixture(self):
        task=SimpleNamespace(args=SimpleNamespace(top_drag_contact_load_feedforward=True),
            frame=lambda:np.eye(4),sync_world=Mock(),
            scene={'finger_contacts':SimpleNamespace(data=SimpleNamespace(
                net_forces_w=torch.tensor([[[.08,0.,-8.],[.08,0.,-8.]]])))},
            planner=SimpleNamespace(enable_obstacle=Mock(),
                plan_cartesian_line_interpolated=Mock(return_value=SimpleNamespace(success=True))))
        state=dict(hand_angle=.66,joints=np.zeros(6),position=np.asarray([.3,.2,.4]),
            quaternion=np.asarray([1.,0.,0.,0.]))
        return task,state

    def test_already_aligned_contact_does_not_fabricate_a_motion_path(self):
        task,state=self.fixture();task.scene['finger_contacts'].data.net_forces_w[:,:,0]=0.
        with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',return_value=state):
            result=align_loaded_tip_source(task,{},dict(name='parcel'),Mock(),{})
        self.assertTrue(result['alignment_not_needed'])
        task.planner.plan_cartesian_line_interpolated.assert_not_called()

    def test_checked_source_keeps_collision_scope_and_shared_load_budget(self):
        task,state=self.fixture();event=dict(normal_target_n=8.)
        with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',return_value=state), \
                patch('isaaclab_pipeline.grasp_contact_feedforward.capture_contact_load',
                    return_value=dict(wrench_robot=np.arange(6))) as capture, \
                patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase',
                    return_value=dict(reason='completed')) as execute:
            result=align_loaded_tip_source(task,dict(allowed_contact_links=['rubber']),dict(name='parcel'),Mock(),event)
        self.assertEqual(result['reason'],'completed');capture.assert_called_once()
        self.assertEqual(task.planner.enable_obstacle.call_args_list[-1].args,('parcel',True))
        self.assertEqual(execute.call_args.args[4],['rubber'])
        self.assertTrue(execute.call_args.kwargs['reserve_gravity_effort'])
        np.testing.assert_array_equal(execute.call_args.kwargs['captured_contact_wrench_robot'],np.arange(6))

    def test_planning_exception_restores_target_and_never_executes(self):
        task,state=self.fixture();task.planner.plan_cartesian_line_interpolated.side_effect=RuntimeError('IK')
        with patch('isaaclab_pipeline.grasp_top_drag.measured_tip_reference',return_value=state), \
                patch('isaaclab_pipeline.grasp_top_drag.execute_top_drag_phase') as execute:
            with self.assertRaises(RuntimeError):
                align_loaded_tip_source(task,{},dict(name='parcel'),Mock(),{})
        self.assertEqual(task.planner.enable_obstacle.call_args_list[-1].args,('parcel',True))
        execute.assert_not_called()

    def test_alignment_preserves_measured_pivot_and_uses_contact_normal(self):
        position=np.asarray([.3,.2,.4]);pivot=np.asarray([0.,0.,.235])
        normal=np.asarray([np.sin(.02),0.,-np.cos(.02)])
        goal=surface_alignment_goal(position,[1.,0.,0.,0.],pivot,[normal*8.,normal*8.])
        target=quat_wxyz_to_matrix(goal['quaternion_wxyz'])
        np.testing.assert_allclose(-target[:,2],normal,atol=1.e-10)
        np.testing.assert_allclose(goal['position']+target@pivot,position+pivot,atol=1.e-10)
        self.assertLessEqual(goal['commanded_rotation_rad'],np.deg2rad(2.))

    def test_large_but_consistent_error_is_bounded_not_an_unlimited_rotation(self):
        angle=np.deg2rad(4.);normal=[np.sin(angle),0.,-np.cos(angle)]
        goal=surface_alignment_goal([0.,0.,0.],[1.,0.,0.,0.],[0.,0.,.235],[normal,normal])
        self.assertAlmostEqual(goal['commanded_rotation_rad'],np.deg2rad(2.))

    def test_missing_or_unrelated_contact_is_rejected(self):
        for force in ([[0.,0.,0.]]*2,[[1.,0.,0.]]*2,[[0.,0.,float('nan')]]*2):
            with self.assertRaises(ValueError):
                surface_alignment_goal([0.,0.,0.],[1.,0.,0.,0.],[0.,0.,.235],force)
