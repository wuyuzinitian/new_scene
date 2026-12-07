import tempfile
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_candidates import insertion_backoffs
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_perception import retained_prediction_indices
from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline.curobo_planner import PlannedTrajectory
from isaaclab_pipeline.piper_asset import PIPER_ARM_JOINT_NAMES


class OriginalPredictionContract(unittest.TestCase):
    def test_production_defaults_are_original_predictions_and_encoder_closure(self):
        path=Path(__file__).resolve().parents[1]/'isaaclab_pipeline/run_grasp_sort.py'
        defaults={}
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument':
                if node.args and isinstance(node.args[0],ast.Constant):
                    for key in node.keywords:
                        if key.arg=='default' and isinstance(key.value,ast.Constant):
                            defaults[node.args[0].value]=key.value.value
        self.assertEqual(defaults['--grasp-insertion-mode'],'original')
        self.assertEqual(defaults['--grasp-ranking'],'learned')
        self.assertEqual(defaults['--contact-policy'],'gripper-state')

    def test_no_width_filter_nms_or_candidate_cap_in_original_mode(self):
        poses=np.repeat(np.eye(4)[None],3,axis=0)
        scores=np.array([.8,.9,.7]);saved=poses.copy()
        widths=np.array([.2,np.inf,.04])
        keep=retained_prediction_indices(poses,scores,widths,.128,original=True,limit=1)
        np.testing.assert_array_equal(keep,[1,0,2])
        np.testing.assert_array_equal(poses,saved)
        np.testing.assert_array_equal(retained_prediction_indices(poses,scores,widths,.128),[2])

    def test_only_nonfinite_model_outputs_are_removed(self):
        poses=np.repeat(np.eye(4)[None],3,axis=0);poses[1,0,0]=np.nan
        keep=retained_prediction_indices(poses,np.array([.9,.8,np.nan]),np.full(3,np.inf),.128,original=True)
        np.testing.assert_array_equal(keep,[0])
        self.assertEqual(insertion_backoffs('original'),(0.,))

    def test_selector_queries_exact_original_orientations_without_visible_width_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);poses=np.repeat(np.eye(4)[None],2,axis=0)
            poses[0,:3,3]=[.01,0.,0.]
            poses[0,:3,:3]=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
            np.savez(root/'predictions.npz',poses_robot_m=poses,poses_camera_m=poses,scores=[.8,.9])
            np.savez(root/'observed_instances.npz',masks=np.ones((1,1,1),dtype=bool),
                target_mask_index=0,pixels=np.zeros((12,2),dtype=int),
                points_robot_m=np.tile([0.,0.,.195],(12,1)))
            box=dict(index=0,name='parcel',center=[0.,0.,.195],dimensions=[.1]*3)
            planner=SimpleNamespace(check_state=lambda *args:(True,'clear'),enable_obstacle=Mock(),
                analytic_batch_goal_candidates=Mock(side_effect=lambda names,q,pre,quats:[[] for _ in pre]))
            task=SimpleNamespace(args=SimpleNamespace(max_grasp_width=.128,grasp_ranking='learned',
                grasp_insertion_mode='original'),finished=set(),deferred=set(),failed_poses=[],
                contact_refinements={0:dict(pose=np.eye(4),score=1.)},
                sync_world=lambda:[box],boxes=lambda:[box],frame=lambda:np.eye(4),q=lambda:np.zeros(6),
                cycle_dir=root,planner=planner,hand_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                jaw_angles=[0., .7],jaw_gaps=[.128, 0.],pad_z_centers=[.18, .20],
                pad_half_extents=[.00375, .015, .035])
            with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',return_value=None) as width,\
                 patch('isaaclab_pipeline.grasp_execution.gravity_stability_utility') as utility,\
                 patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                result=GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                    metadata=dict(selected_instance_rank=0)))
            self.assertIsNone(result)
            args=planner.analytic_batch_goal_candidates.call_args.args
            ordered=poses[[1,0]]
            np.testing.assert_allclose(args[2],ordered[:,:3,3]-.015*ordered[:,:3,2])
            np.testing.assert_allclose([quat_wxyz_to_matrix(q) for q in args[3]],ordered[:,:3,:3],atol=1e-12)
            self.assertEqual(len(args[2]),2)
            width.assert_not_called()
            utility.assert_not_called()
            planner.enable_obstacle.assert_called_with('parcel',True)

    def test_original_width_is_solved_once_after_contact_and_reused_across_ik_branches(self):
        for observed in (None,dict(observed_width_m=.06,contact_aperture_m=.08,
                                  width_source='observed_partial_surface_quantiles')):
            with self.subTest(observed=observed),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);poses=np.repeat(np.eye(4)[None],2,axis=0)
                np.savez(root/'predictions.npz',poses_robot_m=poses,poses_camera_m=poses,scores=[.8,.9])
                np.savez(root/'observed_instances.npz',masks=np.ones((1,1,1),dtype=bool),
                    target_mask_index=0,pixels=np.zeros((12,2),dtype=int),
                    points_robot_m=np.tile([0.,0.,.195],(12,1)))
                box=dict(index=0,name='parcel',center=[0.,0.,.195],dimensions=[.1]*3)
                plan=PlannedTrajectory(True,'checked',tuple(PIPER_ARM_JOINT_NAMES),
                    positions=np.stack((np.zeros(6),np.full(6,.01))))
                branches=[dict(joint_positions=np.zeros(6)),dict(joint_positions=np.full(6,.1))]
                planner=SimpleNamespace(check_state=lambda *args:(True,'clear'),enable_obstacle=Mock(),
                    analytic_batch_goal_candidates=Mock(return_value=[branches,[]]),
                    plan_cartesian_line_interpolated=Mock(return_value=plan),
                    check_states=lambda names,rows:np.ones(len(rows),dtype=bool))
                task=SimpleNamespace(args=SimpleNamespace(max_grasp_width=.128,grasp_ranking='learned',
                    grasp_insertion_mode='original'),finished=set(),deferred=set(),failed_poses=[],
                    contact_refinements={},sync_world=lambda:[box],boxes=lambda:[box],
                    frame=lambda:np.eye(4),q=lambda:np.zeros(6),cycle_dir=root,planner=planner,
                    hand_ids=[0],robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                    jaw_angles=[0.,.7],jaw_gaps=[.128,0.],pad_z_centers=[.18,.20],
                    pad_half_extents=[.00375,.015,.035],
                    closing_sweep_clear=Mock(return_value=(True,[])),
                    screen_predicted_payload=Mock(return_value=dict(passed=True)),
                    predicted_grasp_timing=Mock(return_value={}),
                    dynamics=SimpleNamespace(static_reports=lambda *args:[dict(passed=True)]),
                    joint_path=Mock(return_value=plan),
                    preflight_loaded_transfer=Mock(side_effect=[(False,'blocked'),(True,'checked')]))
                with patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',return_value=observed) as width,\
                     patch('isaaclab_pipeline.grasp_execution.unloaded_curve_clear',return_value=True),\
                     patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                    result=GraspSortingTask.select(task,dict(predictions=str(root/'predictions.npz'),
                        metadata=dict(selected_instance_rank=0)))
                self.assertEqual(width.call_count,1)
                self.assertEqual(task.closing_sweep_clear.call_count,2)
                self.assertEqual(result['candidate'],1)
                self.assertEqual(result['width'],.128 if observed is None else .08)
                np.testing.assert_array_equal(result['pose'],poses[1])
                self.assertTrue(result['original_prediction_preserved'])
                self.assertTrue(np.isfinite(result['observed_gravity_lever_m']))
                with np.load(root/'predictions.npz') as saved:
                    np.testing.assert_array_equal(saved['poses_robot_m'],poses)
