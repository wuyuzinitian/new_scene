import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import tempfile
from unittest.mock import patch
import numpy as np

from isaaclab_pipeline.grasp_branch_ranking import order_tcp_paths,remap_branch_diagnostics
from isaaclab_pipeline.graspnet_perception import associate_contacts,GraspNetPerception
from isaaclab_pipeline.graspnet_observed_filter import observed_collision_mask


class GraspNetBackendTests(unittest.TestCase):
    def test_native_filter_uses_measured_cloud_and_native_axes_and_widths(self):
        detector=Mock();detector.detect.return_value=np.array([False,True])
        factory=Mock(return_value=detector)
        poses=np.repeat(np.eye(4)[None],2,axis=0);poses[:,0,3]=[.1,.2]
        points=np.array([[0.,0.,1.]])
        result=observed_collision_mask('/unused',points,poses,[.08,.09],[.01,.04],detector_type=factory)
        np.testing.assert_array_equal(result,[False,True]);np.testing.assert_array_equal(factory.call_args.args[0],points)
        group=detector.detect.call_args.args[0]
        np.testing.assert_allclose(group.widths,[.08,.09]);np.testing.assert_allclose(group.translations[:,0],[.1,.2])
        self.assertEqual(detector.detect.call_args.kwargs,dict(approach_dist=.05,collision_thresh=.01))

    def test_shortest_tcp_path_not_first_joint_branch(self):
        order,lengths=order_tcp_paths([[[0,0,0],[0,2,0],[1,0,0]],[[0,0,0],[.5,0,0],[1,0,0]]])
        np.testing.assert_array_equal(order,[1,0]);self.assertAlmostEqual(lengths[1],1.)

    def test_contact_pair_index_remapped_to_original_branch(self):
        records=[dict(candidate_index=0,collision_free=True),dict(selected_candidate_index=1)]
        result=remap_branch_diagnostics(records,[2,0,1])
        self.assertEqual(result,[dict(candidate_index=2,collision_free=True),dict(selected_candidate_index=0)])
        self.assertEqual(records[1]['selected_candidate_index'],1)

    def test_same_sam_pixel_association_and_unobserved_rejection(self):
        frame=dict(points_camera=np.array([[0.,0.,1.],[.1,0.,1.]]),pixels=np.array([[0,0],[1,0]]),
            unique=[0,1],indices=[0,1],masks=np.array([[[True,False]],[[False,True]]]))
        masks,ranks=associate_contacts([[0,0,1],[.1,0,1],[0,0,1.1]],frame)
        np.testing.assert_array_equal(masks,[0,1,-1]);np.testing.assert_array_equal(ranks,[0,1,-1])

    def test_overlap_uses_ranked_distinct_instance_not_gt_box(self):
        frame=dict(points_camera=np.array([[0.,0.,1.]]),pixels=np.array([[0,0]]),
            unique=[1,0],indices=[0,1],masks=np.ones((2,1,1),dtype=bool))
        masks,ranks=associate_contacts([[0,0,1]],frame)
        np.testing.assert_array_equal(masks,[1]);np.testing.assert_array_equal(ranks,[0])

    def test_persistent_scene_result_reused_and_native_predictions_retained(self):
        frame=dict(points_camera=np.array([[0.,0.,1.],[.01,0.,1.]]),
            points_robot=np.array([[0.,0.,1.],[.01,0.,1.]]),pixels=np.array([[0,0],[1,0]]),
            unique=[0],indices=[0],masks=np.ones((1,1,2),dtype=bool),sam_scores=np.array([.9]),
            source_request_id='capture',heights=[1.],instance_support=[],geometry_wall=.01,sam_timings={})
        native=np.eye(4)[None];native[0,:3,3]=[0,0,.78125]
        result=(native,np.array([.8]),np.array([.08]),np.array([.04]),20000,np.array([[0,0,.78125]]))
        engine=GraspNetPerception.__new__(GraspNetPerception)
        engine.scene_scale=.78125;engine.tool_tip_depth=.2119631043025199
        engine.native_filter=False
        engine.last_model_key=None;engine.last_prediction=None;engine.checkpoints={}
        engine.model=SimpleNamespace(predict=Mock(return_value=result))
        engine.sam=SimpleNamespace(ready=dict(pid=123))
        engine.observations=SimpleNamespace(prepare=Mock(return_value=(frame,True,'key')))
        with tempfile.TemporaryDirectory() as directory:
            request=dict(id='first',out_dir=str(Path(directory)/'first'),predict_all_instances=True,
                camera_to_robot=dict(translation_m=[0,0,0],quaternion_xyzw=[0,0,0,1]))
            first=engine.process(request)
            second=engine.process(dict(request,id='second',out_dir=str(Path(directory)/'second')))
            self.assertFalse(first['metadata']['scene_model_cache_hit'])
            self.assertTrue(second['metadata']['scene_model_cache_hit']);engine.model.predict.assert_called_once()
            with np.load(Path(request['out_dir'])/'graspnet_model_predictions.npz') as data:
                np.testing.assert_array_equal(data['poses_native_model_m'],native)
                self.assertAlmostEqual(data['predicted_widths_m'][0],.1024)
            with np.load(first['predictions']) as data:
                self.assertEqual(data['poses_robot_m'].shape,(1,4,4))
                np.testing.assert_allclose(data['poses_robot_m'][0,:3,3],[.0512-engine.tool_tip_depth,0,1.])
            self.assertFalse(first['metadata']['gt_used'])
        np.testing.assert_array_equal(frame['points_camera'],[[0,0,1],[.01,0,1]])

    def test_branch_ranking_keeps_pregrasp_and_contact_pair_identity(self):
        from isaaclab_pipeline.grasp_source_planning import JawCollisionAdapter
        from isaaclab_pipeline.curobo_planner import PlannedTrajectory
        goals=[np.full(6,i) for i in range(3)]
        plan=PlannedTrajectory(True,'checked',tuple(f'joint{i}' for i in range(1,7)),
            positions=np.array([np.zeros(6),goals[2]]),selected_goal=goals[2],
            ik_candidates=[dict(candidate_index=0,collision_free=True),dict(selected_candidate_index=0)])
        raw=SimpleNamespace(plan_joint_goal_candidates_interpolated=Mock(return_value=plan))
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=()),'parcel')
        adapter.prefer_direct_grasp_branches=True
        with patch('isaaclab_pipeline.grasp_branch_ranking.rank_direct_branches',
                return_value=(np.array([2,0,1]),{})):
            output=adapter.plan_joint_goal_candidates_interpolated(list(plan.joint_names),np.zeros(6),goals)
        self.assertEqual(output.ik_candidates[-1]['selected_candidate_index'],2)
        np.testing.assert_array_equal(raw.plan_joint_goal_candidates_interpolated.call_args.args[2][0],goals[2])
        self.assertFalse(hasattr(raw,'prefer_direct_grasp_branches'))
