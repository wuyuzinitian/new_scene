import copy
from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_perception import GraspPerception,infer_instance_batches
from isaaclab_pipeline.grasp_scene_candidates import observed_candidate_contexts,observed_pixel_selection,observed_collision_identity
from isaaclab_pipeline.grasp_lookahead import plan_next_snapshot
from isaaclab_pipeline.grasp_source_planning import JawCollisionAdapter,JawPiperSelection,LearnedCandidate


class SceneBatchContract(unittest.TestCase):
    def test_partial_surface_identity_is_not_the_nearest_neighbor_center(self):
        points=np.array([[.099,0.,.01],[.099,.002,.012],[.099,-.002,.008]])
        own=dict(index=0,name='observed',center=[0.,0.,0.],dimensions=[.2,.1,.1])
        neighbor=dict(index=1,name='neighbor',center=[.13,0.,0.],dimensions=[.02,.1,.1])
        self.assertLess(np.linalg.norm(points.mean(0)-neighbor['center']),np.linalg.norm(points.mean(0)-own['center']))
        self.assertEqual(observed_collision_identity(points,[neighbor,own])['name'],'observed')

    def test_identity_uses_oriented_not_axis_aligned_collision_body(self):
        from scipy.spatial.transform import Rotation
        rotation=Rotation.from_euler('z',np.pi/4)
        own=dict(index=0,name='own',center=[0.,0.,0.],dimensions=[.3,.02,.02],
            quaternion_wxyz=np.roll(rotation.as_quat(),1))
        points=np.array([[.14,0.,0.],[.14,.001,0.],[.14,-.001,0.]])@rotation.as_matrix().T
        neighbor=dict(index=1,name='nearby',center=points.mean(0)+[.015,0.,0.],dimensions=[.01]*3)
        self.assertEqual(observed_collision_identity(points,[neighbor,own])['name'],'own')

    def test_identity_does_not_modify_observations_or_filter_model_outputs(self):
        points=np.array([[0.,0.,.1],[.01,0.,.1]]);before=points.copy()
        self.assertIsNone(observed_collision_identity(points,[]))
        np.testing.assert_array_equal(points,before)
        with self.assertRaises(ValueError):observed_collision_identity(np.full((2,3),np.nan),[])

    def test_model_batches_are_bounded_and_raw_outputs_are_not_edited(self):
        output=object();sampler=SimpleNamespace(run_inference_batch=Mock(
            side_effect=lambda batch,*args,**kwargs:[output]*len(batch)),
            run_inference=Mock(side_effect=AssertionError('CUDA scalar sort path must not run')))
        clouds=[np.full((4,3),i,dtype=np.float32) for i in range(5)]
        self.assertEqual(infer_instance_batches(sampler,'model',clouds,32,batch_size=2),[output]*5)
        self.assertEqual(sampler.run_inference_batch.call_count,3)
        sampler.run_inference.assert_not_called()
        self.assertEqual(sampler.run_inference_batch.call_args.kwargs,
            dict(num_grasps=32,topk_num_grasps=32,remove_outliers=False))
        with self.assertRaises(ValueError):infer_instance_batches(sampler,None,clouds,32,batch_size=0)
        sampler.run_inference_batch.side_effect=None;sampler.run_inference_batch.return_value=[]
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            infer_instance_batches(sampler,None,clouds[:2],32)

    def test_whole_frame_perception_exports_exact_raw_poses_scores_and_mask_binding(self):
        poses=torch.eye(4).repeat(4,1,1);poses[:,0,3]=torch.arange(4)*.1
        scores=torch.tensor([.2,.8,.9,.1]);original=poses.clone()
        sampler=SimpleNamespace(run_inference_batch=Mock(return_value=[(poses[:2],scores[:2]),(poses[2:],scores[2:])]),
            run_inference=Mock(side_effect=AssertionError('No serial instance calls')))
        masks=np.array([[[1,0]],[[0,1]]],dtype=bool)
        points=np.array([[0.,0.,1.],[.1,0.,1.]])
        frame=dict(masks=masks,sam_scores=np.array([.9,.8]),object_points=[points[:1],points[1:]],
            indices=[0,1],unique=[0,1],heights=[1.,1.],instance_support=[{},{}],roi=(0,0,2,1),
            pixels=np.array([[0,0],[1,0]]),points_camera=points,points_robot=points,
            robot_removed=0,geometry_wall=.002,sam_timings={},source_request_id='frame')
        engine=GraspPerception.__new__(GraspPerception)
        engine.sampler_type=sampler;engine.model=SimpleNamespace(cfg=SimpleNamespace(data=SimpleNamespace(num_points=4)))
        engine.sam=SimpleNamespace(ready=dict(pid=123));engine.checkpoints={}
        engine.observations=SimpleNamespace(prepare=lambda *args:(frame,False,'same_frame'))
        with tempfile.TemporaryDirectory() as directory,patch('torch.cuda.synchronize'):
            result=engine.process(dict(out_dir=directory,id='frame',seed=42,num_grasps=2,
                preserve_original_grasps=True,predict_all_instances=True,
                camera_to_robot=dict(translation_m=[0.,0.,0.],quaternion_xyzw=[0.,0.,0.,1.])))
            with np.load(result['predictions']) as saved:
                np.testing.assert_array_equal(saved['poses_camera_m'],original.numpy()[[2,1,0,3]])
                np.testing.assert_array_equal(saved['scores'],scores.numpy()[[2,1,0,3]])
                np.testing.assert_array_equal(saved['candidate_mask_indices'],[1,0,0,1])
                np.testing.assert_array_equal(saved['raw_candidate_indices'],[2,1,0,3])
                self.assertTrue(np.isinf(saved['estimated_observed_width_m']).all())
            self.assertTrue(result['metadata']['all_instances_predicted'])
            self.assertEqual(result['metadata']['model_input_instances'],2)
            self.assertEqual(np.load(Path(directory)/'graspgen_input_points_camera_m.npy').shape,(2,4,3))
            self.assertTrue(json.loads((Path(directory)/'grasp_metadata.json').read_text())['original_predictions_preserved'])
        np.testing.assert_array_equal(poses.numpy(),original.numpy())
        sampler.run_inference.assert_not_called()

    def observations(self):
        points=np.array([[-.1,0.,.5],[-.09,0.,.5],[.2,0.,.43],[.21,0.,.43]])
        observation=dict(masks=np.array([[[1,1,0,0]],[[0,0,1,1]],[[1,0,0,0]]],dtype=bool),
            pixels=np.array([[i,0] for i in range(4)]),points_robot_m=points,
            points_camera_m=points.copy(),target_mask_index=np.array(0),predicted_mask_indices=[0,1,2])
        boxes=[dict(index=0,name='a',center=[-.095,0.,.49],dimensions=[.15]*3),
            dict(index=1,name='b',center=[.205,0.,.53],dimensions=[.15]*3)]
        return observation,boxes

    def test_excluding_visible_body_never_reassigns_its_cloud_to_a_neighbor(self):
        points=np.array([[.049,0.,.05],[.049,.002,.05]])
        observation=dict(masks=np.ones((1,1,2),dtype=bool),pixels=np.array([[0,0],[1,0]]),
            points_robot_m=points,points_camera_m=points.copy())
        boxes=[dict(index=0,name='finished',center=[0.,0.,0.],dimensions=[.1]*3),
            dict(index=1,name='pending',center=[.11,0.,0.],dimensions=[.1]*3)]
        # The pending body is close enough to pass the old centroid gate.
        self.assertLess(np.linalg.norm(points.mean(0)-boxes[1]['center']),.5*np.sqrt(.03)+.03)
        for excluded in ({0},[0],(0,)):
            contexts,bindings=observed_candidate_contexts([0],observation,boxes,excluded)
            self.assertEqual(contexts,{})
            self.assertEqual(bindings,{})

    def test_excluded_neighbor_does_not_suppress_a_pending_observed_body(self):
        points=np.array([[.051,0.,.05],[.051,.002,.05]])
        observation=dict(masks=np.ones((1,1,2),dtype=bool),pixels=np.array([[0,0],[1,0]]),
            points_robot_m=points,points_camera_m=points.copy())
        boxes=[dict(index=0,name='deferred',center=[0.,0.,0.],dimensions=[.08]*3),
            dict(index=1,name='pending',center=[.1,0.,0.],dimensions=[.1]*3)]
        contexts,bindings=observed_candidate_contexts([0],observation,boxes,{0})
        self.assertEqual(set(contexts),{'pending'})
        self.assertEqual(bindings,{0:'pending'})

    def test_opt_in_original_full_cloud_does_not_resample_or_edit_raw_predictions(self):
        from isaaclab_pipeline.grasp_input import load_recorded_inputs
        clouds=[np.arange(6,dtype=np.float32).reshape(2,3),np.arange(9,dtype=np.float32).reshape(3,3)]
        points=np.concatenate(clouds)
        frame=dict(masks=np.ones((2,1,5),dtype=bool),sam_scores=np.array([.9,.8]),
            object_points=clouds,indices=[0,1],unique=[0,1],heights=[1.,.9],instance_support=[],roi=[0,0,5,1],
            pixels=np.array([[i,0] for i in range(5)]),points_camera=points,points_robot=points,
            robot_removed=0,geometry_wall=.002,sam_timings={},source_request_id='full_frame')
        engine=GraspPerception.__new__(GraspPerception)
        engine.sampler_type=Mock();engine.model=SimpleNamespace(cfg=SimpleNamespace(data=SimpleNamespace(num_points=4)))
        engine.sam=SimpleNamespace(ready=dict(pid=123));engine.checkpoints={}
        engine.observations=SimpleNamespace(prepare=lambda *args:(frame,False,'same_frame'))
        raw=torch.eye(4)[None];scores=torch.tensor([.8])
        def full(sampler,cloud,count,seed):
            self.assertIs(sampler,engine.model);self.assertEqual(count,1);self.assertEqual(seed,42)
            return (raw,scores),cloud,dict(filter_wall_s=.01,model_wall_s=.02)
        with tempfile.TemporaryDirectory() as directory,patch('torch.cuda.synchronize'),patch(
                'isaaclab_pipeline.grasp_perception.official_full_instance',side_effect=full) as original:
            result=engine.process(dict(out_dir=directory,id='frame',seed=42,num_grasps=1,
                preserve_original_grasps=True,predict_all_instances=True,grasp_input_mode='official-full',
                camera_to_robot=dict(translation_m=[0.,0.,0.],quaternion_xyzw=[0.,0.,0.,1.])))
            self.assertEqual(original.call_count,2)
            saved=load_recorded_inputs(directory)
            for actual,expected in zip(saved,clouds):np.testing.assert_array_equal(actual,expected)
            self.assertEqual(result['metadata']['model_input_points_per_instance'],[2,3])
            self.assertIsNone(result['metadata']['model_input_points'])
            self.assertEqual(result['metadata']['timings']['graspgen_outlier_filter_wall_s'],.02)
            self.assertEqual(result['metadata']['timings']['graspgen_inference_synchronized_wall_s'],.04)
        engine.sampler_type.run_inference_batch.assert_not_called()

    def test_observed_fragments_share_identity_without_using_gt_height_for_priority(self):
        observation,boxes=self.observations();before=copy.deepcopy(observation)
        contexts,bindings=observed_candidate_contexts([0,1,2],observation,boxes)
        self.assertEqual(bindings,{0:'a',1:'b',2:'a'})
        self.assertEqual(contexts['a']['mask_indices'],[0,2])
        self.assertEqual(len(contexts['a']['points']),2)
        self.assertGreater(boxes[1]['center'][2],boxes[0]['center'][2])
        self.assertGreater(contexts['a']['visible']['height_q95_m'],contexts['b']['visible']['height_q95_m'])
        for key in ('masks','pixels','points_robot_m'):
            np.testing.assert_array_equal(observation[key],before[key])
        excluded,bindings=observed_candidate_contexts([0,1,2],observation,boxes,{0})
        self.assertEqual(set(excluded),{'b'});self.assertEqual(bindings,{1:'b'})

    def test_selected_package_mask_not_primary_mask_binds_freshness_and_held_cloud(self):
        observation,_=self.observations()
        np.testing.assert_array_equal(observed_pixel_selection(observation),[True]*4)
        np.testing.assert_array_equal(observed_pixel_selection(observation,[1]),[False,False,True,True])
        for ids in ([],[-1],[3]):
            with self.assertRaises(ValueError):observed_pixel_selection(observation,ids)

    def test_global_lookahead_uses_one_original_policy_pass_not_serial_instance_rpc(self):
        ready=Future();ready.set_result(SimpleNamespace(planner=SimpleNamespace(detach_object=Mock(),
            check_state=Mock(return_value=(True,None))),hand=None,dynamics=None))
        response=Future();response.set_result(dict(metadata=dict(distinct_instance_count=8,
            selected_instance_rank=0,all_instances_predicted=True)))
        worker=SimpleNamespace(request=Mock(side_effect=AssertionError('Duplicate instance RPC')))
        with tempfile.TemporaryDirectory() as directory:
            snapshot=SimpleNamespace(planning_cancel=threading.Event(),configure_pad_refiner=Mock(),
                sync_world=Mock(),q=lambda:np.zeros(6),boxes=lambda:[],frame=lambda:np.eye(4),
                cycle_dir=Path(directory),select=Mock(return_value=None))
            result=plan_next_snapshot(ready,snapshot,dict(future=response,
                request=dict(out_dir=directory,workspace_bounds_robot_m={})),None,worker)
        self.assertIsNone(result['choice']);snapshot.select.assert_called_once();worker.request.assert_not_called()

    def test_global_foreground_does_not_restart_source_policy_per_instance(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(out=Path(directory),cycle_dir=Path(directory),
                args=SimpleNamespace(planning_backend='piper'),
                capture=Mock(return_value=dict(id='frame',out_dir=directory)),
                receive_perception=Mock(return_value=dict(metadata=dict(
                    distinct_instance_count=8,all_instances_predicted=True))),
                observation_current=Mock(return_value=True),prepare_pick_start=Mock(return_value=True),
                select=Mock(return_value=None),perception_refreshes=[])
            self.assertIsNone(GraspSortingTask.acquire_choice(task,0,0))
        task.capture.assert_called_once();task.receive_perception.assert_called_once();task.select.assert_called_once()

    def test_target_rebinding_does_not_disable_other_package_before_closing(self):
        raw=SimpleNamespace(_attached_payload_box=None,set_obstacle_states=Mock(),
            grasp_pad_refiner=SimpleNamespace(set_target=Mock()))
        boxes=[dict(name='a'),dict(name='b')]
        adapter=JawCollisionAdapter(SimpleNamespace(planner=raw,contact_links=(),boxes=lambda:boxes),'a')
        adapter.set_obstacle_states([('b',False),('support',False)])
        raw.set_obstacle_states.assert_called_with([('b',True),('support',False)])
        raw.grasp_pad_refiner.set_target.assert_called_once_with(boxes[1])

    def test_checked_released_departure_keeps_original_source_temporary_scope(self):
        raw=SimpleNamespace(_attached_payload_box=None,set_obstacle_states=Mock())
        task=SimpleNamespace(planner=raw,contact_links=(),finished={0},
            boxes=lambda:[dict(name='released',index=0),dict(name='next',index=1)])
        adapter=JawCollisionAdapter(task,'next')
        adapter.set_obstacle_states([('released',False),('next',False)])
        raw.set_obstacle_states.assert_called_once_with([('released',False),('next',True)])

    def test_failed_loaded_restore_enables_target_before_binding_narrow_phase(self):
        flags={'next':False}
        def update(values):
            flags.update(values);return 1
        def bind(target):
            self.assertTrue(flags[target['name']])
        raw=SimpleNamespace(_attached_payload_box=None,set_obstacle_states=Mock(side_effect=update),
            grasp_pad_refiner=SimpleNamespace(set_target=Mock(side_effect=bind)))
        task=SimpleNamespace(planner=raw,contact_links=(),finished=set(),boxes=lambda:[dict(name='next',index=1)])
        adapter=JawCollisionAdapter(task,'next')
        self.assertEqual(adapter.set_obstacle_states([('next',False)]),1)
        raw.grasp_pad_refiner.set_target.assert_called_once()

    def test_physical_contact_preparation_uses_the_selected_instance_cloud(self):
        first=np.ones((12,3));second=np.full((12,3),2.)
        task=SimpleNamespace(planner=SimpleNamespace(),contact_links=(),boxes=lambda:[],finished=set(),
            args=SimpleNamespace(max_grasp_width=.128),q=lambda:np.zeros(6),pad_refiner=None,
            closing_sweep_clear=Mock(return_value=(True,[])),jaw_angles=[0.,.7],jaw_gaps=[.128,0.],
            pad_z_centers=[.18,.2],pad_half_extents=[.004,.015,.035],
            screen_predicted_payload=Mock(return_value=dict(passed=True)),predicted_grasp_timing=Mock(return_value={}),
            dynamics=SimpleNamespace(static_reports=Mock(return_value=[dict(passed=True)])))
        contexts={'a':dict(target=dict(name='a'),points=first,visible=dict(name='a')),
            'b':dict(target=dict(name='b'),points=second,visible=dict(name='b'))}
        runner=JawPiperSelection(task,[],dict(name='a'),first,dict(name='a'),contexts)
        candidate=LearnedCandidate(7,.9,np.eye(4),'b',dict(name='b'),dict(supported=True),{},mask_indices=(1,))
        with patch('isaaclab_pipeline.grasp_source_planning.observed_pad_contact',return_value=None) as geometry:
            self.assertTrue(runner.tool_prepare_contact(candidate,'b',SimpleNamespace(selected_goal=np.zeros(6)),{}))
        self.assertEqual(runner.target['name'],'b');self.assertEqual(runner.planner.target,'b')
        np.testing.assert_array_equal(geometry.call_args.args[0],second)
        task.closing_sweep_clear.assert_called_once()
        np.testing.assert_array_equal(task.closing_sweep_clear.call_args.args[0],np.zeros(6))
        self.assertEqual(task.closing_sweep_clear.call_args.args[1],'b')


if __name__=='__main__':unittest.main()
