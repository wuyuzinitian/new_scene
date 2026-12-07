import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
import torch

from isaaclab_pipeline.grasp_tactile_centering import contact_centering_proposal,recenter_seated_contact
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class ContactCenteringContract(unittest.TestCase):
    def test_seated_recentering_rechecks_fixed_centre_with_unchanged_width(self):
        geometry=dict(closing_span_m=[-.035,.067],contact_aperture_m=.102)
        final=dict(closing_span_m=[-.05,.052],contact_aperture_m=.104,aperture_model='fixed-center')
        pose=np.eye(4);points=np.zeros((15,3));lookup=([],[],[],[])
        with patch('isaaclab_pipeline.grasp_candidates.observed_pad_contact',side_effect=[geometry,final]) as check:
            result=recenter_seated_contact(pose,points,lookup,[0.,0.,1.],.128)
        self.assertTrue(result['available'])
        np.testing.assert_allclose(result['pose'][:3,3],[.015,0.,0.])
        self.assertEqual(result['geometry']['aperture_model'],'fixed-center')
        self.assertEqual(check.call_args_list[0].kwargs,dict(aperture_model='span'))
        self.assertEqual(check.call_args_list[1].kwargs,{})
        self.assertEqual(check.call_args_list[1].args[-1],.128)
        np.testing.assert_allclose(pose,np.eye(4))

    def test_span_estimate_alone_cannot_authorize_seated_grasp(self):
        geometry=dict(closing_span_m=[-.035,.067])
        with patch('isaaclab_pipeline.grasp_candidates.observed_pad_contact',side_effect=[geometry,None]):
            result=recenter_seated_contact(np.eye(4),np.zeros((15,3)),([],[],[],[]),[0.,0.,1.],.128)
        self.assertFalse(result['available'])

    def test_hidden_or_one_sided_span_cannot_recenter(self):
        with patch('isaaclab_pipeline.grasp_candidates.observed_pad_contact') as check:
            result=recenter_seated_contact(np.eye(4),np.zeros((15,3)),([],[],[],[]),[1.,0.,0.],.128)
            self.assertFalse(result['available']);check.assert_not_called()
        with patch('isaaclab_pipeline.grasp_candidates.observed_pad_contact',return_value=dict(closing_span_m=[.005,.107])) as check:
            result=recenter_seated_contact(np.eye(4),np.zeros((15,3)),([],[],[],[]),[0.,0.,1.],.128)
            self.assertFalse(result['available']);self.assertEqual(check.call_count,1)

    def test_recentering_rejects_nonfinite_observation(self):
        with self.assertRaises(ValueError):
            recenter_seated_contact(np.eye(4),np.full((15,3),np.nan),([],[],[],[]),[0.,0.,1.],.128)

    def inputs(self):
        choice=dict(pose=np.eye(4),learned_pose=np.eye(4),score=.4,candidate=7,
            perception_predictions='/recorded/grasp_predictions.npz',
            predicted_pad_contact=dict(closing_span_m=[-.013,.037]))
        closure=dict(physical_pad_centers_world_m=[[-.04,0.,.195],[.04,0.,.195]])
        control=dict(accepted=False,trace=[dict(forces_w=[[0.,0.,0.],[-30.,0.,0.]]) for _ in range(3)])
        return choice,closure,control,np.eye(3)

    def test_unilateral_feedback_and_observed_geometry_agree(self):
        result=contact_centering_proposal(*self.inputs())
        self.assertTrue(result['available'])
        np.testing.assert_allclose(result['translation_robot_m'],[.012,0.,0.])
        np.testing.assert_allclose(result['pose'][:3,:3],np.eye(3))
        self.assertEqual(result['source_candidate'],7)
        self.assertTrue(result['fresh_observation_and_all_planning_checks_required'])

    def test_translation_is_bounded_by_pad_radius(self):
        choice,closure,control,rotation=self.inputs()
        choice['predicted_pad_contact']['closing_span_m']=[-.001,.119]
        result=contact_centering_proposal(choice,closure,control,rotation)
        self.assertTrue(result['available'])
        self.assertAlmostEqual(result['translation_m'],.015)

    def test_ambiguous_missing_or_contradictory_evidence_does_not_refine(self):
        for kind in ('accepted','missing','bilateral','alternating','direction','tiny','wide','one_sided','nan'):
            choice,closure,control,rotation=copy.deepcopy(self.inputs())
            if kind=='accepted':
                control['accepted']=True
            elif kind=='missing':
                control['trace']=[]
            elif kind=='bilateral':
                for sample in control['trace']:
                    sample['forces_w'][0]=[30.,0.,0.]
            elif kind=='alternating':
                control['trace'][1]['forces_w']=[[30.,0.,0.],[0.,0.,0.]]
            elif kind=='direction':
                closure['physical_pad_centers_world_m'].reverse()
            elif kind=='tiny':
                choice['predicted_pad_contact']['closing_span_m']=[-.02,.022]
            elif kind=='wide':
                choice['predicted_pad_contact']['closing_span_m']=[-.04,.09]
            elif kind=='one_sided':
                choice['predicted_pad_contact']['closing_span_m']=[.01,.04]
            else:
                control['trace'][0]['forces_w'][1][0]=float('nan')
            with self.subTest(kind=kind):
                self.assertFalse(contact_centering_proposal(choice,closure,control,rotation)['available'])

    def test_frames_are_rotated_not_treated_as_world_aligned(self):
        choice,closure,control,_=self.inputs()
        rotation=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        closure['physical_pad_centers_world_m']=(np.asarray(closure['physical_pad_centers_world_m'])@rotation.T).tolist()
        result=contact_centering_proposal(choice,closure,control,rotation)
        self.assertTrue(result['available'])
        np.testing.assert_allclose(result['translation_robot_m'],[.012,0.,0.])

    def test_pad_seating_uses_measured_contact_and_real_pad_bounds(self):
        choice,closure,control,rotation=self.inputs()
        for sample in control['trace']:
            sample['contact_positions_world_m']=[None,[.04,.018,.232]]
        result=contact_centering_proposal(choice,closure,control,rotation,'pad-seat',[.00375,.015,.035])
        self.assertTrue(result['available'])
        np.testing.assert_allclose(result['translation_robot_m'],[0.,.013,.033])
        np.testing.assert_allclose(result['pose'][:3,:3],np.eye(3))
        self.assertEqual(result['refinement_mode'],'pad-seat')

    def test_pad_seating_fails_closed_without_positions_or_geometry(self):
        args=self.inputs()
        self.assertFalse(contact_centering_proposal(*args,'pad-seat',[.00375,.015,.035])['available'])
        with self.assertRaises(ValueError):
            contact_centering_proposal(*args,'pad-seat',[.00375,.0,.035])

    def test_rejected_bilateral_tip_contact_can_propose_shared_seating(self):
        choice,closure,control,rotation=self.inputs()
        for sample in control['trace']:
            sample['forces_w']=[[15.,0.,15.],[-15.,0.,15.]]
            sample['contact_positions_world_m']=[[-.04,.018,.232],[.04,.018,.232]]
        result=contact_centering_proposal(choice,closure,control,rotation,
            'pad-seat',[.00375,.015,.035])
        self.assertTrue(result['available'])
        self.assertEqual(result['contact_geometry'],'bilateral_rejected_preload')
        self.assertEqual(result['observed_contact_sides'],[0,1])
        self.assertIsNone(result['contact_side'])
        np.testing.assert_allclose(result['translation_robot_m'],[0.,.013,.033])
        self.assertTrue(result['fresh_observation_and_all_planning_checks_required'])
        self.assertFalse(contact_centering_proposal(choice,closure,control,rotation)['available'])
        control['accepted']=True
        self.assertFalse(contact_centering_proposal(choice,closure,control,rotation,
            'pad-seat',[.00375,.015,.035])['available'])

    def test_bilateral_seating_requires_shared_finite_face_correction(self):
        for kind in ('opposite_edges','missing','alternating'):
            choice,closure,control,rotation=self.inputs()
            for sample in control['trace']:
                sample['forces_w']=[[15.,0.,15.],[-15.,0.,15.]]
                sample['contact_positions_world_m']=[[-.04,.018,.232],[.04,-.018,.158]]
            if kind=='missing':
                control['trace'][0]['contact_positions_world_m'][0]=None
            elif kind=='alternating':
                control['trace'][0]['forces_w'][0]=[0.,0.,0.]
            with self.subTest(kind=kind):
                self.assertFalse(contact_centering_proposal(choice,closure,control,rotation,
                    'pad-seat',[.00375,.015,.035])['available'])

    def test_selector_consumes_once_and_rechecks_current_observation(self):
        self._check_selector_recentering(False)

    def test_selector_recenters_seated_retry_even_when_old_aperture_is_valid(self):
        self._check_selector_recentering(True)

    def _check_selector_recentering(self,seating):
        refinement=contact_centering_proposal(*self.inputs())
        if seating:refinement['refinement_mode']='pad-seat'
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);poses=np.eye(4)[None]
            predictions=dict(poses_robot_m=poses,poses_camera_m=poses,scores=np.asarray([.9]))
            observation=dict(masks=np.ones((1,1,1),dtype=bool),target_mask_index=0,
                pixels=np.zeros((12,2),dtype=int),points_robot_m=np.tile([0.,0.,.195],(12,1)))
            box=dict(index=0,name='parcel',center=[0.,0.,.195],dimensions=[.1]*3)
            batch=Mock(side_effect=lambda names,q,pre,quats:[[] for _ in pre])
            planner=SimpleNamespace(check_state=lambda *args:True,
                analytic_batch_goal_candidates=batch,enable_obstacle=Mock())
            task=SimpleNamespace(sync_world=lambda:[box],finished=set(),deferred=set(),failed_poses=[],
                contact_refinements={0:refinement},frame=lambda:np.eye(4),q=lambda:np.zeros(6),
                boxes=lambda:[box],planner=planner,cycle_dir=path,hand_ids=list(range(6)),
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)))),
                args=SimpleNamespace(max_grasp_width=.12,grasp_ranking='stability'),
                jaw_angles=[],jaw_gaps=[],pad_z_centers=[],pad_half_extents=[])
            response=dict(predictions=str(path/'predictions.npz'),metadata=dict(selected_instance_rank=0))
            geometry=dict(observed_width_m=.08,closing_span_m=[-.04,.04])
            centered=dict(available=True,pose=np.eye(4),geometry=geometry,
                closing_axis_translation_m=.004,maximum_translation_m=.015)
            centered['pose'][0,3]=.016
            with patch('isaaclab_pipeline.grasp_execution.np.load',side_effect=[predictions,observation]*2),\
                    patch('isaaclab_pipeline.grasp_execution.observed_pad_contact',return_value=geometry),\
                    patch('isaaclab_pipeline.grasp_tactile_centering.recenter_seated_contact',return_value=centered) as recenter,\
                    patch('isaaclab_pipeline.grasp_execution.scene2_static_cuboids_robot',return_value=[]):
                self.assertIsNone(GraspSortingTask.select(task,response))
                first=batch.call_args.args[2]
                self.assertEqual(len(first),14)
                np.testing.assert_allclose(first[:2,0],.016 if seating else .012)
                self.assertEqual(recenter.call_count,2 if seating else 0)
                self.assertEqual(task.contact_refinements,{})
                records=json.loads((path/'candidate_plans_rank_0.json').read_text())
                self.assertEqual(records[0]['stage'],'tactile_centering_proposal')
                self.assertIsNone(GraspSortingTask.select(task,response))
                self.assertEqual(len(batch.call_args.args[2]),12)
            np.testing.assert_allclose(predictions['poses_robot_m'],np.eye(4)[None])


if __name__=='__main__':
    unittest.main()
