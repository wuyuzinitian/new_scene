import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from scripts.probe_grasp_instance_layout import (shift_world,proposals,diagnose_world_blockers,
    approach_hand_angle,load_observation_world,platform_fixture_clearance,has_planning_world,
    MissingObservationWorld)


class LayoutReplayContract(unittest.TestCase):
    def test_adopted_world_is_bound_to_prediction_not_later_closure_state(self):
        with tempfile.TemporaryDirectory() as directory:
            cycle=Path(directory);source=cycle/'next_plan_capture_11';source.mkdir()
            prediction=cycle/'perception_capture_11'/'grasp_predictions.npz'
            audit=cycle/'next_planning_adoption.json'
            audit.write_text(json.dumps(dict(adopted=True,source_directory=str(source))))
            bound=source/'planning_world_perception_capture_11.json'
            bound.write_text(json.dumps(dict(marker='exact_adopted',perception_predictions=str(prediction))))
            self.assertTrue(has_planning_world(cycle))
            world,binding=load_observation_world(cycle,prediction)
            self.assertEqual(world['marker'],'exact_adopted')
            self.assertTrue(binding['verified_prediction_binding'])
            self.assertTrue(binding['adopted_planning_source'])
            with self.assertRaises(MissingObservationWorld):
                load_observation_world(cycle,cycle/'perception_capture_10'/'grasp_predictions.npz')
            bound.write_text(json.dumps(dict(perception_predictions=str(cycle/'other.npz'))))
            with self.assertRaises(ValueError):load_observation_world(cycle,prediction)
            audit.write_text(json.dumps(dict(adopted=False,source_directory=str(source))))
            self.assertFalse(has_planning_world(cycle))
            audit.write_text(json.dumps(dict(adopted=True,source_directory=str(cycle.parent))))
            with self.assertRaises(ValueError):has_planning_world(cycle)

    def test_instance_world_is_preferred_and_mismatched_binding_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            cycle=Path(directory);prediction=cycle/'perception_rank_3'/'grasp_predictions.npz'
            (cycle/'planning_world.json').write_text(json.dumps(dict(marker='legacy')))
            world,binding=load_observation_world(cycle,prediction)
            self.assertEqual(world['marker'],'legacy')
            self.assertFalse(binding['verified_prediction_binding'])
            bound=cycle/'planning_world_perception_rank_3.json'
            bound.write_text(json.dumps(dict(marker='exact',perception_predictions=str(prediction))))
            world,binding=load_observation_world(cycle,prediction)
            self.assertEqual(world['marker'],'exact')
            self.assertTrue(binding['verified_prediction_binding'])
            bound.write_text(json.dumps(dict(perception_predictions=str(cycle/'other.npz'))))
            with self.assertRaises(ValueError):load_observation_world(cycle,prediction)

    def test_platform_fixture_intersection_is_not_a_usable_robot_layout(self):
        self.assertFalse(platform_fixture_clearance([])['passed'])
        platform=dict(name='robot_platform',center=[0.,0.,.5],dimensions=[.5,.3,.04],quaternion_wxyz=[1.,0.,0.,0.])
        belt=dict(name='feed_slope',center=[0.,0.,.5],dimensions=[.6,.7,.06],quaternion_wxyz=[1.,0.,0.,0.])
        self.assertFalse(platform_fixture_clearance([platform,belt])['passed'])
        belt=dict(belt,center=[0.,1.,.5])
        self.assertTrue(platform_fixture_clearance([platform,belt])['passed'])

    def test_diagnostic_hand_override_is_validated_and_does_not_mutate_recording(self):
        world=dict(hand_joints_rad=[.03,.0])
        before=copy.deepcopy(world)
        self.assertEqual(approach_hand_angle(world),.03)
        self.assertEqual(approach_hand_angle(world,.2),.2)
        for invalid in (float('nan'),float('inf'),-.03,.73):
            with self.assertRaises(ValueError):approach_hand_angle(world,invalid)
        self.assertEqual(world,before)

    def test_current_platform_supports_the_complete_base_mesh_footprint(self):
        import trimesh
        from isaaclab_pipeline.grasp_asset import ROOT
        from isaaclab_pipeline.scene2_conveyor import (SCENE2_ROBOT_BASE_W,
            SCENE2_ROBOT_ROTATION_W,SCENE2_ROBOT_PLATFORM_CENTER_W,SCENE2_ROBOT_PLATFORM_SIZE_M)
        mesh=trimesh.load_mesh(ROOT/'piper_urdf/source/meshes/base_link.stl')
        footprint=np.asarray(mesh.vertices)@SCENE2_ROBOT_ROTATION_W.T+SCENE2_ROBOT_BASE_W
        low=SCENE2_ROBOT_PLATFORM_CENTER_W[:2]-SCENE2_ROBOT_PLATFORM_SIZE_M[:2]/2
        high=SCENE2_ROBOT_PLATFORM_CENTER_W[:2]+SCENE2_ROBOT_PLATFORM_SIZE_M[:2]/2
        self.assertTrue(np.all(footprint[:,:2].min(0)>=low+.005))
        self.assertTrue(np.all(footprint[:,:2].max(0)<=high-.005))
        for offset in (.03,.10,.105):
            center=SCENE2_ROBOT_PLATFORM_CENTER_W.copy()
            center[1]=SCENE2_ROBOT_BASE_W[1]-offset
            low=center[:2]-SCENE2_ROBOT_PLATFORM_SIZE_M[:2]/2
            high=center[:2]+SCENE2_ROBOT_PLATFORM_SIZE_M[:2]/2
            self.assertTrue(np.all(footprint[:,:2].min(0)>=low+.005))
            self.assertTrue(np.all(footprint[:,:2].max(0)<=high-.005))

    def test_narrow_support_keeps_complete_base_footprint_and_rejects_invalid_widths(self):
        import trimesh
        from isaaclab_pipeline.grasp_asset import ROOT
        from isaaclab_pipeline.scene2_conveyor import grasp_platform_width,SCENE2_ROBOT_ROTATION_W
        mesh=trimesh.load_mesh(ROOT/'piper_urdf/source/meshes/base_link.stl')
        points=np.asarray(mesh.vertices)@SCENE2_ROBOT_ROTATION_W.T
        width=grasp_platform_width('.16')
        self.assertTrue(np.all(points[:,0]>=-width/2+.005))
        self.assertTrue(np.all(points[:,0]<=width/2-.005))
        self.assertEqual(grasp_platform_width('.50'),.50)
        for invalid in ('.159','.501','nan','inf'):
            with self.assertRaises(ValueError):grasp_platform_width(invalid)

    def test_frozen_layout_restores_recorded_platform_width_not_process_default(self):
        import os
        from scripts.replay_source_grasp_selection import configure_frozen_layout
        world=dict(robot_frame_world_m=np.eye(4).tolist(),static_boxes=[
            dict(name='robot_platform',center=[0.,-.105,.2],dimensions=[.16,.3,.04]),
            dict(name='robot_platform_pedestal',dimensions=[.16,.16,.48])])
        with patch.dict(os.environ,{'GRASP_PLATFORM_WIDTH_M':'.50'}):
            configure_frozen_layout(world)
            self.assertEqual(float(os.environ['GRASP_PLATFORM_WIDTH_M']),.16)

    def test_platform_can_move_without_changing_robot_parcel_or_belt_positions(self):
        world=dict(robot_frame_world_m=np.eye(4).tolist(),static_boxes=[
            dict(name='robot_platform',center=[0.,-.03,.2],dimensions=[.5,.3,.04]),
            dict(name='robot_platform_pedestal',center=[0.,-.03,-.06],dimensions=[.42,.24,.48]),
            dict(name='belt',center=[1.,0.,0.],dimensions=[3.,.7,.1])],
            boxes=[dict(name='parcel',center=[-.2,.1,.2],dimensions=[.1,.1,.1])])
        before=copy.deepcopy(world)
        shift,boxes=shift_world(world,np.zeros(3),[0.,-.07,0.])
        np.testing.assert_array_equal(shift,np.zeros(3))
        np.testing.assert_allclose(boxes[0]['center'],[0.,-.10,.2])
        np.testing.assert_allclose(boxes[1]['center'],[0.,-.10,-.06])
        self.assertEqual(boxes[2],world['static_boxes'][2]);self.assertEqual(boxes[3],world['boxes'][0])
        self.assertEqual(world,before)

    def test_diagnostic_restores_world_flags_even_if_native_solver_raises(self):
        calls=[]
        checker=SimpleNamespace(_cube_tensor_list=[None,None,torch.tensor([[1,0]])],
            _env_obbs_names=[['on','off']])
        def fail(*args):
            raise RuntimeError('native diagnostic failed')
        planner=SimpleNamespace(motion_gen=SimpleNamespace(world_collision=checker),
            set_obstacle_states=lambda values:calls.append(values),analytic_batch_goal_candidates=fail)
        with patch('scripts.probe_grasp_instance_layout.inverse_suction_batch',return_value=[True]):
            with self.assertRaisesRegex(RuntimeError,'native diagnostic failed'):
                diagnose_world_blockers(planner,None,dict(arm_q=np.zeros(6)),np.zeros((1,3)),
                    np.asarray([[1.,0.,0.,0.]]),[])
        self.assertEqual(calls,[[('on',False),('off',False)],[('on',True),('off',False)]])

    def test_fixtures_move_relative_to_root_but_robot_table_moves_with_root(self):
        world=dict(robot_frame_world_m=np.eye(4).tolist(),static_boxes=[
            dict(name='robot_platform',center=[0.,0.,.2],dimensions=[.5,.3,.04]),
            dict(name='robot_platform_pedestal',center=[0.,0.,-.06],dimensions=[.4,.2,.48]),
            dict(name='belt',center=[1.,0.,0.],dimensions=[3.,.7,.1])],
            boxes=[dict(name='parcel',center=[-.2,.1,.2],dimensions=[.1,.1,.1])])
        before=copy.deepcopy(world)
        shift,boxes=shift_world(world,np.asarray([.1,0.,.05]))
        np.testing.assert_allclose(shift,[.1,0.,.05])
        np.testing.assert_allclose(boxes[0]['center'],[0.,0.,.2])
        np.testing.assert_allclose(boxes[1]['center'],[0.,0.,-.085])
        self.assertAlmostEqual(boxes[1]['dimensions'][2],.53)
        np.testing.assert_allclose(boxes[2]['center'],[.9,0.,-.05])
        np.testing.assert_allclose(boxes[3]['center'],[-.3,.1,.15])
        self.assertEqual(world,before)

    def test_proposal_scan_does_not_widen_approved_cap_or_change_learned_rotation(self):
        x,y=np.meshgrid(np.linspace(-.055,.055,30),np.linspace(-.01,.01,8))
        points=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.195)])
        lookup=([0.,.1,.7],[.128,.108,0.],[.177,.181,.201],[.00375,.015,.035])
        poses=np.eye(4)[None]
        result=proposals(poses,np.asarray([.9]),points,lookup)
        self.assertTrue(result)
        self.assertTrue(all(row['observed_width_m']<=.12 for row in result))
        for row in result:
            expected=np.eye(3)
            if row['jaw_symmetry']:
                expected[:,:2]*=-1
            np.testing.assert_array_equal(row['pose'][:3,:3],expected)
        np.testing.assert_array_equal(poses,np.eye(4)[None])

    def test_layout_probe_forwards_current_and_recorded_aperture_limits(self):
        from unittest.mock import patch
        geometry=dict(closing_span_m=np.asarray([-.05,.05]),observed_width_m=.1)
        for width in (.128,.120):
            with patch('scripts.probe_grasp_instance_layout.observed_pad_contact',return_value=geometry) as contact:
                result=proposals(np.eye(4)[None],np.asarray([.9]),np.zeros((32,3)),([],[],[],[]),
                    max_grasp_width_m=width)
            self.assertTrue(result)
            self.assertTrue(all(call.args[-1]==width for call in contact.call_args_list))
        with self.assertRaises(ValueError):
            proposals(np.eye(4)[None],np.asarray([.9]),np.zeros((32,3)),([],[],[],[]),max_grasp_width_m=.129)


if __name__=='__main__':
    unittest.main()
