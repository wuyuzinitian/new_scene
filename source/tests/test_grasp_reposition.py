from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch

from isaaclab_pipeline.grasp_reposition import (open_pad_push_geometry,
    observed_push_proposals,check_distal_target_contact,execute_guarded_push,
    observed_reposition_change,push_target_collision_forecast)
from isaaclab_pipeline.grasp_reposition import closed_tip_push_geometry,pad_push_geometry,calibrated_support_normal,push_collision_state
from isaaclab_pipeline.geometry import quat_wxyz_to_matrix


class PushGeometryContract(unittest.TestCase):
    def test_failed_contact_recapture_replaces_old_instances_and_binds_new_depth_pixels(self):
        from isaaclab_pipeline.grasp_reposition import refresh_reposition_from_camera
        for empty in (False,True):
            with self.subTest(empty=empty),tempfile.TemporaryDirectory() as directory:
                out=Path(directory)
                points=np.asarray([[.1,0.,.3],[.11,0.,.3]])
                pixels=np.asarray([[0,0],[1,0]])
                np.savez(out/'observed_instances.npz',masks=np.ones((1,1,2),bool),
                    pixels=pixels,points_robot_m=points,points_camera_m=points+[0.,0.,1.])
                workspace=dict(min=[0.,-1.,0.],max=[1.,1.,1.])
                request=dict(id='fresh',workspace_bounds_robot_m=workspace)
                future=object();response=dict(predictions=str(out/'grasp_predictions.npz'))
                wait=Mock(return_value=(response,0.,0))
                target=dict(index=0,name='parcel',center=points.mean(0),dimensions=[.1]*3)
                task=SimpleNamespace(cycle_dir=out,active_cycle=7,capture=Mock(return_value=request),
                    executor=SimpleNamespace(submit=Mock(return_value=future)),
                    worker=SimpleNamespace(request=Mock()),piper_runtime=lambda:SimpleNamespace(
                        _await_planner_while_rendering=wait),sync_world=Mock(return_value=[] if empty else [target]),
                    finished=set(),reposition_observations={9:dict(capture_id='stale')})
                self.assertEqual(refresh_reposition_from_camera(task),not empty)
                task.capture.assert_called_once_with(7,cycle_dir=out/'reposition_recapture')
                task.executor.submit.assert_called_once_with(task.worker.request,request)
                wait.assert_called_once_with(future,'reposition_perception')
                self.assertNotIn(9,task.reposition_observations)
                if not empty:
                    observed=task.reposition_observations[0]
                    self.assertEqual(observed['capture_id'],'fresh')
                    np.testing.assert_array_equal(observed['points'],points)
                    np.testing.assert_array_equal(observed['pixels'],pixels)
                    np.testing.assert_allclose(observed['reference_depth_m'],[1.3,1.3])

    def test_short_stroke_pool_is_explicit_bounded_and_ordered(self):
        from isaaclab_pipeline.grasp_reposition import push_stroke_distances
        self.assertEqual(push_stroke_distances((.035,.02)),(.035,.02))
        for values in ([],[0.],[.101],[float('nan')],[[.05]]):
            with self.assertRaises(ValueError):push_stroke_distances(values)

    def test_short_strokes_keep_contact_frame_and_all_workspace_checks(self):
        hand=open_pad_push_geometry();bounds=dict(min=[-.5,-.5,0.],max=[.5,.5,1.])
        full=observed_push_proposals(self.points(),[0.,0.,1.],hand,bounds)
        short=observed_push_proposals(self.points(),[0.,0.,1.],hand,bounds,distance_m=.02)
        self.assertEqual(len(short),len(full))
        for original,new in zip(full,short):
            for key in ('contact_point_robot_m','quaternion_wxyz','pre_position_robot_m'):
                np.testing.assert_allclose(original[key],new[key])
            np.testing.assert_allclose(original['end_position_robot_m']-new['end_position_robot_m'],
                original['direction_robot']*.03)
            self.assertAlmostEqual(new['requested_object_shift_m'],.02)

    def test_task_keeps_original_geometry_modes_before_next_stroke(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True,
            reposition_stroke_distances_m=(.05,.02)),attached=None,robot=SimpleNamespace())
        with patch.object(GraspSortingTask,'try_reposition_geometry',return_value=False) as run:
            self.assertFalse(GraspSortingTask.try_reposition(task))
        self.assertEqual([call.args[1]['requested_shift_m'] for call in run.call_args_list],
            [.05]*9+[.02]*9)
        self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_push_forecast_uses_native_geometry_and_never_its_own_compound_parts(self):
        raw=dict(name='parcel_00',dimensions=[.2,.2,.2])
        proxy=dict(name='parcel_00',dimensions=[.21,.1,.1],source_object='parcel_00')
        neighbor=dict(name='parcel_01__convex_00',source_object='parcel_01')
        actual,obstacles=push_collision_state(raw,[proxy,neighbor])
        self.assertIs(actual,proxy)
        self.assertEqual(obstacles,[neighbor,proxy])
        part=dict(name='parcel_00__convex_00',source_object='parcel_00')
        actual,obstacles=push_collision_state(raw,[part,neighbor])
        self.assertIs(actual,raw)
        self.assertEqual(obstacles,[neighbor,raw])
        with self.assertRaises(ValueError):push_collision_state(raw,[proxy,proxy])

    def test_surface_parallel_translation_avoids_artificial_slope_penetration(self):
        from scipy.spatial.transform import Rotation
        rotation=Rotation.from_euler('y',15.,degrees=True)
        quaternion=rotation.as_quat()[[3,0,1,2]]
        plane=dict(name='feed_slope',center=[0.,0.,0.],dimensions=[2.,2.,.06],quaternion_wxyz=quaternion)
        normal=calibrated_support_normal([plane],'feed_slope',[0.,0.,1.])
        np.testing.assert_allclose(normal,rotation.as_matrix()[:,2])
        target=dict(name='parcel',center=normal*.07,dimensions=[.12,.1,.08],quaternion_wxyz=quaternion)
        horizontal=push_target_collision_forecast(target,dict(direction_robot=[-1.,0.,0.],
            requested_object_shift_m=.05),[plane,target])
        tangent=-rotation.as_matrix()[:,0]
        parallel=push_target_collision_forecast(target,dict(direction_robot=tangent,
            requested_object_shift_m=.05),[plane,target])
        self.assertFalse(horizontal['passed'])
        self.assertTrue(parallel['passed'])
        points=self.points()@rotation.as_matrix().T
        hand=pad_push_geometry(.7,distal_edge=True)
        rows=observed_push_proposals(points,normal,hand,dict(min=[-1.,-1.,0.],max=[1.,1.,1.]))
        self.assertEqual(len(rows),4)
        for row in rows:self.assertAlmostEqual(float(np.dot(row['direction_robot'],normal)),0.)
        with self.assertRaises(ValueError):calibrated_support_normal([],'feed_slope',[0.,0.,1.])

    def test_observed_push_gets_checked_retreat_not_blind_second_push_when_occluded(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(cycle_dir=Path(directory),recover_failed_grasp=Mock(),
                verify_reposition_change=Mock(side_effect=[dict(changed=False,robot_excluded_fraction=.14),
                    dict(changed=True,robot_excluded_fraction=.05)]))
            report=GraspSortingTask.observe_reposition_result(task,{},True)
            self.assertTrue(report['changed'])
            self.assertEqual(len(report['observation_checks']),2)
            task.recover_failed_grasp.assert_called_once_with(open_after=True,minimum_directional_distance_m=.02)

    def test_unmoved_or_invalid_nonrobot_depth_does_not_trigger_reposition_camera_retreat(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        for contact,fraction in ((False,.14),(True,0.)):
            with tempfile.TemporaryDirectory() as directory:
                task=SimpleNamespace(cycle_dir=Path(directory),recover_failed_grasp=Mock(),
                    verify_reposition_change=Mock(return_value=dict(changed=False,robot_excluded_fraction=fraction)))
                report=GraspSortingTask.observe_reposition_result(task,{},contact)
                self.assertFalse(report['changed'])
                task.recover_failed_grasp.assert_not_called()

    def test_distal_edge_keeps_selected_pad_above_observed_contact(self):
        import itertools
        for side in (-1,1):
            hand=pad_push_geometry(.7,side=side,distal_edge=True)
            corners=np.asarray(hand['pad_center_grasp_m'])+np.asarray(list(itertools.product((-1.,1.),repeat=3)))*hand['pad_half_extents_grasp_m']
            rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
                dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pitches_deg=(0.,-30.,30.,-60.,60.))
            self.assertEqual(len(rows),20)
            for row in rows:
                rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
                relative=(corners-row['contact_point_grasp_m'])@rotation.T
                self.assertGreaterEqual(float(relative[:,2].min()),-1e-10)
                np.testing.assert_allclose(row['start_position_robot_m']+rotation@row['contact_point_grasp_m'],
                    row['contact_point_robot_m']-.02*row['direction_robot'],atol=1e-10)

    def test_longer_preposes_do_not_change_actual_contact_or_push_goal(self):
        hand=pad_push_geometry(.7,side=-1)
        rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pre_distances_m=(.04,.06,.08,.10))
        self.assertEqual(len(rows),16)
        for start in range(0,len(rows),4):
            group=rows[start:start+4]
            for row in group:
                np.testing.assert_allclose(row['contact_point_robot_m'],group[0]['contact_point_robot_m'])
                np.testing.assert_allclose(row['end_position_robot_m'],group[0]['end_position_robot_m'])
                np.testing.assert_allclose(row['start_position_robot_m']-row['pre_position_robot_m'],
                    row['direction_robot']*(row['pre_distance_m']-.02))
        with self.assertRaises(ValueError):
            observed_push_proposals(self.points(),[0.,0.,1.],hand,
                dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pre_distances_m=(.01,))

    def test_opposite_pad_uses_actual_other_finger_and_preserves_contact_geometry(self):
        for angle in (0.,.7):
            hand=pad_push_geometry(angle,side=-1)
            self.assertLess(hand['contact_point_grasp_m'][0],0.)
            self.assertEqual(hand['pad_side'],-1)
            if angle==0.:
                self.assertNotEqual(hand['allowed_contact_links'],pad_push_geometry(angle)['allowed_contact_links'])
                self.assertEqual(hand['allowed_contact_links'],['rq_left_inner_finger','rq_left_inner_finger_pad'])
            rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
                dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pitches_deg=(0.,-30.,30.))
            self.assertEqual(len(rows),12)
            for row in rows:
                rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
                self.assertAlmostEqual(np.linalg.det(rotation),1.)
                np.testing.assert_allclose(row['start_position_robot_m']+rotation@row['contact_point_grasp_m'],
                    row['contact_point_robot_m']-.02*row['direction_robot'],atol=1e-10)
                if row['pitch_deg']==0.:
                    np.testing.assert_allclose(rotation[:,0],-row['direction_robot'],atol=1e-10)
        with self.assertRaises(ValueError):pad_push_geometry(.7,side=0)

    def test_closed_side_pusher_samples_observed_face_without_widening_hand(self):
        hand=pad_push_geometry(.7)
        self.assertLess(abs(hand['pad_center_grasp_m'][0]),.005)
        rows=observed_push_proposals(self.points(),[0,0,1],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),face_quantiles=(.5,.15,.85))
        self.assertEqual(len(rows),12)
        self.assertEqual({r['face_quantile'] for r in rows},{.15,.5,.85})
        for row in rows:
            self.assertFalse(row['physical_object_pose_used_for_proposal'])
        for q in ([],[-.1],[1.1],[float('nan')]):
            with self.assertRaises(ValueError):
                observed_push_proposals(self.points(),[0,0,1],hand,
                    dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),face_quantiles=q)
        points=self.points();points[:,2]+=np.linspace(-.02,.02,len(points))
        heights=observed_push_proposals(points,[0,0,1],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),height_quantiles=(.15,.5,.85))
        self.assertEqual(len(heights),12)
        self.assertEqual({r['height_quantile'] for r in heights},{.15,.5,.85})
        self.assertGreater(np.ptp([r['contact_point_robot_m'][2] for r in heights]),.01)

    def test_closed_tip_push_aligns_tool_approach_with_horizontal_motion(self):
        hand=closed_tip_push_geometry()
        rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]))
        self.assertEqual(len(rows),4)
        self.assertEqual(len(hand['allowed_contact_links']),4)
        for row in rows:
            rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
            np.testing.assert_allclose(rotation[:,2],row['direction_robot'],atol=1e-10)
            np.testing.assert_allclose(rotation[:,0],[0.,0.,1.],atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(rotation),1.)
            np.testing.assert_allclose(row['start_position_robot_m']+rotation@hand['contact_point_grasp_m'],
                row['contact_point_robot_m']-.02*row['direction_robot'],atol=1e-10)
        with self.assertRaises(ValueError):closed_tip_push_geometry(.8)

    def test_unchanged_noisy_occluded_or_invalid_depth_cannot_reset_a_retry(self):
        old=np.ones(100)
        for new,excluded in ((old,None),(old+.001,None),(old+.01,np.ones(100,dtype=bool)),
                             (np.zeros(100),None)):
            self.assertFalse(observed_reposition_change(old,new,excluded)['changed'])
        self.assertTrue(observed_reposition_change(old,old+.01)['changed'])
        with self.assertRaises(ValueError):observed_reposition_change([],[])

    def test_known_robot_occlusion_is_not_unknown_invalid_depth(self):
        old=np.ones(100);new=old+.01;excluded=np.zeros(100,dtype=bool);excluded[:35]=True
        result=observed_reposition_change(old,new,excluded)
        self.assertTrue(result['changed'])
        self.assertEqual(result['valid_samples'],65)
        self.assertEqual(result['valid_nonrobot_fraction'],1.)
        self.assertEqual(result['visible_fraction'],.65)
        new[35:45]=0.
        self.assertFalse(observed_reposition_change(old,new,excluded)['changed'])
        excluded[:75]=True
        self.assertFalse(observed_reposition_change(old,old+.01,excluded)['changed'])

    def test_target_sweep_rejects_neighbor_jam_but_allows_resting_support(self):
        target=dict(name='parcel',center=[0.,0.,.05],dimensions=[.1]*3,quaternion_wxyz=[1.,0.,0.,0.])
        floor=dict(name='support',center=[0.,0.,-.01],dimensions=[2.,2.,.02],quaternion_wxyz=[1.,0.,0.,0.])
        proposal=dict(direction_robot=[1.,0.,0.],requested_object_shift_m=.05)
        self.assertTrue(push_target_collision_forecast(target,proposal,[target,floor])['passed'])
        neighbor=dict(target,name='neighbor',center=[.14,0.,.05])
        report=push_target_collision_forecast(target,proposal,[target,floor,neighbor])
        self.assertFalse(report['passed']);self.assertEqual(report['obstacle'],'neighbor')
        down=dict(proposal,direction_robot=np.asarray([1.,0.,-.1])/np.sqrt(1.01))
        self.assertFalse(push_target_collision_forecast(target,down,[floor])['passed'])

    def points(self):
        x,y=np.meshgrid(np.linspace(-.08,.08,20),np.linspace(-.05,.05,12))
        return np.column_stack([x.ravel(),y.ravel(),np.full(x.size,.3)])

    def test_four_observed_directions_and_source_pad_support(self):
        hand=open_pad_push_geometry()
        rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]))
        self.assertEqual(len(rows),4)
        self.assertEqual(len(hand['allowed_contact_links']),2)
        for row in rows:
            rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
            np.testing.assert_allclose(rotation[:,2],[0.,0.,-1.],atol=1e-10)
            np.testing.assert_allclose(rotation[:,0],row['direction_robot'],atol=1e-10)
            np.testing.assert_allclose(np.asarray(row['start_position_robot_m'])+
                rotation@hand['contact_point_grasp_m'],
                row['contact_point_robot_m']-.02*row['direction_robot'],atol=1e-10)
            self.assertFalse(row['physical_object_pose_used_for_proposal'])

    def test_workspace_guard_rejects_motion_out_of_capture_region(self):
        rows=observed_push_proposals(self.points(),[0.,0.,1.],open_pad_push_geometry(),
            dict(min=[-.081,-.051,.1],max=[.081,.051,.5]))
        self.assertEqual(rows,[])

    def test_rigid_frame_rotation_preserves_proposals(self):
        rotation=np.asarray([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        rows=observed_push_proposals(self.points()@rotation.T,rotation[:,2],open_pad_push_geometry(),
            dict(min=[-.5,-.5,-.5],max=[.5,.5,.5]))
        self.assertEqual(len(rows),4)
        for row in rows:
            np.testing.assert_allclose(quat_wxyz_to_matrix(row['quaternion_wxyz'])[:,2],-rotation[:,2],atol=1e-10)

    def test_invalid_or_unbounded_push_is_not_generated(self):
        for stroke in (0.,-.01,.101,float('nan')):
            with self.subTest(stroke=stroke),self.assertRaises(ValueError):
                observed_push_proposals(self.points(),[0.,0.,1.],open_pad_push_geometry(),
                    dict(min=[-.5]*3,max=[.5]*3),distance_m=stroke)

    def test_negative_base_frame_height_uses_transformed_camera_workspace(self):
        points=self.points();points[:,2]-=.35
        hand=open_pad_push_geometry()
        current=dict(min=[-.5,-.5,-.13],max=[.5,.5,.6])
        self.assertEqual(len(observed_push_proposals(points,[0.,0.,1.],hand,current)),4)
        legacy=dict(min=[-.5,-.5,.05],max=[.5,.5,.9])
        self.assertEqual(observed_push_proposals(points,[0.,0.,1.],hand,legacy),[])

    def test_pitched_contact_uses_the_rotated_pad_support_not_a_stale_face_point(self):
        hand=open_pad_push_geometry()
        rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pitches_deg=(0.,-30.,30.,-60.,60.))
        self.assertEqual(len(rows),20)
        for row in rows:
            rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
            point=np.asarray(row['contact_point_grasp_m'])
            np.testing.assert_allclose(row['start_position_robot_m']+rotation@point,
                row['contact_point_robot_m']-.02*row['direction_robot'],atol=1e-10)
            if row['pitch_deg']:
                axis=rotation.T@row['direction_robot']
                self.assertAlmostEqual(np.dot(point-hand['pad_center_grasp_m'],axis),
                    np.dot(hand['pad_half_extents_grasp_m'],abs(axis)))

    def test_unbounded_or_empty_pitch_pool_is_rejected(self):
        for pitches in ([],[90.],[float('nan')]):
            with self.subTest(pitches=pitches),self.assertRaises(ValueError):
                observed_push_proposals(self.points(),[0.,0.,1.],open_pad_push_geometry(),
                    dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),pitches_deg=pitches)

    def test_task_passes_the_frame_bound_workspace_not_legacy_globals(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        bounds=dict(min=[-.5,-.5,-.13],max=[.5,.5,.6])
        task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True),attached=None,
            cycle_dir=Path('/unused'),frame=lambda:np.eye(4),reposition_counts={},finished=set(),
            reposition_observations={0:dict(target=dict(index=0),points=self.points(),
                workspace_bounds_robot_m=bounds)},sync_world=Mock(),check_full_opening=lambda:dict(passed=True),
            command_hand=Mock(),closing_sweep_clear=lambda *args:(False,[]),
            boxes=lambda:[],reposition_events=[],robot=SimpleNamespace())
        with patch('isaaclab_pipeline.grasp_reposition.observed_push_proposals',return_value=[]) as generate:
            self.assertFalse(GraspSortingTask.try_reposition(task))
        self.assertIs(generate.call_args.args[3],bounds)
        self.assertFalse(hasattr(task.robot,'_grasp_motor_mode_override'))

    def test_pusher_position_override_is_restored_even_on_failure(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        robot=SimpleNamespace()
        task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True),attached=None,robot=robot)
        def fail(task,geometry):
            self.assertEqual(task.robot._grasp_motor_mode_override,'position')
            raise RuntimeError('checked failure')
        with patch.object(GraspSortingTask,'try_reposition_geometry',side_effect=fail):
            with self.assertRaises(RuntimeError):GraspSortingTask.try_reposition(task)
        self.assertFalse(hasattr(robot,'_grasp_motor_mode_override'))


class ContactPairGuardContract(unittest.TestCase):
    def planner(self,tool_x=0.,arm_x=2.,native_clear=True):
        spheres=torch.tensor([[[tool_x,0.,0.,.1],[arm_x,0.,0.,.1]]],dtype=torch.float64)
        sizes=torch.tensor([[[1.,1.,1.],[1.,1.,1.]]],dtype=torch.float64)
        poses=torch.tensor([[[0.,0.,0.,1.,0.,0.,0.],[0.,0.,0.,1.,0.,0.,0.]]],dtype=torch.float64)
        enabled=torch.tensor([[1,1]])
        config=SimpleNamespace(link_name_to_idx_map=dict(pad=0,arm=1),link_sphere_idx_map=torch.tensor([0,1]))
        planner=SimpleNamespace(_motion_gen_lock=nullcontext(),joint_names=['j'],
            tensor_args=SimpleNamespace(to_device=torch.as_tensor))
        planner.motion_gen=SimpleNamespace(world_collision=SimpleNamespace(
            _cube_tensor_list=[sizes,poses,enabled],_env_obbs_names=[['parcel','fixture']]),
            kinematics=SimpleNamespace(kinematics_config=config,get_state=lambda state:
                SimpleNamespace(get_link_spheres=lambda:spheres.repeat(len(state),1,1))))
        def set_states(states):
            for name,value in states:enabled[0,['parcel','fixture'].index(name)]=int(value)
        planner.set_obstacle_states=set_states
        def check_states(names,rows):
            self.assertEqual(enabled.tolist(),[[0,1]])
            return [native_clear]*len(rows)
        planner.check_states=check_states
        return planner,enabled

    def test_only_named_distal_contact_is_exempted_and_target_restored(self):
        planner,enabled=self.planner()
        report=check_distal_target_contact(planner,['j'],[[0.]],'parcel',['pad'])
        self.assertTrue(report['passed']);self.assertEqual(enabled.tolist(),[[1,1]])
        planner,enabled=self.planner(arm_x=0.)
        self.assertEqual(check_distal_target_contact(planner,['j'],[[0.]],'parcel',['pad'])['reason'],
            'non_distal_target_collision')
        self.assertEqual(enabled.tolist(),[[1,1]])

    def test_other_world_or_self_failure_is_never_ignored(self):
        planner,enabled=self.planner(native_clear=False)
        self.assertFalse(check_distal_target_contact(planner,['j'],[[0.]],'parcel',['pad'])['passed'])
        self.assertEqual(enabled.tolist(),[[1,1]])

    def test_target_state_restores_even_on_native_exception(self):
        planner,enabled=self.planner()
        planner.check_states=lambda *args:(_ for _ in ()).throw(RuntimeError('native failure'))
        with self.assertRaises(RuntimeError):
            check_distal_target_contact(planner,['j'],[[0.]],'parcel',['pad'])
        self.assertEqual(enabled.tolist(),[[1,1]])


class GuardedPushControlContract(unittest.TestCase):
    def enable_normal_controller(self,task,parameters):
        parameters['joint_acceleration_limits_rad_s2']=[5.]*6
        task.frame=lambda:np.eye(4)
        task.dynamics.tool_kinematics=Mock(side_effect=lambda rows,*args:
            dict(jacobians_base=np.repeat(np.eye(6)[None],len(rows),axis=0)))
        task.dynamics.static_reports=Mock(return_value=[dict(passed=True,static_torques_nm=[0.]*6)])
        task.scene['finger_contacts']=SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.zeros((1,2,3))))

    def fixture(self,directory):
        state=dict(q=np.zeros(6),target=np.zeros(6),steps=0)
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1))))
        robot.set_joint_position_target=lambda values,**kwargs:state.update(target=values.numpy()[0].copy())
        robot.set_joint_velocity_target=Mock()
        left=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
        right=SimpleNamespace(data=SimpleNamespace(force_matrix_w=torch.zeros((1,1,1,3))))
        scene={'left_parcel_contacts':left,'right_parcel_contacts':right}
        class Scene(dict):
            write_data_to_sim=Mock()
            update=Mock()
        sim=SimpleNamespace(current_time_step_index=0)
        def step(**kwargs):
            state['steps']+=1;state['q']=state['target'].copy();sim.current_time_step_index+=1
            left.data.force_matrix_w[0,0,0,0]=2. if state['steps']==1 else 31.
        sim.step=Mock(side_effect=step)
        curve=SimpleNamespace(times=np.asarray([0.,.01]),
            sample=lambda t:(np.ones(6)*t*.05,np.ones(6)*.05,np.zeros(6)),
            collision_samples=lambda **kwargs:np.zeros((2,6)))
        parameters=dict(velocity_limits_rad_s=[5.]*6)
        task=SimpleNamespace(attached=None,args=SimpleNamespace(physics_dt=.002),
            timing_parameters=lambda:dict(parameters),
            dynamics=SimpleNamespace(compute=Mock(return_value=(curve,{}))),
            planner=SimpleNamespace(update_obstacle_poses=Mock()),
            boxes=lambda:[],collision_boxes=lambda boxes:boxes,cycle_dir=Path(directory),
            hand=SimpleNamespace(set_angle=Mock()),robot=robot,drive_ids=[0],arm_ids=list(range(6)),
            q=lambda:state['q'].copy(),stop_arm=Mock(),update_hand_force_limit=Mock(),
            conveyor=SimpleNamespace(before_step=Mock(),after_step=Mock()),scene=Scene(scene),sim=sim)
        task.after_physics_step=task.conveyor.after_step
        plan=SimpleNamespace(success=True,positions=np.zeros((2,6)),joint_names=[f'joint{i}' for i in range(1,7)])
        return task,plan,state,parameters

    def test_force_guard_stops_real_steps_without_changing_free_motion_limits(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',
                    return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'])
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertTrue(report['observed_target_contact'])
            self.assertEqual(state['steps'],2);task.stop_arm.assert_called_once()
            self.assertEqual(parameters['velocity_limits_rad_s'],[5.]*6)
            self.assertEqual(task.dynamics.compute.call_args.args[2]['velocity_limits_rad_s'],[.15]*6)
            self.assertFalse(report['runtime_actor_pose_override'])
            self.assertFalse(report['physical_attachment_used'])

    def test_corrected_command_not_only_nominal_path_is_collision_checked(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',
                    side_effect=[dict(passed=True),dict(passed=False)]) as check:
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.])
            checked=check.call_args.args[2][1]
            self.assertFalse(np.allclose(checked,np.full(6,.0001)))
            self.assertEqual(state['steps'],0)
            self.assertEqual(report['reason'],'live_collision_guard')
            self.assertFalse(report['nominal_timing_certifies_corrected_path'])
            self.assertTrue(report['corrected_commands_collision_checked_each_tick'])

    def test_normal_controller_cannot_override_existing_force_guard(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.])
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertEqual(state['steps'],2)
            self.assertEqual(report['contact_force_guard_n'],30.)

    def test_mean_force_control_keeps_individual_peak_guard(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.],
                    normal_force_aggregation='mean')
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertEqual(report['contact_force_guard_n'],30.)
            self.assertEqual(state['steps'],2)

    def test_leveling_keeps_tangential_source_at_start_until_both_tips_load(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].body_names=['rq_left_inner_finger','rq_right_inner_finger']
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.],
                    normal_contact_pivot_robot_m=[0.,0.,.235],normal_tip_span_robot_m=[.028,0.,0.])
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertEqual(report['source_path_progress_s'],0.)
            self.assertFalse(report['two_tip_acquisition']['ready'])
            self.assertEqual(state['steps'],2)
            np.testing.assert_allclose(state['q'][[0,1,3,4,5]],0.)

    def test_stationary_acquisition_returns_held_endpoint_before_source_motion(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].body_names=['rq_left_inner_finger','rq_right_inner_finger']
            task.scene['finger_contacts'].data.net_forces_w[0,:,2]=2.5
            task.hold_arm_target=Mock()
            def step(**kwargs):
                state['steps']+=1;state['q']=state['target'].copy()
                task.sim.current_time_step_index+=1
                task.scene['left_parcel_contacts'].data.force_matrix_w[0,0,0,2]=2.5
                task.scene['right_parcel_contacts'].data.force_matrix_w[0,0,0,2]=2.5
            task.sim.step.side_effect=step
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.],
                    normal_contact_pivot_robot_m=[0.,0.,.235],normal_tip_span_robot_m=[.028,0.,0.],
                    stop_after_two_tip_acquisition=True,hold_final_target=True)
            self.assertEqual(report['reason'],'two_tip_contact_acquired')
            self.assertEqual(report['source_path_progress_s'],0.)
            self.assertEqual(state['steps'],25)
            self.assertTrue(report['final_target_preserved'])
            task.dynamics.compute.assert_not_called()
            task.dynamics.static_reports.assert_called_once()
            self.assertEqual(len(task.dynamics.tool_kinematics.call_args.args[0]),2)
            task.hold_arm_target.assert_called_once();task.stop_arm.assert_not_called()

    def test_acquisition_only_cannot_be_requested_without_two_tip_feedback(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,_,_=self.fixture(out)
            with self.assertRaises(ValueError):
                execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    stop_after_two_tip_acquisition=True)

    def test_tangent_drag_stops_on_one_tip_loss_without_waiting_for_force_spike(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].body_names=['rq_left_inner_finger','rq_right_inner_finger']
            task.scene['finger_contacts'].data.net_forces_w[0,:,2]=2.5
            task.dynamics.compute.return_value[0].times=np.asarray([0.,.1])
            task.hold_arm_target=Mock()
            def step(**kwargs):
                state['steps']+=1;state['q']=state['target'].copy();task.sim.current_time_step_index+=1
                for side in ('left','right'):
                    task.scene[f'{side}_parcel_contacts'].data.force_matrix_w[0,0,0,2]=2.5
                if state['steps']>=26:task.scene['finger_contacts'].data.net_forces_w[0,0,2]=0.
            task.sim.step.side_effect=step
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.],
                    normal_contact_pivot_robot_m=[0.,0.,.235],normal_tip_span_robot_m=[.028,0.,0.],
                    stop_on_two_tip_loss=True,hold_final_target=True)
            self.assertEqual(report['reason'],'two_tip_contact_lost')
            self.assertEqual(state['steps'],35)
            self.assertGreater(report['source_path_progress_s'],0.)
            self.assertLess(report['source_path_progress_s'],.1)
            self.assertEqual(report['contact_force_guard_n'],30.)
            task.hold_arm_target.assert_called_once();task.stop_arm.assert_not_called()

    def test_complete_loss_stops_before_a_recontact_force_burst(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].body_names=['rq_left_inner_finger','rq_right_inner_finger']
            task.scene['finger_contacts'].data.net_forces_w[0,:,2]=2.5
            task.dynamics.compute.return_value[0].times=np.asarray([0.,.1]);task.hold_arm_target=Mock()
            def step(**kwargs):
                state['steps']+=1;state['q']=state['target'].copy();task.sim.current_time_step_index+=1
                force=2.5 if state['steps']<26 else 0. if state['steps']==26 else 35.
                task.scene['finger_contacts'].data.net_forces_w[0,:,2]=force
                for side in ('left','right'):
                    task.scene[f'{side}_parcel_contacts'].data.force_matrix_w[0,0,0,2]=force
            task.sim.step.side_effect=step
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.],
                    normal_contact_pivot_robot_m=[0.,0.,.235],normal_tip_span_robot_m=[.028,0.,0.],
                    stop_on_two_tip_loss=True,hold_final_target=True)
            self.assertEqual(report['reason'],'two_tip_contact_lost')
            self.assertEqual(state['steps'],26)
            self.assertTrue(report['two_tip_retention']['both_tips_unloaded'])
            self.assertEqual(report['contact_force_guard_n'],30.)
            self.assertTrue(report['measured_hold_after_complete_contact_loss'])
            self.assertFalse(report['final_target_preserved'])
            task.hold_arm_target.assert_not_called();task.stop_arm.assert_called_once()

    def test_captured_contact_feedforward_is_fixed_and_subtracts_external_reaction(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.args.pusher_gravity_feedforward=True
            parameters['effort_limits_nm']=[16.]*6
            task.robot.data.joint_effort_limits=torch.ones((1,6))*16.
            task.robot.data.joint_effort_target=torch.zeros((1,6))
            task.robot.write_joint_effort_limit_to_sim=Mock()
            task.robot.set_joint_effort_target=Mock()
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)), \
                    patch('isaaclab_pipeline.grasp_arm_feedforward.GravityFeedforward',
                        return_value=SimpleNamespace(sample=lambda t:np.ones(6)*10.)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    normal_force_normal_robot=[0.,0.,1.],captured_contact_wrench_robot=[0.,0.,2.,0.,0.,0.])
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertEqual(state['steps'],2)
            expected=np.asarray([10.,10.,8.,10.,10.,10.])
            for call in task.robot.set_joint_effort_target.call_args_list[:-1]:
                np.testing.assert_allclose(call.args[0].numpy()[0],expected)
            np.testing.assert_allclose(task.robot.set_joint_effort_target.call_args_list[-1].args[0].numpy(),0.)
            caps=task.robot.write_joint_effort_limit_to_sim.call_args_list
            np.testing.assert_allclose(caps[0].args[0].numpy()[0],16.-abs(expected))
            np.testing.assert_allclose(caps[-1].args[0].numpy()[0],[16.]*6)
            with np.load(Path(out)/'captured_contact_feedforward.npz') as data:
                self.assertTrue(data['command_executed'].all())
                np.testing.assert_allclose(data['trace'][:,13:],np.tile(expected,(2,1)))

    def test_contact_feedforward_over_budget_never_advances_physics(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.args.pusher_gravity_feedforward=True;parameters['effort_limits_nm']=[16.]*6
            task.robot.data.joint_effort_limits=torch.ones((1,6))*16.
            task.robot.data.joint_effort_target=torch.zeros((1,6))
            task.robot.write_joint_effort_limit_to_sim=Mock()
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)), \
                    patch('isaaclab_pipeline.grasp_arm_feedforward.GravityFeedforward',
                        return_value=SimpleNamespace(sample=lambda t:np.ones(6)*10.)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    normal_force_normal_robot=[0.,0.,1.],captured_contact_wrench_robot=[0.,0.,-10.,0.,0.,0.])
            self.assertFalse(report['executed']);self.assertEqual(state['steps'],0)
            self.assertEqual(report['reason'],'captured_contact_load_effort_budget')

    def test_normal_feedback_uses_unlabelled_resultants_not_target_filtered_force(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].data.net_forces_w[0,:,2]=3.
            task.scene['left_parcel_contacts'].data.force_matrix_w[0,0,0,2]=20.
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,normal_force_normal_robot=[0.,0.,1.])
            self.assertEqual(report['normal_following_final']['normal_force_n'],3.)
            self.assertEqual(report['normal_following_final']['normal_offset_m'],0.)
            self.assertTrue(report['contact_guard_includes_all_finger_contacts'])

    def test_non_target_finger_force_also_stops_guarded_entry(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out);self.enable_normal_controller(task,parameters)
            task.scene['finger_contacts'].data.net_forces_w[0,0,2]=35.
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],unfiltered_force_guard=True)
            self.assertEqual(state['steps'],1)
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertFalse(report['normal_force_following'])

    def test_live_collision_rejection_does_not_advance_physics(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,_=self.fixture(out)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',
                    side_effect=[dict(passed=True),dict(passed=False)]):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'])
            self.assertFalse(report['executed']);self.assertEqual(state['steps'],0)
            self.assertEqual(report['reason'],'live_collision_guard')
            task.sim.step.assert_not_called();task.stop_arm.assert_called_once()

    def test_supported_edge_guard_rejects_before_any_command_or_step(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,parameters=self.fixture(out)
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_joint_speed_limit_rad_s=.03,live_support_guard=lambda:dict(passed=False))
            self.assertEqual(report['reason'],'live_support_guard')
            self.assertFalse(report['executed']);self.assertEqual(state['steps'],0)
            self.assertEqual(parameters['velocity_limits_rad_s'],[5.]*6)
            self.assertEqual(task.dynamics.compute.call_args.args[2]['velocity_limits_rad_s'],[.03]*6)
            task.stop_arm.assert_called_once()

    def test_contact_mode_cannot_raise_original_guarded_speed_cap(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,_,_=self.fixture(out)
            for speed in (.16,0.,float('nan')):
                with self.assertRaises(ValueError):
                    execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],contact_joint_speed_limit_rad_s=speed)

    def test_contact_acquisition_holds_reference_only_after_continuous_samples(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,state,_=self.fixture(out);task.hold_arm_target=Mock()
            values=iter([4.,0.,4.,4.,4.])
            def step(**kwargs):
                state['steps']+=1;state['q']=state['target'].copy()
                task.sim.current_time_step_index+=1
                task.scene['left_parcel_contacts'].data.force_matrix_w[0,0,0,0]=next(values)
            task.sim.step.side_effect=step
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_acquisition_force_n=3.,hold_final_target=True)
            self.assertEqual(report['reason'],'contact_acquired')
            self.assertEqual(state['steps'],5)
            self.assertTrue(report['final_target_preserved'])
            task.hold_arm_target.assert_called_once();task.stop_arm.assert_not_called()
            # The actuator API rounds the float64 reference to float32.
            np.testing.assert_allclose(report['final_command_joints_rad'],state['target'],rtol=1e-7,atol=1e-10)

    def test_acquisition_never_overrides_force_guard(self):
        with tempfile.TemporaryDirectory() as out:
            task,plan,_,_=self.fixture(out);task.hold_arm_target=Mock()
            with patch('isaaclab_pipeline.grasp_reposition.check_distal_target_contact',return_value=dict(passed=True)):
                report=execute_guarded_push(task,plan,dict(name='parcel',index=0),['pad'],
                    contact_acquisition_force_n=3.,hold_final_target=True)
            self.assertEqual(report['reason'],'contact_force_guard')
            self.assertFalse(report['final_target_preserved'])
            task.stop_arm.assert_called_once();task.hold_arm_target.assert_not_called()


if __name__=='__main__':
    unittest.main()
