import unittest
import ast
from pathlib import Path
from unittest.mock import Mock,patch
from types import SimpleNamespace
import numpy as np

from isaaclab_pipeline.grasp_edge_access import observed_edge_push_proposals,live_side_push_support,edge_support_screen
from isaaclab_pipeline.grasp_reposition import pad_push_geometry,cache_reposition_observation


class ObservedEdgePushTests(unittest.TestCase):
    def setUp(self):
        x,y=np.meshgrid(np.linspace(-.06,.06,32),np.linspace(-.325,-.175,32))
        self.points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.12)))
        self.support=dict(center=[0.,.3,0.],dimensions=[.6,.72,.06],quaternion_wxyz=[1.,0.,0.,0.])
        self.points+=[0.,.3,0.]
        self.workspace=dict(min=[-.3,-.06,0.],max=[.3,.66,.7])

    def test_partial_direction_comes_from_calibrated_edge_not_pca(self):
        rows=observed_edge_push_proposals(self.points,self.support,self.workspace,[0.,0.,1.],
            pad_push_geometry(.7,side=-1),stroke_limit_m=.025)
        self.assertGreater(len(rows),0)
        for row in rows:
            np.testing.assert_allclose(row['direction_robot'],[0.,-1.,0.])
            self.assertEqual(row['requested_object_shift_m'],.025)
            self.assertTrue(row['edge_access']['partial_observed_stroke'])
            self.assertFalse(row['physical_object_pose_used_for_proposal'])
            self.assertFalse(row['edge_access']['parcel_truth_used_for_action'])
            np.testing.assert_allclose(row['end_position_robot_m']-row['start_position_robot_m'],
                row['direction_robot']*(.025+.02))

    def test_invalid_stroke_rejected(self):
        for stroke in (0.,.101,float('nan')):
            with self.assertRaises(ValueError):
                observed_edge_push_proposals(self.points,self.support,self.workspace,[0.,0.,1.],
                    pad_push_geometry(.7,side=-1),stroke_limit_m=stroke)

    def test_sideways_pusher_preserves_observed_contact_and_push_face_normal(self):
        from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
        rows=observed_edge_push_proposals(self.points,self.support,self.workspace,[0.,0.,1.],
            pad_push_geometry(.7,side=-1),stroke_limit_m=.025,face_rolls_deg=(0.,-90.,90.))
        flat=[row for row in rows if row['pitch_deg']==0.]
        self.assertEqual({row['face_roll_deg'] for row in flat},{0.,-90.,90.})
        for row in flat:
            rotation=quat_wxyz_to_matrix(row['quaternion_wxyz'])
            np.testing.assert_allclose(-rotation[:,0],row['direction_robot'],atol=1e-14)
            np.testing.assert_allclose(np.array(row['start_position_robot_m'])+
                .02*np.array(row['direction_robot'])+rotation@row['contact_point_grasp_m'],
                row['contact_point_robot_m'],atol=1e-14)
            if row['face_roll_deg']:
                self.assertAlmostEqual(float(rotation[:,2]@[0.,0.,1.]),0.,places=12)
            self.assertEqual(row['edge_access']['maximum_overhang_m'],.035)

    def test_smaller_observed_goal_changes_action_not_physical_support_limit(self):
        rows=observed_edge_push_proposals(self.points,self.support,self.workspace,[0.,0.,1.],
            pad_push_geometry(.7,side=-1),stroke_limit_m=.1,goal_overhang_m=.01)
        self.assertTrue(rows)
        request=rows[0]['edge_access']
        self.assertAlmostEqual(request['requested_object_shift_m'],.045)
        self.assertEqual(request['maximum_overhang_m'],.035)
        self.assertEqual(request['support_center_margin_m'],.030)

    def test_narrow_pedestal_is_explicit_finite_and_keeps_original_default(self):
        from isaaclab_pipeline.scene2_conveyor import grasp_pedestal_depth
        self.assertEqual(grasp_pedestal_depth('.24'),.24)
        self.assertEqual(grasp_pedestal_depth('.16'),.16)
        for value in (0.,.159,.241,float('nan')):
            with self.assertRaises(ValueError):grasp_pedestal_depth(value)

    def test_same_capture_fragment_cannot_replace_complete_instance_but_new_frame_can(self):
        cache={}
        def observation(count,capture):return dict(points=np.zeros((count,3)),capture_id=capture)
        complete=observation(4383,'frame1');fragment=observation(318,'frame1')
        self.assertTrue(cache_reposition_observation(cache,4,complete))
        self.assertFalse(cache_reposition_observation(cache,4,fragment))
        self.assertIs(cache[4],complete)
        replacement=observation(320,'frame2')
        self.assertTrue(cache_reposition_observation(cache,4,replacement))
        self.assertIs(cache[4],replacement)
        larger=observation(1000,'frame2')
        self.assertTrue(cache_reposition_observation(cache,4,larger))
        self.assertIs(cache[4],larger)

    def test_fixture_forwards_piper_execution_and_gripper_options(self):
        source=ast.parse((Path(__file__).resolve().parents[1]/'scripts/run_grasp_reposition_fixture.py').read_text())
        config=next(node.value for node in ast.walk(source) if isinstance(node,ast.Assign) and
            any(isinstance(target,ast.Name) and target.id=='config' for target in node.targets))
        fields={entry.arg:entry.value for entry in config.keywords}
        for name in ('headless','gripper_controller','gripper_force_model','grasp_insertion_mode','num_grasps',
                'contact_policy','planning_backend','edge_goal_overhang_m','jaw_release_center_world_xy'):
            self.assertIsInstance(fields[name],ast.Attribute)
            self.assertEqual(fields[name].value.id,'args')
            self.assertEqual(fields[name].attr,name)
        self.assertIs(fields['record_video'].value,False)

    def test_camera_ablation_import_uses_the_existing_scene_pose_helper(self):
        source=ast.parse((Path(__file__).resolve().parents[1]/'scripts/run_grasp_reposition_fixture.py').read_text())
        modules=[node.module for node in ast.walk(source) if isinstance(node,ast.ImportFrom) and
            any(name.name=='ros_camera_look_at_quaternion' for name in node.names)]
        self.assertEqual(modules,['isaaclab_pipeline.scene'])
        from isaaclab_pipeline.scene import ros_camera_look_at_quaternion
        pose=ros_camera_look_at_quaternion([-.85,-.7,1.],[-.26,0.,.34])
        self.assertEqual(np.asarray(pose).shape,(4,))
        self.assertAlmostEqual(float(np.linalg.norm(pose)),1.)

    def test_opt_in_reuses_existing_push_executor_and_restores_hand_mode(self):
        from isaaclab_pipeline.grasp_execution import GraspSortingTask
        task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True,parcel_edge_push=True,
            reposition_stroke_distances_m=(.05,.025)),attached=None,
            robot=SimpleNamespace(_grasp_motor_mode_override='hybrid'))
        with patch.object(GraspSortingTask,'try_reposition_geometry',return_value=False) as run:
            self.assertFalse(GraspSortingTask.try_reposition(task))
        self.assertEqual([call.args[1]['requested_shift_m'] for call in run.call_args_list],[.05,.025])
        self.assertTrue(all(call.args[1]['edge_push'] for call in run.call_args_list))
        self.assertTrue(all(call.args[1]['pad_side']==-1 for call in run.call_args_list))
        self.assertEqual(task.robot._grasp_motor_mode_override,'hybrid')

    def test_low_contact_uses_calibrated_plane_not_object_truth(self):
        rows=observed_edge_push_proposals(self.points,self.support,self.workspace,[0.,0.,1.],
            pad_push_geometry(.7,side=-1,distal_edge=True),contact_height_m=.02)
        self.assertGreater(len(rows),0)
        for row in rows:
            self.assertAlmostEqual(row['contact_point_robot_m'][2],.05)
            self.assertEqual(row['calibrated_contact_height_m'],.02)
            self.assertFalse(row['physical_object_pose_used_for_proposal'])

    def test_side_push_rechecks_supported_rotation_and_rejects_edge_fall(self):
        from scipy.spatial.transform import Rotation
        target=dict(index=0,name='parcel_00',center=[0.,.06,.09],dimensions=[.12,.15,.09],
            quaternion_wxyz=Rotation.from_euler('x',10.,degrees=True).as_quat()[[3,0,1,2]])
        task=SimpleNamespace(boxes=lambda:[target],collision_boxes=lambda boxes:boxes)
        report=live_side_push_support(task,target,self.support,[0.,0.,1.],[0.,-1.,0.])
        self.assertTrue(report['passed'])
        target['center']=[0.,-.12,.09]
        self.assertFalse(live_side_push_support(task,target,self.support,[0.,0.,1.],[0.,-1.,0.])['passed'])

    def test_source_box_hull_matches_old_obb_support_and_asymmetric_mesh_uses_real_extent(self):
        import itertools
        target=dict(center=[0.,.06,.09],dimensions=[.12,.15,.09],quaternion_wxyz=[1.,0.,0.,0.])
        vertices=np.asarray(list(itertools.product((-1.,1.),repeat=3)))*np.array(target['dimensions'])/2
        original=edge_support_screen(target,self.support,[0.,0.,1.],[0.,-1.,0.],.01)
        exact=edge_support_screen(target,self.support,[0.,0.,1.],[0.,-1.,0.],.01,source_vertices_local=vertices)
        self.assertEqual(original['conditions'],exact['conditions'])
        self.assertAlmostEqual(original['maximum_overhang_m'],exact['maximum_overhang_m'])
        trimmed=vertices.copy();trimmed[trimmed[:,1]<0.,1]+=.02
        narrower=edge_support_screen(target,self.support,[0.,0.,1.],[0.,-1.,0.],.01,source_vertices_local=trimmed)
        self.assertAlmostEqual(original['maximum_overhang_m']-narrower['maximum_overhang_m'],.02)
        with self.assertRaises(ValueError):
            edge_support_screen(target,self.support,[0.,0.,1.],[0.,-1.,0.],.01,source_vertices_local=vertices*2)


if __name__=='__main__':unittest.main()
