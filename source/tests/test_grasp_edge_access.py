import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_edge_access import (calibrated_edge_frame,edge_access_request,
    edge_support_screen,MAX_EDGE_OVERHANG_M,observed_upper_plane)
from isaaclab_pipeline.grasp_reposition import observed_push_proposals,pad_push_geometry
from isaaclab_pipeline.grasp_edge_access import observed_top_drag_proposals
from isaaclab_pipeline.grasp_reposition import closed_tip_push_geometry,spread_tip_drag_geometry,pad_side_drag_geometry,loaded_tip_drag_geometry
from isaaclab_pipeline.grasp_top_drag import live_edge_guard
from types import SimpleNamespace


class EdgeAccessContract(unittest.TestCase):
    def test_loaded_tips_preserve_actual_pad_geometry(self):
        geometry=loaded_tip_drag_geometry()
        np.testing.assert_allclose(geometry['contact_points_grasp_m'],
            spread_tip_drag_geometry(.7)['contact_points_grasp_m'])
        self.assertEqual(geometry['contact_mode'],'loaded-tips')
        self.assertTrue(all(name.endswith('_pad') for name in geometry['allowed_contact_links']))
        for angle in (.3,float('nan')):
            with self.assertRaises(ValueError):loaded_tip_drag_geometry(angle)

    def test_loaded_leveling_angle_has_separated_coplanar_pad_tips(self):
        for angle in (.55,.66):
            geometry=loaded_tip_drag_geometry(angle)
            tips=np.asarray(geometry['contact_points_grasp_m'])
            self.assertGreater(np.linalg.norm(tips[0]-tips[1]),.01)
            self.assertLess(np.ptp(tips[:,2]),1.e-10)

    def test_partial_loaded_stroke_does_not_reenable_grasp(self):
        from isaaclab_pipeline.grasp_top_drag import edge_retry_after_stroke
        event=dict(contact_mode='loaded-tips',observed_change=dict(changed=True),
            outward_tool_travel_m=.03,final_support=dict(passed=True))
        self.assertFalse(edge_retry_after_stroke(event))
        event['proposal']=dict(edge_access=dict(partial_observed_stroke=True))
        self.assertFalse(edge_retry_after_stroke(event))
        event['proposal']['edge_access']['partial_observed_stroke']=False
        self.assertTrue(edge_retry_after_stroke(event))

    def test_upper_plane_excludes_vertical_front_face_and_never_reads_truth(self):
        top=self.points();x,z=np.meshgrid(np.linspace(-.06,.06,32),np.linspace(.02,.12,32))
        side=np.column_stack((x.ravel(),np.full(x.size,-.325),z.ravel()))
        plane=observed_upper_plane(np.vstack((top,side)),[0.,0.,1.])
        self.assertIsNotNone(plane)
        np.testing.assert_allclose(plane['normal'],[0.,0.,1.],atol=1.e-7)
        self.assertLess(plane['residual_p90_m'],.002)
        self.assertIn('observed',plane['source'])

    def test_long_pad_side_uses_actual_closed_geometry_and_only_rubber_contact_links(self):
        geometry=pad_side_drag_geometry()
        points=np.asarray(geometry['contact_points_grasp_m'])
        self.assertEqual(points.shape,(4,3))
        np.testing.assert_allclose(points[:,1],-.015,atol=1.e-10)
        self.assertTrue(all(name.endswith('_pad') for name in geometry['allowed_contact_links']))
        self.assertAlmostEqual(np.ptp(points[:,2]),.02)
        with self.assertRaises(ValueError):pad_side_drag_geometry(.3)

    def test_pad_side_normal_and_inward_tool_heading_come_from_observed_surface(self):
        from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
        support=dict(self.support(),center=[0.,.3,0.]);points=self.points()+[0.,.3,0.]
        geometry=pad_side_drag_geometry()
        rows=observed_top_drag_proposals(points,support,dict(min=[-.3,-.06,0.],max=[.3,.66,.7]),
            [0.,0.,1.],geometry)
        self.assertGreater(len(rows),0)
        first=rows[0];rotation=quat_wxyz_to_matrix(first['quaternion_wxyz'])
        np.testing.assert_allclose(rotation@geometry['contact_normal_grasp_m'],[0.,0.,-1.],atol=1.e-8)
        self.assertLess(rotation[:,2]@first['direction_robot'],-.99)
        self.assertFalse(first['physical_object_pose_used_for_proposal'])
        self.assertEqual(first['contact_mode'],'pad-side')
        np.testing.assert_allclose(first['end_position_robot_m']-first['press_position_robot_m'],
            first['requested_object_shift_m']*first['direction_robot'])

    def test_partial_stroke_does_not_assume_hidden_front_equals_observed_extent(self):
        workspace=dict(min=[-.3,-.36,0.],max=[.3,.36,.7])
        near=self.points();far=near+[0.,.2,0.]
        self.assertIsNone(edge_access_request(far,self.support(),workspace,[0.,0.,1.],[0.,-.6,0.]))
        request=edge_access_request(far,self.support(),workspace,[0.,0.,1.],[0.,-.6,0.],stroke_limit_m=.02)
        self.assertTrue(request['partial_observed_stroke'])
        self.assertEqual(request['requested_object_shift_m'],.02)
        self.assertGreater(request['estimated_remaining_shift_m'],.1)
        self.assertFalse(request['parcel_truth_used_for_action'])
        for value in (0.,.2,float('nan')):
            with self.assertRaises(ValueError):
                edge_access_request(near,self.support(),workspace,[0.,0.,1.],[0.,-.6,0.],stroke_limit_m=value)

    def support(self):
        return dict(center=[0.,0.,0.],dimensions=[.6,.72,.06],quaternion_wxyz=[1.,0.,0.,0.])

    def points(self):
        x,y=np.meshgrid(np.linspace(-.06,.06,32),np.linspace(-.325,-.175,32))
        return np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.12)))

    def test_observed_request_exposes_only_near_side_and_is_bounded(self):
        workspace=dict(min=[-.3,-.36,0.],max=[.3,.36,.7])
        request=edge_access_request(self.points(),self.support(),workspace,[0.,0.,1.],[0.,-.6,0.])
        self.assertAlmostEqual(request['requested_object_shift_m'],.06)
        self.assertFalse(request['parcel_truth_used_for_action'])
        np.testing.assert_allclose(request['direction_robot'],[0.,-1.,0.])
        np.testing.assert_allclose(request['workspace_bounds_robot_m']['min'],[-.3,-.36-MAX_EDGE_OVERHANG_M,0.])
        np.testing.assert_allclose(request['workspace_bounds_robot_m']['max'],workspace['max'])
        self.assertIsNone(edge_access_request(self.points()+[0.,.2,0.],self.support(),workspace,[0.,0.,1.],[0.,-.6,0.]))
        shorter=edge_access_request(self.points(),self.support(),workspace,[0.,0.,1.],[0.,-.6,0.],goal_overhang_m=.015)
        self.assertAlmostEqual(shorter['requested_object_shift_m'],.05)
        with self.assertRaises(ValueError):
            edge_access_request(self.points(),self.support(),workspace,[0.,0.,1.],[0.,-.6,0.],goal_overhang_m=.04)

    def test_small_overhang_retains_center_but_full_fall_is_rejected(self):
        target=dict(center=[0.,-.25,.075],dimensions=[.12,.15,.09],quaternion_wxyz=[1.,0.,0.,0.])
        proof=edge_support_screen(target,self.support(),[0.,0.,1.],[0.,-1.,0.],.06,[0.,-.6,0.])
        self.assertTrue(proof['passed'])
        self.assertAlmostEqual(proof['final_overhang_m'],.025)
        self.assertAlmostEqual(proof['minimum_center_margin_m'],.05)
        self.assertTrue(proof['static_screen_only'])
        self.assertFalse(edge_support_screen(target,self.support(),[0.,0.,1.],[0.,-1.,0.],.10,[0.,-.6,0.])['passed'])

    def test_bounded_end_overhang_requires_real_support_intersection_margin(self):
        target=dict(center=[.255,0.,.075],dimensions=[.12,.15,.09],quaternion_wxyz=[1.,0.,0.,0.])
        args=(target,self.support(),[0.,0.,1.],[0.,-1.,0.],0.,[0.,-.6,0.])
        self.assertFalse(edge_support_screen(*args)['passed'])
        report=edge_support_screen(*args,allow_end_overhang=True)
        self.assertTrue(report['passed'])
        self.assertAlmostEqual(report['maximum_board_end_overhang_m'],.015)
        self.assertGreaterEqual(report['minimum_support_intersection_margin_m'],.03)
        target['center'][0]=.275
        self.assertFalse(edge_support_screen(*args,allow_end_overhang=True)['passed'])
        target['center'][0]=.255;target['dimensions'][0]=.18
        self.assertFalse(edge_support_screen(*args,allow_end_overhang=True)['passed'])

    def test_calibrated_low_contact_is_not_derived_from_parcel_truth(self):
        hand=pad_push_geometry(.7,distal_edge=True)
        rows=observed_push_proposals(self.points(),[0.,0.,1.],hand,
            dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),distance_m=.06,directions_robot=[[0.,-1.,0.]],
            contact_plane_point_robot=[0.,0.,.03],contact_height_m=.012)
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(rows[0]['contact_point_robot_m'][2],.042)
        self.assertFalse(rows[0]['physical_object_pose_used_for_proposal'])

    def test_support_projection_respects_slope_gravity_and_robot_frame(self):
        r=Rotation.from_euler('y',15.,degrees=True)
        support=dict(self.support(),quaternion_wxyz=r.as_quat()[[3,0,1,2]])
        target=dict(center=r.apply([0.,-.25,.075]),dimensions=[.12,.15,.09],
            quaternion_wxyz=support['quaternion_wxyz'])
        proof=edge_support_screen(target,support,[0.,0.,1.],[0.,-1.,0.],.06,[0.,-.6,0.])
        self.assertTrue(proof['passed'])
        self.assertTrue(proof['conditions']['proxy_footprint_margin'])

    def test_ambiguous_or_non_tangent_calibration_is_rejected(self):
        with self.assertRaises(ValueError):calibrated_edge_frame(self.support(),[0.,0.,1.])
        with self.assertRaises(ValueError):
            observed_push_proposals(self.points(),[0.,0.,1.],pad_push_geometry(.7),
                dict(min=[-.5,-.5,0.],max=[.5,.5,1.]),directions_robot=[[0.,0.,1.]])

    def test_top_drag_uses_visible_patch_then_normal_press_then_tangent_slide(self):
        support=dict(self.support(),center=[0.,.3,0.])
        points=self.points()+[0.,.3,0.]
        rows=observed_top_drag_proposals(points,support,dict(min=[-.3,-.06,0.],max=[.3,.66,.7]),
            [0.,0.,1.],closed_tip_push_geometry())
        self.assertGreater(len(rows),0)
        self.assertEqual([row['lateral_patch_offset_m'] for row in rows[:3]],[0.,-.01,.01])
        self.assertEqual([row['roll_rad'] for row in rows[:3]],[0.,0.,0.])
        for row in rows:
            np.testing.assert_allclose(row['press_position_robot_m']-row['start_position_robot_m'],[0.,0.,-.012])
            delta=row['end_position_robot_m']-row['press_position_robot_m']
            self.assertAlmostEqual(float(delta@[0.,0.,1.]),0.)
            self.assertAlmostEqual(float(np.linalg.norm(delta)),row['requested_object_shift_m'])
            self.assertFalse(row['physical_object_pose_used_for_proposal'])

    def test_live_guard_stops_rotation_even_when_center_still_supported(self):
        support=dict(self.support(),center=[0.,.3,0.])
        target=dict(name='parcel_00',index=0,center=[0.,.05,.075],dimensions=[.12,.15,.09],
            quaternion_wxyz=[1.,0.,0.,0.])
        task=SimpleNamespace(boxes=lambda:[target],collision_boxes=lambda boxes:boxes)
        self.assertTrue(live_edge_guard(task,target,support,[0.,0.,1.],[0.,-1.,0.],np.eye(3))['passed'])
        target['quaternion_wxyz']=Rotation.from_euler('z',6.,degrees=True).as_quat()[[3,0,1,2]]
        proof=live_edge_guard(task,target,support,[0.,0.,1.],[0.,-1.,0.],np.eye(3))
        self.assertFalse(proof['passed'])
        self.assertAlmostEqual(proof['tilt_from_initial_rad'],0.)
        self.assertAlmostEqual(proof['twist_about_support_normal_rad'],np.deg2rad(6.))
        self.assertTrue(live_edge_guard(task,target,support,[0.,0.,1.],[0.,-1.,0.],np.eye(3),during_motion=False)['passed'])

    def test_spread_tips_are_centered_and_each_has_observed_support(self):
        geometry=spread_tip_drag_geometry(.4)
        tips=geometry['contact_points_grasp_m']
        np.testing.assert_allclose(tips.mean(axis=0),geometry['contact_point_grasp_m'])
        self.assertGreater(geometry['tip_span_m'],.06)
        self.assertLess(geometry['tip_span_m'],.08)
        support=dict(self.support(),center=[0.,.3,0.])
        workspace=dict(min=[-.3,-.06,0.],max=[.3,.66,.7])
        rows=observed_top_drag_proposals(self.points()+[0.,.3,0.],support,workspace,[0.,0.,1.],geometry)
        self.assertTrue(rows)
        families=[row['patch_family'] for row in rows]
        if 'expanded_visible' in families:
            boundary=families.index('expanded_visible')
            self.assertTrue(all(value=='central' for value in families[:boundary]))
            self.assertTrue(all(value=='expanded_visible' for value in families[boundary:]))
        for row in rows:
            self.assertEqual(np.asarray(row['observed_tip_points_robot_m']).shape,(2,3))
            self.assertLessEqual(row['observed_tip_height_spread_m'],.003)
        invisible=dict(geometry,contact_points_grasp_m=tips+[[1.,0.,0.],[-1.,0.,0.]])
        self.assertEqual(observed_top_drag_proposals(self.points()+[0.,.3,0.],support,workspace,[0.,0.,1.],invisible),[])

    def test_spread_geometry_rejects_invalid_angles_and_missing_tip_depth(self):
        for value in (-.1,.8,np.nan):
            with self.assertRaises(ValueError):spread_tip_drag_geometry(value)
        support=dict(self.support(),center=[0.,.3,0.])
        geometry=spread_tip_drag_geometry(.4)
        geometry['contact_points_grasp_m']=[[np.nan,0.,0.]]
        with self.assertRaises(ValueError):
            observed_top_drag_proposals(self.points()+[0.,.3,0.],support,
                dict(min=[-.3,-.06,0.],max=[.3,.66,.7]),[0.,0.,1.],geometry)

    def test_spread_tips_follow_observed_top_not_chute_plane(self):
        support=dict(self.support(),center=[0.,.3,0.])
        points=self.points()+[0.,.3,0.]
        points[:,2]+=.15*points[:,0]
        rows=observed_top_drag_proposals(points,support,
            dict(min=[-.3,-.06,0.],max=[.3,.66,.7]),[0.,0.,1.],spread_tip_drag_geometry(.4))
        self.assertTrue(rows)
        expected=np.asarray([-.15,0.,1.]);expected/=np.linalg.norm(expected)
        for row in rows:
            np.testing.assert_allclose(row['contact_normal_robot'],expected,atol=1e-8)
            rotation=Rotation.from_quat(np.asarray(row['quaternion_wxyz'])[[1,2,3,0]]).as_matrix()
            np.testing.assert_allclose(rotation[:,2],-expected,atol=1e-8)
            self.assertLess(row['observed_tip_height_spread_m'],1e-8)

    def test_rotated_footprint_does_not_accept_empty_aabb_corners(self):
        support=dict(self.support(),center=[0.,.3,0.])
        target=dict(center=[0.,.05,.13],dimensions=[.08,.14,.08],
            quaternion_wxyz=Rotation.from_euler('z',45.,degrees=True).as_quat()[[3,0,1,2]])
        report=edge_support_screen(target,support,[.4,-.4,1.],[0.,-1.,0.],0.)
        self.assertFalse(report['passed'])
        self.assertFalse(report['conditions']['proxy_footprint_margin'])
        self.assertTrue(report['conditions']['support_center_margin'])
        self.assertLess(report['minimum_projected_footprint_margin_m'],.03)

    def test_supported_yaw_retains_tilt_and_exact_footprint_checks(self):
        support=dict(self.support(),center=[0.,.3,0.])
        target=dict(name='parcel_00',index=0,center=[0.,.05,.075],dimensions=[.12,.15,.09],
            quaternion_wxyz=Rotation.from_euler('z',8.,degrees=True).as_quat()[[3,0,1,2]])
        task=SimpleNamespace(boxes=lambda:[target],collision_boxes=lambda boxes:boxes)
        args=(task,target,support,[0.,0.,1.],[0.,-1.,0.],np.eye(3))
        self.assertFalse(live_edge_guard(*args)['passed'])
        report=live_edge_guard(*args,orientation_policy='supported-yaw')
        self.assertTrue(report['passed'])
        self.assertAlmostEqual(report['tilt_from_initial_rad'],0.)
        self.assertAlmostEqual(report['maximum_tilt_rad'],np.deg2rad(5.))
        target['quaternion_wxyz']=Rotation.from_euler('xz',[6.,8.],degrees=True).as_quat()[[3,0,1,2]]
        self.assertFalse(live_edge_guard(*args,orientation_policy='supported-yaw')['passed'])
        with self.assertRaises(ValueError):live_edge_guard(*args,orientation_policy='ignore')


    def test_spread_contact_searches_alternatives_to_wrinkled_central_patch(self):
        support=dict(self.support(),center=[0.,.3,0.])
        points=self.points()+[0.,.3,0.]
        strip=abs(points[:,0])<.015
        points[strip,2]+=.015*np.sin(400.*points[strip,0])
        rows=observed_top_drag_proposals(points,support,
            dict(min=[-.3,-.06,0.],max=[.3,.66,.7]),[0.,0.,1.],spread_tip_drag_geometry(.6))
        self.assertTrue(rows)
        self.assertTrue(any(abs(row['lateral_patch_offset_m'])>.01 for row in rows))
        self.assertTrue(all(row['observed_tip_height_spread_m']<=.003 for row in rows))

    def test_shorter_observed_goal_preserves_hard_proxy_overhang_limit(self):
        support=dict(self.support(),center=[0.,.3,0.])
        workspace=dict(min=[-.3,-.06,0.],max=[.3,.66,.7])
        points=self.points()+[0.,.3,0.]
        proxy=dict(center=[0.,.05,.075],dimensions=[.12,.194,.09],quaternion_wxyz=[1.,0.,0.,0.])
        results=[]
        for goal in (.015,.010):
            request=edge_access_request(points,support,workspace,[0.,0.,1.],goal_overhang_m=goal)
            report=edge_support_screen(proxy,support,[0.,0.,1.],request['direction_robot'],request['requested_object_shift_m'])
            results.append(report)
        self.assertFalse(results[0]['passed'])
        self.assertTrue(results[1]['passed'])
        self.assertEqual(results[1]['allowed_overhang_m'],MAX_EDGE_OVERHANG_M)


if __name__=='__main__':unittest.main()
