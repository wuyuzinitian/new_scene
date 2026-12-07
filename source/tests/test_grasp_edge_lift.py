import unittest

import numpy as np

from isaaclab_pipeline.geometry import quat_wxyz_to_matrix
from isaaclab_pipeline.grasp_asset import PAD_LINKS
from isaaclab_pipeline.grasp_edge_lift import observed_edge_lift_proposal


class ObservedEdgeLiftGeometry(unittest.TestCase):
    def case(self):
        support=dict(center=[0.,.5,0.],dimensions=[.6,.72,.06],quaternion_wxyz=[1.,0.,0.,0.])
        x,y=np.meshgrid(np.linspace(-.10,.10,25),np.linspace(.12,.30,25))
        points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.12)))
        hand=dict(contact_axis='outer_face',pad_side=1,distal_edge_contact=True,hand_angle_rad=.7,
            contact_point_grasp_m=[.0075,0.,.21],allowed_contact_links=list(PAD_LINKS))
        return points,support,hand

    def test_proposals_only_use_observed_geometry_and_do_not_claim_execution(self):
        points,support,hand=self.case();original=points.copy()
        result=observed_edge_lift_proposal(points,support,[0.,0.,1.],hand)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(points,original)
        self.assertFalse(result['physical_execution_verified']);self.assertFalse(result['sorting_task_verified'])
        self.assertFalse(result['object_truth_used_for_action']);self.assertFalse(result['hidden_bottom_observed'])
        self.assertTrue(result['full_robot_and_rotating_payload_collision_checks_required'])

    def test_actual_pad_point_follows_arc_and_frame_is_proper(self):
        points,support,hand=self.case();result=observed_edge_lift_proposal(points,support,[0.,0.,1.],hand)
        rotation=quat_wxyz_to_matrix(result['quaternion_wxyz'])
        np.testing.assert_allclose(rotation.T@rotation,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation),1.)
        np.testing.assert_allclose(rotation[:,0],[0.,0.,1.],atol=1e-12)
        np.testing.assert_allclose(result['positions_robot_m']+np.asarray(hand['contact_point_grasp_m'])@rotation.T,
            result['contact_points_robot_m'],atol=1e-12)
        self.assertTrue(np.all(np.diff(result['contact_points_robot_m'][:,2])>0.))
        self.assertLessEqual(np.diff(result['arc_angles_rad']).max(),.05+1e-12)

    def test_other_actual_pad_produces_a_proper_upper_contact_frame(self):
        points,support,hand=self.case()
        hand=dict(hand,pad_side=-1,contact_point_grasp_m=[-.0075,0.,.21])
        result=observed_edge_lift_proposal(points,support,[0.,0.,1.],hand)
        rotation=quat_wxyz_to_matrix(result['quaternion_wxyz'])
        np.testing.assert_allclose(rotation[:,0],[0.,0.,-1.],atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rotation),1.)
        np.testing.assert_allclose(result['positions_robot_m']+np.asarray(hand['contact_point_grasp_m'])@rotation.T,
            result['contact_points_robot_m'],atol=1e-12)

    def test_oblique_entry_preserves_contact_arc_and_upper_normal(self):
        points,support,hand=self.case()
        for side,pitch in ((1,-60.),(-1,60.)):
            tool=dict(hand,pad_side=side,contact_point_grasp_m=[side*.0075,0.,.21])
            result=observed_edge_lift_proposal(points,support,[0.,0.,1.],tool,entry_pitch_rad=np.deg2rad(pitch))
            rotation=quat_wxyz_to_matrix(result['quaternion_wxyz'])
            self.assertAlmostEqual(float((side*rotation[:,0])@[0.,0.,1.]),.5)
            np.testing.assert_allclose(result['pre_position_robot_m'],result['positions_robot_m'][0]-.04*rotation[:,2])
            np.testing.assert_allclose(result['positions_robot_m']+np.asarray(tool['contact_point_grasp_m'])@rotation.T,
                result['contact_points_robot_m'],atol=1e-12)
        with self.assertRaises(ValueError):
            observed_edge_lift_proposal(points,support,[0.,0.,1.],hand,entry_pitch_rad=np.deg2rad(61.))

    def test_no_edge_exposure_or_excessive_overhang_gives_no_action(self):
        points,support,hand=self.case()
        for shift in (.05,-.1):
            moved=points.copy();moved[:,1]+=shift
            self.assertIsNone(observed_edge_lift_proposal(moved,support,[0.,0.,1.],hand))

    def test_observed_lower_lip_is_not_discarded_by_upper_plane_fit(self):
        points,support,hand=self.case()
        points[:,1]+=.018
        self.assertIsNone(observed_edge_lift_proposal(points,support,[0.,0.,1.],hand))
        x,z=np.meshgrid(np.linspace(-.08,.08,20),np.linspace(.06,.09,10))
        lip=np.column_stack((x.ravel(),np.full(x.size,.125),z.ravel()))
        result=observed_edge_lift_proposal(np.vstack((points,lip)),support,[0.,0.,1.],hand)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result['observed_overhang_m'],.01)
        self.assertFalse(result['hidden_bottom_observed'])

    def test_one_outlier_cannot_invent_edge_exposure(self):
        points,support,hand=self.case();points[:,1]+=.018
        points=np.vstack((points,[[0.,.12,.08]]))
        self.assertIsNone(observed_edge_lift_proposal(points,support,[0.,0.,1.],hand))

    def test_rejects_wrong_pad_unobserved_cloud_and_nonfinite_values(self):
        points,support,hand=self.case()
        for change in (dict(pad_side=-1),dict(distal_edge_contact=False),dict(hand_angle_rad=0.)):
            with self.assertRaises(ValueError):observed_edge_lift_proposal(points,support,[0.,0.,1.],dict(hand,**change))
        for invalid in (points[:20],np.full_like(points,np.nan)):
            with self.assertRaises(ValueError):observed_edge_lift_proposal(invalid,support,[0.,0.,1.],hand)


if __name__=='__main__':unittest.main()
