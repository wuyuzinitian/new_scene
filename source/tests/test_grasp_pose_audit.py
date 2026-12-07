import unittest
import tempfile
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from isaaclab_pipeline.grasp_pose_audit import (rigid_pose_error,points_to_local,
    signed_box_distance,equivalent_target_for_mount,recorded_contact_joints)


class FrameAuditContract(unittest.TestCase):
    def test_contact_record_has_priority_over_legacy_planner_state(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'held_loaded_pair_search.json').write_text(json.dumps(dict(start_joints_rad=[1.]*6)))
            q,source=recorded_contact_joints(directory,dict(measured_arm_joints_rad_after_close=[0.]*6))
            np.testing.assert_array_equal(q,np.zeros(6))
            self.assertEqual(source,'measured_at_closure_end')

    def test_accepted_grasp_cannot_substitute_a_post_slip_state(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'physical_failure_state.json').write_text(json.dumps(dict(measured_arm_joints_rad=[1.]*6)))
            with self.assertRaises(ValueError):
                recorded_contact_joints(directory,dict(closure_control=dict(accepted=True)))

    def test_nonfinite_contact_record_is_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            recorded_contact_joints('.',dict(measured_arm_joints_rad_after_close=[float('nan')]*6))

    def test_detects_translation_units_and_axis_rotation(self):
        pose=np.eye(4);pose[:3,3]=[.01,0,0];pose[:3,:3]=Rotation.from_euler('z',90,degrees=True).as_matrix()
        error=rigid_pose_error(np.eye(4),pose)
        self.assertAlmostEqual(error['position_error_mm'],10.)
        self.assertAlmostEqual(error['rotation_error_deg'],90.)

    def test_reflection_is_not_accepted_as_rotation(self):
        pose=np.eye(4);pose[0,0]=-1
        with self.assertRaises(ValueError):rigid_pose_error(np.eye(4),pose)

    def test_camera_axis_roundtrip_uses_inverse_rotation(self):
        pose=np.eye(4);pose[:3,3]=[1.,2.,3.]
        pose[:3,:3]=Rotation.from_euler('xyz',[.3,-.4,.7]).as_matrix()
        points=np.array([[.1,.2,.3],[-.2,.4,0]])
        np.testing.assert_allclose(points_to_local(points@pose[:3,:3].T+pose[:3,3],pose),points,atol=1e-14)

    def test_signed_box_diagnostic_distinguishes_inside_from_outside(self):
        values=signed_box_distance([[0,0,0],[.5,0,0],[.6,0,0]],[1,1,1])
        np.testing.assert_allclose(values,[-.5,0,.1])

    def test_physical_mount_counterfactual_does_not_rotate_the_world_grasp(self):
        current=np.eye(4);current[:3,3]=[.01,.02,.03]
        delta=np.eye(4);delta[:3,:3]=Rotation.from_euler('y',-90,degrees=True).as_matrix()
        new=current@delta
        target=np.eye(4)[None];target[0,:3,3]=[.3,.4,.5];saved=target.copy()
        virtual=equivalent_target_for_mount(target,current,new)
        np.testing.assert_array_equal(target,saved)
        flange=virtual@np.linalg.inv(current)
        np.testing.assert_allclose(flange@new,target,atol=1e-14)


if __name__=='__main__':unittest.main()
