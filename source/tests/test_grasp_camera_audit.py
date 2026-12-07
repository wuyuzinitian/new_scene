import ast
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_camera_audit import load_layouts,layout_calibration_report
from scripts.audit_grasp_camera_layout import view_rotation


class NativeCameraAuditTests(unittest.TestCase):
    def load(self,value):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'layouts.json';path.write_text(json.dumps(value))
            return load_layouts(path)

    def test_valid_layout(self):
        row=dict(eye_world_m=[-.4,-.75,1.3],target_world_m=[-.28,0.,.35])
        self.assertEqual(self.load([row]),[row])

    def test_empty_nonfinite_and_vertical_layouts_rejected(self):
        for value in ([],{},[dict(eye_world_m=[0.,0.,1.],target_world_m=[0.,0.,0.])],
                [dict(eye_world_m=[float('nan'),0.,1.],target_world_m=[0.,1.,0.])]):
            with self.subTest(value=value),self.assertRaises(ValueError):self.load(value)

    def test_no_actor_or_execution_commands_in_camera_diagnostic(self):
        path=Path(__file__).resolve().parents[1]/'isaaclab_pipeline/grasp_camera_audit.py'
        tree=ast.parse(path.read_text())
        calls={node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
        self.assertFalse(calls&{'pick','execute','playback','try_reposition','write_root_pose_to_sim',
            'write_joint_state_to_sim','write_object_link_pose_to_sim','write_root_state_to_sim'})

    def test_layout_calibration_rejects_cached_initial_camera_pose(self):
        layout=dict(eye_world_m=[-.4,-.75,1.3],target_world_m=[-.28,0.,.35])
        quaternion=Rotation.from_matrix(view_rotation(layout['eye_world_m'],layout['target_world_m'])).as_quat()
        request=dict(camera_to_robot=dict(translation_m=layout['eye_world_m'][:],quaternion_xyzw=quaternion))
        self.assertTrue(layout_calibration_report(request,np.eye(4),layout)['passed'])
        request['camera_to_robot']['translation_m']=[-.26,0.,1.62]
        self.assertFalse(layout_calibration_report(request,np.eye(4),layout)['passed'])

    def test_layout_calibration_uses_robot_frame(self):
        layout=dict(eye_world_m=[-.4,-.75,1.3],target_world_m=[-.28,0.,.35])
        frame=np.eye(4);frame[:3,:3]=Rotation.from_euler('z',.7).as_matrix();frame[:3,3]=[.1,.2,.3]
        expected=np.eye(4);expected[:3,:3]=view_rotation(layout['eye_world_m'],layout['target_world_m'])
        expected[:3,3]=layout['eye_world_m'];relative=np.linalg.inv(frame)@expected
        request=dict(camera_to_robot=dict(translation_m=relative[:3,3],
            quaternion_xyzw=Rotation.from_matrix(relative[:3,:3]).as_quat()))
        self.assertTrue(layout_calibration_report(request,frame,layout)['passed'])


if __name__=='__main__':unittest.main()
