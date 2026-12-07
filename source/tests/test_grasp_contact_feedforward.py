from types import SimpleNamespace
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from isaaclab_pipeline.grasp_contact_feedforward import contact_wrench,capture_contact_load,compensated_feedforward


class CapturedContactLoad(unittest.TestCase):
    def test_gravity_only_reserve_never_invents_measured_contact_load(self):
        result=compensated_feedforward([10.]*6,np.zeros((6,6)),np.zeros(6),[16.]*6)
        np.testing.assert_allclose(result['effort_nm'],[10.]*6)
        np.testing.assert_allclose(result['external_contact_torque_nm'],np.zeros(6))
        np.testing.assert_allclose(result['native_drive_reserve_nm'],[6.]*6)

    def test_gravity_reserve_refuses_missing_feedforward_before_any_motion(self):
        from isaaclab_pipeline.grasp_reposition import execute_guarded_push
        task=SimpleNamespace(attached=None,args=SimpleNamespace(pusher_gravity_feedforward=False))
        with self.assertRaisesRegex(ValueError,'gravity feedforward'):
            execute_guarded_push(task,SimpleNamespace(success=True),{},[],reserve_gravity_effort=True)

    def test_wrench_uses_measured_lever_arm_and_rigid_frame_rotation(self):
        rotation=np.asarray([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        result=contact_wrench([[0.,0.,4.],[0.,0.,0.]],[[1.,0.,0.],[np.nan]*3],
            [[.1,0.,0.],[np.nan]*3],[0.,0.,0.],rotation)
        np.testing.assert_allclose(result,[0.,1.,4.,.4,0.,0.])

    def test_bad_active_samples_or_frames_do_not_produce_a_fake_zero_load(self):
        for normal,friction,points,rotation in (([[0.,0.,0.]],[[np.nan]*3],[[np.nan]*3],np.eye(3)),
                ([[0.,0.,1.]],[[np.nan]*3],[[0.,0.,0.]],np.eye(3)),
                ([[0.,0.,1.]],[[0.,0.,0.]],[[np.nan]*3],np.eye(3)),
                ([[0.,0.,1.]],[[0.,0.,0.]],[[0.,0.,0.]],-np.eye(3))):
            with self.assertRaises(ValueError):contact_wrench(normal,friction,points,[0.,0.,0.],rotation)

    def test_robot_compensates_external_reaction_with_the_correct_sign_and_budget(self):
        result=compensated_feedforward([10.]*6,np.eye(6),[0.,0.,5.,0.,0.,0.],[16.]*6)
        np.testing.assert_allclose(result['effort_nm'],[10.,10.,5.,10.,10.,10.])
        self.assertTrue(result['feasible'])
        self.assertFalse(result['total_pd_plus_feedforward_torque_certified'])
        outside=compensated_feedforward([10.]*6,np.eye(6),[0.,0.,-10.,0.,0.,0.],[16.]*6)
        self.assertFalse(outside['feasible']);self.assertEqual(outside['effort_nm'][2],20.)
        with self.assertRaises(ValueError):compensated_feedforward([10.]*6,np.eye(6),[0.]*6,None)

    def test_actual_parameter_schema_and_shared_drive_budget_bound_total_effort(self):
        path=Path(__file__).resolve().parents[1]/'isaaclab_pipeline/config/piper_grasp_dynamics_simulation.json'
        parameters=json.loads(path.read_text())
        limits=np.asarray(parameters['effort_limits_nm'])
        result=compensated_feedforward([10.]*6,np.eye(6),[0.,0.,5.,0.,0.,0.],limits)
        for signs in (np.ones(6),-np.ones(6)):
            total=result['effort_nm']+signs*result['native_drive_reserve_nm']
            self.assertTrue(np.all(abs(total)<=limits))

    def fixture(self):
        scene={}
        for side,force,x in (('left',2.,-.02),('right',3.,.02)):
            scene[f'{side}_parcel_contacts']=SimpleNamespace(data=SimpleNamespace(
                force_matrix_w=torch.tensor([[[[0.,0.,force]]]]),
                friction_forces_w=torch.zeros((1,1,1,3)),contact_pos_w=torch.tensor([[[[x,0.,0.]]]])))
        scene['finger_contacts']=SimpleNamespace(body_names=['rq_right_inner_finger','rq_left_inner_finger'],
            data=SimpleNamespace(net_forces_w=torch.tensor([[[0.,0.,3.],[0.,0.,2.]]])))
        return SimpleNamespace(scene=scene,frame=lambda:np.eye(4))

    def test_capture_aggregates_all_pairs_and_explicitly_reorders_named_bodies(self):
        task=self.fixture();load=capture_contact_load(task,dict(position=np.zeros(3)))
        np.testing.assert_allclose(load['wrench_robot'],[0.,0.,5.,0.,-.02,0.],atol=1.e-8)
        self.assertTrue(load['frozen_for_segment']);self.assertFalse(load['object_truth_used'])
        self.assertFalse(load['full_wrench_sensor_validated'])

    def test_uncovered_external_load_or_missing_sensor_data_rejects_capture(self):
        task=self.fixture()
        task.scene['finger_contacts'].data.net_forces_w[0,0,2]=10.
        with self.assertRaises(ValueError):capture_contact_load(task,dict(position=np.zeros(3)))

    def test_explicit_recontact_allows_verified_unloaded_not_missing_sensors(self):
        task=self.fixture()
        for side in ('left','right'):
            task.scene[f'{side}_parcel_contacts'].data.force_matrix_w.zero_()
        task.scene['finger_contacts'].data.net_forces_w.zero_()
        with self.assertRaises(ValueError):capture_contact_load(task,dict(position=np.zeros(3)))
        report=capture_contact_load(task,dict(position=np.zeros(3)),allow_unloaded=True)
        self.assertTrue(report['measured_unloaded'])
        np.testing.assert_array_equal(report['wrench_robot'],np.zeros(6))
        task.frame=lambda:np.full((4,4),np.nan)
        with self.assertRaises(ValueError):
            capture_contact_load(task,dict(position=np.zeros(3)),allow_unloaded=True)
        task.frame=lambda:np.eye(4)
        task.scene['left_parcel_contacts'].data.friction_forces_w=None
        with self.assertRaises(ValueError):
            capture_contact_load(task,dict(position=np.zeros(3)),allow_unloaded=True)
        task=self.fixture();task.scene['left_parcel_contacts'].data.friction_forces_w=None
        with self.assertRaises(ValueError):capture_contact_load(task,dict(position=np.zeros(3)))
