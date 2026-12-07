import unittest
import numpy as np
from isaaclab_pipeline.grasp_normal_admittance import NormalAdmittance,normal_velocity_budgets


class NormalComplianceContract(unittest.TestCase):
    def test_complete_contact_loss_stops_without_the_single_tip_noise_delay(self):
        from isaaclab_pipeline.grasp_normal_admittance import TwoTipContactRetention
        retention=TwoTipContactRetention()
        self.assertFalse(retention.update([8.,8.],.002))
        self.assertTrue(retention.update([0.,0.],.002))
        self.assertTrue(retention.report()['both_tips_unloaded'])
        self.assertLess(retention.lost_s,.02)
        self.assertFalse(TwoTipContactRetention().update([0.,8.],.002))

    def test_balanced_but_underloaded_tips_are_not_ready_for_tangent_drag(self):
        from isaaclab_pipeline.grasp_normal_admittance import TwoTipContactAcquisition
        acquisition=TwoTipContactAcquisition(4.,'mean')
        for _ in range(50):acquisition.update([2.5,2.5],.002)
        self.assertFalse(acquisition.ready)
        for _ in range(25):acquisition.update([3.5,3.5],.002)
        self.assertTrue(acquisition.ready)
        self.assertFalse(acquisition.loads_ready([4.8,4.8]))
        control=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,
            target_force_n=4.,force_aggregation='mean')
        self.assertEqual(control.settings()['total_normal_force_target_n'],8.)
        q,_,_=control.step(np.zeros(6),np.eye(6),[[0.,0.,2.5]]*2,.002)
        self.assertLess(q[2],0.)
        with self.assertRaises(ValueError):
            NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,target_force_n=float('nan'))

    def test_two_tip_retention_rejects_sustained_single_contact_not_one_noisy_sample(self):
        from isaaclab_pipeline.grasp_normal_admittance import TwoTipContactRetention
        retention=TwoTipContactRetention()
        for _ in range(9):self.assertFalse(retention.update([0.,3.],.002))
        self.assertFalse(retention.update([1.,3.],.002))
        self.assertEqual(retention.lost_s,0.)
        for _ in range(9):self.assertFalse(retention.update([0.,3.],.002))
        self.assertTrue(retention.update([0.,3.],.002))
        with self.assertRaises(ValueError):retention.update([float('nan'),3.],.002)

    def test_vector_solves_match_dense_damped_inverse_for_leveling_step(self):
        jacobian=np.eye(6)+np.random.default_rng(42).normal(size=(6,6))*.1
        pivot=np.asarray([0.,0.,.235]);span=np.asarray([.028,0.,0.]);dt=.002
        control=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,
            contact_pivot=pivot,tip_span=span)
        q,v,report=control.step(np.zeros(6),jacobian,[[0.,0.,0.],[0.,0.,15.]],dt)
        self.assertIsNone(report['stop_reason'])
        angular=control.tilt_axis*report['tilt_offset_rad']
        twist=np.r_[np.asarray([0.,0.,report['normal_offset_m']])-np.cross(angular,pivot),angular]
        dense=jacobian.T@np.linalg.solve(jacobian@jacobian.T+1.e-8*np.eye(6),np.eye(6))
        expected_v=np.clip((dense@twist)/dt,-5.*dt,5.*dt)
        np.testing.assert_allclose(v,expected_v,atol=1.e-12)
        np.testing.assert_allclose(q,expected_v*dt,atol=1.e-12)

    def test_two_tip_acquisition_requires_continuous_balanced_real_loads(self):
        from isaaclab_pipeline.grasp_normal_admittance import TwoTipContactAcquisition
        acquisition=TwoTipContactAcquisition()
        for _ in range(100):self.assertIsNone(acquisition.update([0.,3.],.002))
        self.assertFalse(acquisition.ready)
        for _ in range(20):acquisition.update([2.,2.5],.002)
        self.assertFalse(acquisition.ready)
        acquisition.update([0.,3.],.002)
        self.assertEqual(acquisition.stable,0.)
        for _ in range(25):self.assertIsNone(acquisition.update([2.,2.5],.002))
        self.assertTrue(acquisition.ready)
        self.assertLess(acquisition.elapsed,1.)
        failed=TwoTipContactAcquisition()
        for _ in range(2000):reason=failed.update([0.,3.],.002)
        self.assertEqual(reason,'two_tip_contact_acquisition_timeout')

    def test_finger_order_is_explicit_before_differential_feedback(self):
        from isaaclab_pipeline.grasp_normal_admittance import left_right_finger_forces
        forces=np.asarray([[0.,0.,5.],[0.,0.,1.]])
        ordered=left_right_finger_forces(forces,['rq_right_inner_finger','rq_left_inner_finger'])
        np.testing.assert_array_equal(ordered,forces[::-1])
        for names in (['rq_left_inner_finger']*2,[],['unknown','rq_right_inner_finger']):
            with self.assertRaises(ValueError):left_right_finger_forces(forces,names)

    def test_leveling_lowers_unloaded_tip_about_contact_pivot(self):
        pivot=np.asarray([0.,0.,.235]);span=np.asarray([.028,0.,0.])
        control=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,
            contact_pivot=pivot,tip_span=span)
        for _ in range(100):
            q,v,report=control.step(np.zeros(6),np.eye(6),[[0.,0.,0.],[0.,0.,3.]],.002)
            self.assertIsNone(report['stop_reason'])
            self.assertLessEqual(report['maximum_command_velocity_rad_s'],.03)
            self.assertLessEqual(report['maximum_command_acceleration_rad_s2'],5.+1.e-10)
            self.assertLess(report['tangential_reference_error_m'],1.e-6)
        self.assertLess(float(np.cross(q[3:],span)@[0.,0.,1.]),0.)
        np.testing.assert_allclose(q[:3]+np.cross(q[3:],pivot),
            [0.,0.,report['normal_offset_m']],atol=1.e-8)
        self.assertTrue(control.settings()['force_leveling'])

    def test_leveling_is_bounded_and_does_not_rotate_without_imbalance(self):
        kwargs=dict(contact_pivot=[0.,0.,.235],tip_span=[.028,0.,0.])
        balanced=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,**kwargs)
        q,_,report=balanced.step(np.zeros(6),np.eye(6),[[0.,0.,3.]]*2,.002)
        np.testing.assert_allclose(q,0.)
        for _ in range(2000):
            _,_,report=balanced.step(np.zeros(6),np.eye(6),[[0.,0.,0.],[0.,0.,3.]],.002)
            if report['stop_reason']:break
        self.assertEqual(report['stop_reason'],'normal_tilt_offset_guard')
        self.assertLessEqual(abs(balanced.tilt_offset),np.deg2rad(2.))
        for bad in (dict(contact_pivot=[0,0,0]),dict(contact_pivot=[0,0,.235],tip_span=[0,0,.03]),
                dict(contact_pivot=[0,0,float('nan')],tip_span=[.028,0,0])):
            with self.assertRaises(ValueError):
                NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,**bad)

    def test_mean_targets_total_load_without_fabricating_balanced_contact(self):
        control=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,force_aggregation='mean')
        q,v,report=control.step(np.zeros(6),np.eye(6),[[0.,0.,0.],[0.,0.,6.]],.002)
        self.assertEqual(report['normal_force_n'],3.)
        self.assertEqual(report['per_finger_normal_force_n'],[0.,6.])
        self.assertEqual(report['total_normal_force_n'],6.)
        np.testing.assert_allclose(q,0.)
        self.assertEqual(control.settings()['total_normal_force_target_n'],6.)
        balanced=NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,force_aggregation='mean')
        _,_,equal=balanced.step(np.zeros(6),np.eye(6),[[0.,0.,3.]]*2,.002)
        self.assertEqual(equal['normal_force_n'],report['normal_force_n'])
        maximum=self.controller()
        legacy,_,_=maximum.step(np.zeros(6),np.eye(6),[[0.,0.,0.],[0.,0.,6.]],.002)
        self.assertGreater(legacy[2],0.)
        self.assertIsNone(maximum.settings()['total_normal_force_target_n'])
        with self.assertRaises(ValueError):
            NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6,force_aggregation='sum_guess')

    def test_nominal_budget_reserves_correction_without_raising_any_limit(self):
        physical=np.asarray([5.,.01,.02,5.,5.,5.]);old=physical.copy()
        nominal,command=normal_velocity_budgets(physical,.03)
        np.testing.assert_allclose(command,[.03,.01,.02,.03,.03,.03])
        np.testing.assert_allclose(nominal,command*2./3.)
        np.testing.assert_array_equal(physical,old)
        self.assertTrue(np.all(nominal<command))
        for values,limit in (([0.],.03),([np.nan],.03),([1.],0.),([],1.)):
            with self.assertRaises(ValueError):normal_velocity_budgets(values,limit)

    def test_shared_limit_starves_correction_but_reserved_budget_tracks_same_force_input(self):
        normal=np.asarray([1.,1.,0.])/np.sqrt(2.)
        def simulate(speed):
            control=NormalAdmittance(np.zeros(6),normal,[.03]*6,[5.]*6)
            for index in range(2000):
                t=(index+1)*.002;nominal=np.zeros(6);nominal[:2]=[speed*t,-speed*t]
                force=0. if t<2. else 3.
                q,v,report=control.step(nominal,np.eye(6),np.tile(force*normal,(2,1)),.002)
                if report['stop_reason']:return report
                self.assertLessEqual(float(np.max(abs(v))),.03+1e-12)
                self.assertLessEqual(report['maximum_command_acceleration_rad_s2'],5.+1e-10)
            return report
        self.assertEqual(simulate(.03)['stop_reason'],'normal_reference_coupling_guard')
        nominal,_=normal_velocity_budgets([5.]*6,.03)
        result=simulate(float(nominal[0]))
        self.assertIsNone(result['stop_reason'])
        self.assertLess(result['tangential_reference_error_m'],1.e-6)

    def controller(self):
        return NormalAdmittance(np.zeros(6),[0.,0.,1.],[.03]*6,[5.]*6)

    def test_high_force_relaxes_outward_low_force_seeks_inward(self):
        for force,sign in ((10.,1.),(0.,-1.)):
            control=self.controller()
            q,v,report=control.step(np.zeros(6),np.eye(6),[[0.,0.,force]]*2,.002)
            self.assertIsNone(report['stop_reason'])
            self.assertGreater(sign*q[2],0.)
            np.testing.assert_allclose(q[[0,1,3,4,5]],0.)

    def test_command_limits_apply_to_nominal_plus_correction(self):
        control=self.controller();old_v=np.zeros(6);old_q=np.zeros(6)
        for index in range(100):
            nominal=np.zeros(6);nominal[0]=(index+1)*.00003
            q,v,report=control.step(nominal,np.eye(6),[[0.,0.,15.]]*2,.002)
            self.assertIsNone(report['stop_reason'])
            self.assertLessEqual(float(np.max(abs(v))),.03+1e-12)
            self.assertLessEqual(float(np.max(abs(v-old_v)/.002)),5.+1e-10)
            np.testing.assert_allclose((q-old_q)/.002,v,atol=1e-12)
            old_v=v;old_q=q

    def test_offset_or_singular_model_stops_instead_of_disabling_limits(self):
        control=self.controller()
        for _ in range(1000):
            q,v,report=control.step(np.zeros(6),np.eye(6),[[0.,0.,25.]]*2,.002)
            if report['stop_reason']:break
        self.assertEqual(report['stop_reason'],'normal_offset_guard')
        self.assertLessEqual(control.offset,.008)
        _,_,report=self.controller().step(np.zeros(6),np.zeros((6,6)),np.zeros((2,3)),.002)
        self.assertEqual(report['stop_reason'],'normal_jacobian_guard')

    def test_invalid_or_nonfinite_sensor_input_rejected(self):
        for forces in (np.full((2,3),np.nan),np.zeros((1,3))):
            with self.assertRaises(ValueError):self.controller().step(np.zeros(6),np.eye(6),forces,.002)
        with self.assertRaises(ValueError):
            NormalAdmittance(np.zeros(6),[0.,0.,2.],[.03]*6,[5.]*6)
