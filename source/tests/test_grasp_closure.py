import unittest
from isaaclab_pipeline.grasp_closure import ClosureProbe
from isaaclab_pipeline.grasp_asset import grasp_force_torque_limit


class ClosureProbeContract(unittest.TestCase):
    def test_transient_contact_does_not_leave_a_stale_unilateral_deadline(self):
        probe=ClosureProbe()
        for i in range(1,31):
            contact=i==9
            probe.observe(i*.01,contact,False,False)
        self.assertFalse(probe.done)
        self.assertEqual(probe.first_contact_s,.09)
        self.assertIsNone(probe.unilateral_contact_s)
        for i in range(31,60):
            probe.observe(i*.01,True,True,True)
            if probe.done:break
        self.assertTrue(probe.accepted)
        self.assertGreaterEqual(probe.hold_samples,3)

    def test_flickering_contacts_cannot_extend_global_acquisition_or_be_accepted(self):
        probe=ClosureProbe()
        for i in range(1,66):
            probe.observe(i*.01,i%3==0,False,False)
        self.assertTrue(probe.done)
        self.assertFalse(probe.accepted)
        self.assertEqual(probe.force_n,probe.probe_force_n)
        self.assertEqual(probe.active_deadline_s,.65)

    def test_custom_probe_force_does_not_change_acceptance_or_holding_ceiling(self):
        probe=ClosureProbe(probe_force_n=30.)
        self.assertEqual(probe.force_n,30.)
        for i in range(1,30):
            probe.observe(i*.01,True,False,False)
        self.assertFalse(probe.accepted);self.assertEqual(probe.force_n,30.)
        self.assertEqual(probe.hold_force_n,125.)
        with self.assertRaises(ValueError):
            ClosureProbe(probe_force_n=126.)

    def test_unilateral_instant_cannot_be_accepted_from_a_stale_averaged_report(self):
        probe=ClosureProbe()
        for i in range(1,8):
            probe.observe(i*.01,True,False,True)
        self.assertEqual(probe.phase,'probe')
        self.assertEqual(probe.force_n,10.)

    def test_unilateral_contact_never_reaches_holding_force(self):
        probe=ClosureProbe()
        for i in range(1,30):
            probe.observe(i*.01,True,False,False)
            self.assertEqual(probe.force_n,10.)
            if probe.done:
                break
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)
        self.assertLessEqual(i*.01,.14)

    def test_bad_bilateral_contact_rejects_before_full_power(self):
        probe=ClosureProbe()
        for i in range(1,10):
            probe.observe(i*.01,True,True,False)
            if probe.done:
                break
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)
        self.assertEqual(probe.force_n,10.)

    def test_valid_grip_reaches_existing_full_force_then_verifies_hold(self):
        probe=ClosureProbe();full_samples=0
        for i in range(1,40):
            if probe.force_n==125.:
                full_samples+=1
            probe.observe(i*.01,True,True,True)
            self.assertLessEqual(probe.force_n,125.)
            if probe.done:
                break
        self.assertTrue(probe.accepted)
        self.assertGreaterEqual(full_samples,3)
        self.assertEqual(probe.force_n,125.)

    def test_lost_contact_during_ramp_does_not_keep_squeezing(self):
        probe=ClosureProbe()
        for i in range(1,4):
            probe.observe(i*.01,True,True,True)
        for i in range(4,7):
            probe.observe(i*.01,True,True,False)
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)
        self.assertEqual(probe.force_n,10.)

    def test_empty_close_cannot_become_a_grasp(self):
        probe=ClosureProbe()
        for i in range(1,66):
            probe.observe(i*.01,False,False,False)
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)

    def test_qualified_late_contact_finishes_ramp_and_full_force_confirmation(self):
        probe=ClosureProbe(probe_force_n=30.)
        full_samples=0
        for i in range(1,80):
            time=i*.01
            if probe.force_n==125.:full_samples+=1
            contact=time>=.63
            probe.observe(time,contact,contact,contact)
            if i==65:
                self.assertEqual(probe.phase,'ramp')
                self.assertFalse(probe.done)
            if probe.done:break
        self.assertTrue(probe.accepted)
        self.assertGreaterEqual(full_samples,3)
        self.assertLessEqual(i*.01,probe.maximum_elapsed_s+1e-9)

    def test_late_contact_does_not_extend_empty_or_unqualified_acquisition(self):
        probe=ClosureProbe()
        for i in range(1,66):probe.observe(i*.01,i>=64,False,False)
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)
        self.assertEqual(probe.active_deadline_s,.65)

    def test_late_ramp_loss_still_rejects_without_full_force(self):
        probe=ClosureProbe()
        for i in range(1,66):probe.observe(i*.01,i>=63,i>=63,i>=63)
        for i in range(66,69):probe.observe(i*.01,True,False,False)
        self.assertTrue(probe.done);self.assertFalse(probe.accepted)
        self.assertEqual(probe.force_n,10.)

    def test_force_parameter_changes_torque_cap_and_rejects_overrides_above_old_maximum(self):
        self.assertAlmostEqual(grasp_force_torque_limit(.3,10.)/grasp_force_torque_limit(.3),.08)
        for force in (0.,-1.,126.,float('nan')):
            with self.assertRaises(ValueError):
                grasp_force_torque_limit(.3,force)


if __name__=='__main__':
    unittest.main()
