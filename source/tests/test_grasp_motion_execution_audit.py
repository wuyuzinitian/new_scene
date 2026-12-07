import copy
import unittest

from scripts.audit_grasp_piper_alignment import audit_motion_execution


class ActualCommandContract(unittest.TestCase):
    def row(self):
        return dict(stage='approach_contact',execution_joint_speed_limit_rad_s=[5.]*6,
            execution_joint_acceleration_limit_rad_s2=[5.]*6,
            maximum_commanded_joint_speed_rad_s=[2.]*6,
            maximum_commanded_joint_acceleration_rad_s2=[4.995]*6,
            maximum_actual_joint_acceleration_rad_s2=[80.]*6,
            execution_tcp_speed_limit_m_s=None,applied_velocity_feedforward=1.,
            timing_mode='inverse_dynamics_toppra')

    def audit(self,row):return audit_motion_execution([row],[5.]*6,[5.]*6)

    def test_measured_commands_match_source_even_when_contact_acceleration_is_larger(self):
        row=self.row();before=copy.deepcopy(row)
        self.assertTrue(self.audit(row)['passed'])
        self.assertEqual(row,before)

    def test_missing_or_silently_reduced_limits_fail(self):
        for field in ('execution_joint_speed_limit_rad_s','execution_joint_acceleration_limit_rad_s2'):
            for value in ([],[2.]*6,[float('nan')]*6):
                row=self.row();row[field]=value
                self.assertIn(field,self.audit(row)['failures'][0]['issues'])

    def test_command_overspeed_or_acceleration_fails(self):
        for field in ('maximum_commanded_joint_speed_rad_s','maximum_commanded_joint_acceleration_rad_s2'):
            row=self.row();row[field][2]=5.1
            self.assertFalse(self.audit(row)['passed'])

    def test_tcp_cap_feedforward_or_non_source_time_law_fails(self):
        for field,value in (('execution_tcp_speed_limit_m_s',1.),('applied_velocity_feedforward',.5),
                ('timing_mode','uniform')):
            row=self.row();row[field]=value
            self.assertIn(field,self.audit(row)['failures'][0]['issues'])

    def test_no_execution_evidence_cannot_pass(self):
        self.assertFalse(audit_motion_execution([],[5.]*6,[5.]*6)['passed'])


if __name__=='__main__':unittest.main()
