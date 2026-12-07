import unittest
import xml.etree.ElementTree as ET
import numpy as np

from isaaclab_pipeline.grasp_asset import (grasp_force_profile,grasp_force_torque_limit,
    URDF,DRIVE_JOINT,PAD_LINKS,link_poses)
from isaaclab_pipeline.grasp_motor_control import motor_command,apply_motor_command
import test_grasp_motor_control as motor_tests


class CatalogueForceContract(unittest.TestCase):
    def test_legacy_interpretation_is_retained_not_relabelled(self):
        legacy=grasp_force_profile()
        self.assertEqual(legacy['force_semantics'],'two_jaw_sum')
        self.assertEqual(legacy['maximum_two_jaw_sum_n'],125.)
        self.assertEqual(legacy['virtual_joint_torque_limit_nm'],14.)
        catalogue=grasp_force_profile('catalog-per-jaw')
        self.assertEqual(catalogue['force_semantics'],'per_jaw')
        self.assertEqual(catalogue['maximum_two_jaw_sum_n'],250.)
        self.assertFalse(catalogue['motor_shaft_torque_rating_verified'])
        self.assertTrue(catalogue['runtime_overrides_legacy_urdf_effort'])

    def test_catalogue_virtual_work_matches_independent_fk_difference(self):
        root=ET.parse(URDF).getroot()
        for angle in np.linspace(.01,.69,12):
            gaps=[]
            for value in (angle-1e-5,angle+1e-5):
                frames=link_poses(root,{DRIVE_JOINT:value})
                gaps.append(np.linalg.norm(frames[PAD_LINKS[0]][:3,3]-frames[PAD_LINKS[1]][:3,3]))
            derivative=abs(gaps[1]-gaps[0])/2e-5
            for force in (10.,30.,125.):
                torque=grasp_force_torque_limit(angle,force,'catalog-per-jaw')
                self.assertAlmostEqual(torque/derivative,force,delta=.03)
                self.assertAlmostEqual(torque,2.*grasp_force_torque_limit(angle,force))

    def test_catalogue_closing_budget_is_derived_and_opening_feedforward_zero(self):
        profile=grasp_force_profile('catalog-per-jaw')
        for angle in np.linspace(0.,.7,30):
            command=motor_command(angle,.7,125.,'force','catalog-per-jaw')
            self.assertLessEqual(command['feedforward_effort_nm'],profile['virtual_joint_torque_limit_nm'])
            self.assertEqual(command['stiffness'],0.)
            opened=motor_command(angle,0.,10.,'force','catalog-per-jaw')
            self.assertEqual(opened['feedforward_effort_nm'],0.)
            self.assertEqual(opened['stiffness'],40.)

    def test_dynamic_caps_match_selected_profile(self):
        fixture=motor_tests.GripperMotorContract()
        robot,actuator=fixture.robot(True)
        command=apply_motor_command(robot,[0],125.,'force','catalog-per-jaw')
        self.assertGreater(command['torque_limit_nm'],14.)
        self.assertAlmostEqual(float(actuator.effort_limit[0,0]),command['torque_limit_nm'],places=5)
        self.assertAlmostEqual(float(robot.write_joint_effort_limit_to_sim.call_args.args[0][0,0]),
            command['torque_limit_nm'],places=5)

    def test_catalogue_bounds_and_invalid_models_fail_closed(self):
        for force in (0.,5.,126.,float('nan')):
            with self.assertRaises(ValueError):
                grasp_force_torque_limit(.3,force,'catalog-per-jaw')
        with self.assertRaises(ValueError):
            grasp_force_profile('unknown')
        with self.assertRaises(ValueError):
            grasp_force_torque_limit(float('nan'),125.,'catalog-per-jaw')


if __name__=='__main__':
    unittest.main()
