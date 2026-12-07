from types import SimpleNamespace
from unittest.mock import Mock
import unittest
import numpy as np

from isaaclab_pipeline.grasp_arm_feedforward import GravityFeedforward


class GravityFeedforwardTests(unittest.TestCase):
    def test_model_table_interpolates_and_keeps_declared_torque_budget(self):
        curve=SimpleNamespace(times=np.asarray([0.,1.]),sample=lambda t:(np.full(6,t),None,None))
        dynamics=SimpleNamespace(static_reports=lambda positions,names,parameters:
            [dict(passed=True,static_torques_nm=q*2.) for q in positions])
        table=GravityFeedforward(dynamics,curve,range(6),{})
        np.testing.assert_allclose(table.sample(.25),.5)
        np.testing.assert_allclose(table.sample(1.),2.)

    def test_invalid_or_over_budget_model_response_is_not_executed(self):
        curve=SimpleNamespace(times=np.asarray([0.,1.]),sample=lambda t:(np.zeros(6),None,None))
        for rows in ([],[dict(passed=False)]*64,
                     [dict(passed=True,static_torques_nm=[float('nan')]*6)]*64):
            dynamics=SimpleNamespace(static_reports=Mock(return_value=rows))
            with self.assertRaises(RuntimeError):GravityFeedforward(dynamics,curve,range(6),{})
