import unittest
import numpy as np

from isaaclab_pipeline.grasp_asset import recorded_hand_configuration,MIMIC_MULTIPLIERS


class RecordedHandStateContract(unittest.TestCase):
    def test_only_float_tail_is_normalized_without_mutating_source(self):
        values=MIMIC_MULTIPLIERS*(.7+1e-7);original=values.copy()
        actual,report=recorded_hand_configuration(values)
        np.testing.assert_array_equal(values,original)
        self.assertAlmostEqual(actual[0],.7,places=12)
        np.testing.assert_array_equal(actual[1:],original[1:])
        self.assertLessEqual(report['maximum_adjustment_rad'],1e-6)

    def test_real_limit_violation_or_invalid_record_is_rejected(self):
        for values in (MIMIC_MULTIPLIERS*.701,[0.]*5,[float('nan')]*6):
            with self.assertRaises(ValueError):recorded_hand_configuration(values)


if __name__=='__main__':unittest.main()
