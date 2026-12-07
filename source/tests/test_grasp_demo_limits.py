import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from isaaclab_pipeline.grasp_demo_limits import (DEMO_ENV, ARM_JOINTS,
    DEMO_POSITION_BOUND_RAD, demo_urdf)


class DemoLimitsTest(unittest.TestCase):
    def test_only_arm_position_limits_change_and_source_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'robot.urdf'
            root = ET.Element('robot')
            for name in (*ARM_JOINTS, 'finger'):
                joint = ET.SubElement(root, 'joint', name=name, type='revolute')
                ET.SubElement(joint, 'limit', lower='-1', upper='1', effort='16', velocity='5')
            source.write_bytes(ET.tostring(root))
            original = source.read_bytes()
            with patch.dict(os.environ, {DEMO_ENV: '0'}):
                self.assertEqual(demo_urdf(source), source)
            with patch.dict(os.environ, {DEMO_ENV: '1'}):
                result = demo_urdf(source)
                self.assertEqual(demo_urdf(source), result)
                self.assertEqual(demo_urdf(result), result)
            self.assertNotEqual(source, result)
            self.assertEqual(source.read_bytes(), original)
            for joint in ET.parse(result).getroot():
                limit = joint.find('limit')
                self.assertEqual(limit.get('velocity'), '5')
                self.assertEqual(limit.get('effort'), '16')
                bound = DEMO_POSITION_BOUND_RAD if joint.get('name') in ARM_JOINTS else 1
                self.assertEqual(float(limit.get('lower')), -bound)
                self.assertEqual(float(limit.get('upper')), bound)

    def test_invalid_environment_rejected(self):
        with patch.dict(os.environ, {DEMO_ENV: 'yes'}):
            with self.assertRaises(ValueError):
                demo_urdf('unused')
