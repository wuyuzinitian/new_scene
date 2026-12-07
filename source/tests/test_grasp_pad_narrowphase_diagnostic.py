import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from scripts.probe_grasp_candidate_constraints import exact_pad_target_report
from isaaclab_pipeline.grasp_asset import PAD_LINKS


class ExactPadDiagnosticContract(unittest.TestCase):
    def root(self):
        root=ET.Element('robot')
        for name in PAD_LINKS:
            link=ET.SubElement(root,'link',name=name)
            geometry=ET.SubElement(ET.SubElement(link,'collision'),'geometry')
            ET.SubElement(geometry,'box',size='.02 .04 .01')
        return root

    def frames(self,root,joints):
        frame=np.eye(4);frame[0,3]=joints['joint']
        return {name:frame.copy() for name in PAD_LINKS}

    def run_report(self,positions,**kwargs):
        target=dict(name='parcel',center=[0.,0.,0.],dimensions=[.1,.1,.1],
            quaternion_wxyz=[1.,0.,0.,0.])
        with patch('scripts.probe_grasp_candidate_constraints.link_poses',side_effect=self.frames):
            return exact_pad_target_report(self.root(),['joint'],positions,0.,target,**kwargs)

    def test_initial_penetration_cannot_pass_by_exiting_later(self):
        report=self.run_report([[.055],[.08]])
        self.assertFalse(report['passed'])
        self.assertEqual(report['sample'],0)

    def test_intermediate_collision_is_not_hidden_by_clear_endpoints(self):
        report=self.run_report([[-.08],[0.],[.08]])
        self.assertFalse(report['passed'])
        self.assertEqual(report['sample'],1)

    def test_positive_clearance_is_required_at_every_sample(self):
        self.assertFalse(self.run_report([[.0602]])['passed'])
        self.assertTrue(self.run_report([[.061],[.08]])['passed'])

    def test_invalid_or_empty_samples_fail_closed(self):
        for positions in ([],[[float('nan')]],[[0.,1.]]):
            with self.assertRaises(ValueError):self.run_report(positions)
        with self.assertRaises(ValueError):self.run_report([[.08]],minimum_gap_m=0.)


if __name__=='__main__':
    unittest.main()
