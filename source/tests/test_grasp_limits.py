import unittest
import xml.etree.ElementTree as ET
import numpy as np

from isaaclab_pipeline.grasp_asset import URDF,DRIVE_JOINT,PAD_LINKS,link_poses
from isaaclab_pipeline.grasp_limits import MAX_GRASP_WIDTH_M,validate_grasp_width


class GraspWidthContract(unittest.TestCase):
    def test_approved_128mm_and_narrower_requests(self):
        self.assertEqual(validate_grasp_width(),.128)
        for width in (.001,.100,.120,.1252,.128):
            self.assertEqual(validate_grasp_width(width),width)

    def test_unapproved_or_invalid_width_is_rejected(self):
        for width in (0.,-.1,.128001,.14,float('nan'),float('inf')):
            with self.subTest(width=width),self.assertRaises(ValueError):
                validate_grasp_width(width)

    def test_approved_width_fits_unmodified_source_hand(self):
        frames=link_poses(ET.parse(URDF).getroot(),{DRIVE_JOINT:0.})
        opening=np.linalg.norm(frames[PAD_LINKS[0]][:3,3]-frames[PAD_LINKS[1]][:3,3])-.0075
        self.assertGreater(opening,MAX_GRASP_WIDTH_M)
        self.assertLess(opening-MAX_GRASP_WIDTH_M,.001)


if __name__=='__main__':
    unittest.main()
