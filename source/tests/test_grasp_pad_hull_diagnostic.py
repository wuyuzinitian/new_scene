import itertools
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog

from scripts.probe_grasp_pad_hull import ConvexSeparationProbe


class ConvexSeparationContract(unittest.TestCase):
    def setUp(self):
        self.probe=ConvexSeparationProbe(np.asarray(list(itertools.product((-.05,.05),repeat=3))))

    def test_face_separation_reports_metric_gap(self):
        self.assertAlmostEqual(self.probe.sufficient_gap([.08,0.,0.],np.eye(3),[.02]*3),.02)

    def test_overlap_cannot_be_proven_clear(self):
        self.assertLess(self.probe.sufficient_gap([.055,0.,0.],np.eye(3),[.02]*3),0.)

    def test_rotated_box_keeps_true_projected_extent(self):
        rotation=Rotation.from_euler('z',45.,degrees=True).as_matrix()
        gap=self.probe.sufficient_gap([.08,0.,0.],rotation,[.02]*3)
        self.assertAlmostEqual(gap,.03-.01*np.sqrt(2.))

    def test_invalid_geometry_fails_closed(self):
        for dimensions in ([0.,.02,.02],[.02,float('nan'),.02]):
            with self.assertRaises(ValueError):self.probe.sufficient_gap([.08,0.,0.],np.eye(3),dimensions)
        with self.assertRaises(ValueError):self.probe.sufficient_gap([.08,0.,0.],np.diag([1.,1.,-1.]),[.02]*3)

    def test_skew_edges_separate_when_all_face_axes_overlap(self):
        center=[.028587430097097383,.06691155047142736,-.06371592476887229]
        rotation=np.array([[.29426526594360536,-.49885796633016505,-.8151985541498898],
            [-.8000195146223639,-.5952107992285485,.07545118093913161],
            [-.5228544056260176,.6299720897870352,-.5742459722164531]])
        gap=self.probe.sufficient_gap(center,rotation,[.08,.03,.015],minimum_gap_m=.0005)
        self.assertAlmostEqual(gap,.004024042455241947)
        self.assertLess(self.probe.sufficient_gap(center,rotation,[.08,.03,.015],minimum_gap_m=.005),.005)

    def test_random_clearance_proofs_agree_with_independent_halfspace_intersection(self):
        rng=np.random.default_rng(20261029)
        for _ in range(100):
            rotation=Rotation.random(random_state=rng).as_matrix()
            center=rng.uniform(-.1,.1,3);half=np.array([.04,.015,.0075])
            gap=self.probe.sufficient_gap(center,rotation,2*half)
            axes=np.vstack((np.eye(3),-np.eye(3),rotation.T,-rotation.T))
            bounds=np.r_[np.full(6,.05),half+rotation.T@center,half-rotation.T@center]
            intersection=linprog(np.zeros(3),A_ub=axes,b_ub=bounds,
                bounds=[(None,None)]*3,method='highs')
            self.assertIn(intersection.status,(0,2))
            self.assertEqual(gap>0.,not intersection.success)

    def test_negative_margin_is_invalid(self):
        with self.assertRaises(ValueError):
            self.probe.sufficient_gap([.08,0.,0.],np.eye(3),[.02]*3,minimum_gap_m=-.001)


if __name__=='__main__':
    unittest.main()
