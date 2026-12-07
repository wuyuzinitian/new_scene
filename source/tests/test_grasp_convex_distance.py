import copy
import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from weakref import WeakKeyDictionary

import numpy as np

from isaaclab_pipeline import grasp_convex_distance as native
from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
from isaaclab_pipeline.curobo_planner import _collision_digest


class NativeConvexCertificate(unittest.TestCase):
    def hull(self):
        return ConvexSeparationProbe(np.asarray(list(itertools.product((-.01,.01),repeat=3))))

    def query(self,first,second,center,nearest,distance):
        def measure(a,b,request,result):
            result.nearest_points=nearest
            return distance
        fake=SimpleNamespace(Convex=Mock(return_value=object()),
            CollisionObject=Mock(return_value=object()),Transform=Mock(return_value=object()),
            DistanceResult=SimpleNamespace,DistanceRequest=Mock(return_value=object()),distance=measure)
        with patch.object(native,'fcl',fake),patch.object(native,'_GEOMETRIES',WeakKeyDictionary()):
            return native.native_support_gap(first,second,np.asarray(center),np.eye(3))

    def test_positive_library_distance_cannot_authorize_overlapping_source_geometry(self):
        self.assertLess(self.query(self.hull(),self.hull(),[0.,0.,0.],[[0.,0.,0.],[1.,0.,0.]],100.),0.)

    def test_gap_is_recomputed_from_transformed_source_vertices(self):
        self.assertAlmostEqual(self.query(self.hull(),self.hull(),[.1,0.,0.],
            [[.01,0.,0.],[.09,0.,0.]],100.),.08)

    def test_invalid_native_measurements_fail_closed(self):
        for distance,nearest in ((float('nan'),[[0.,0.,0.],[1.,0.,0.]]),
                (-1.,[[0.,0.,0.],[1.,0.,0.]]),(0.,[[0.,0.,0.],[1.,0.,0.]]),
                (1.,[[float('nan')]*3,[1.,0.,0.]]),(1.,[[0.,0.,0.]]*2),(1.,[])):
            self.assertEqual(self.query(self.hull(),self.hull(),[.1,0.,0.],nearest,distance),-np.inf)

    @unittest.skipIf(native.fcl is None,'Optional native convex library not installed')
    def test_native_cache_does_not_change_serialized_or_copied_geometry(self):
        first,second=self.hull(),self.hull()
        before=_collision_digest(vars(first))
        self.assertAlmostEqual(native.native_support_gap(first,second,np.array([.1,0.,0.]),np.eye(3)),.08)
        self.assertEqual(_collision_digest(vars(first)),before)
        self.assertEqual(_collision_digest(vars(copy.deepcopy(first))),before)
