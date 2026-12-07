from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
from isaaclab_pipeline import grasp_sphere_depths as fused


def test_fused_arithmetic_matches_original_values_exactly(monkeypatch):
    monkeypatch.setenv('GRASP_FUSED_SPHERE_DEPTHS','1')
    rng=np.random.default_rng(71)
    # Exercise arithmetic even on hosts where the optional JIT is unavailable.
    kernel=fused._kernel or fused._distance_depths
    with patch.object(fused,'_kernel',kernel):
        for count in [0,1,7,41]:
            spheres=rng.normal(size=(count,27,4))
            spheres[...,3]=rng.uniform(-.01,.08,(count,27))
            inverse=np.r_[rng.normal(size=3),Rotation.random(random_state=rng).as_quat()[[3,0,1,2]]]
            sizes=rng.uniform(.01,.5,3)
            expected=obstacle_sphere_penetrations(spheres,inverse,sizes)
            actual=fused.sphere_box_depths(spheres,inverse,sizes)
            assert actual.dtype==expected.dtype and actual.shape==expected.shape
            assert actual.tobytes()==expected.tobytes()


def test_surface_boundary_and_disabled_spheres_match_exactly(monkeypatch):
    monkeypatch.setenv('GRASP_FUSED_SPHERE_DEPTHS','1')
    spheres=np.array([[[.6,0.,0.,.1],[.6,0.,0.,-.1],[.5,.5,0.,.01],
        [np.nextafter(.6,0.),0.,0.,.1],[np.nextafter(.6,1.),0.,0.,.1]]])
    with patch.object(fused,'_kernel',fused._kernel or fused._distance_depths):
        expected=obstacle_sphere_penetrations(spheres,[0.,0.,0.,1.,0.,0.,0.],[1.,1.,1.])
        actual=fused.sphere_box_depths(spheres,[0.,0.,0.,1.,0.,0.,0.],[1.,1.,1.])
        assert actual.tobytes()==expected.tobytes()


def test_optional_backend_can_be_disabled(monkeypatch):
    monkeypatch.setenv('GRASP_FUSED_SPHERE_DEPTHS','0')
    with patch.object(fused,'obstacle_sphere_penetrations',return_value='original') as original:
        assert fused.sphere_box_depths(None,None,None)=='original'
        original.assert_called_once_with(None,None,None)


def test_failed_optional_warmup_falls_back_before_execution(monkeypatch):
    import pytest
    from unittest.mock import Mock
    monkeypatch.setenv('GRASP_FUSED_SPHERE_DEPTHS','1')
    with patch.object(fused,'_kernel',Mock(side_effect=RuntimeError('compiler unavailable'))):
        with pytest.warns(RuntimeWarning,match='using original collision arithmetic'):
            fused.warm_sphere_depths()
        assert fused._kernel is None
        with patch.object(fused,'obstacle_sphere_penetrations',return_value='original'):
            assert fused.sphere_box_depths(None,None,None)=='original'
