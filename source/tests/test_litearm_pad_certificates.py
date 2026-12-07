import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe
from litearm_migration.pad_certificates import pad_gaps


@pytest.mark.parametrize('margin', [0., .002, .011])
def test_mixed_clearance_certificates_keep_source_decisions(monkeypatch, margin):
    monkeypatch.setenv('LITEARM_MIXED_PAD_CERTIFICATES', '1')
    rng = np.random.default_rng(42)
    hull = ConvexSeparationProbe(rng.normal(size=(240, 3)) * [.05, .03, .02])
    centers = rng.normal(size=(2000, 3)) * [.15, .12, .08]
    rotations = Rotation.random(len(centers), random_state=rng).as_matrix()
    dimensions = np.array([.021, .018, .035])
    expected = hull.sufficient_gaps(centers, rotations, dimensions, minimum_gap_m=margin)
    actual = pad_gaps(hull, centers, rotations, dimensions, minimum_gap_m=margin)
    np.testing.assert_array_equal(expected >= margin, actual >= margin)
    assert np.array_equal(expected[expected < margin], actual[actual < margin])


def test_bad_rotation_keeps_source_error(monkeypatch):
    monkeypatch.setenv('LITEARM_MIXED_PAD_CERTIFICATES', '1')
    hull = ConvexSeparationProbe(np.vstack([np.zeros(3), np.eye(3)]))
    with pytest.raises(ValueError, match='proper box poses'):
        pad_gaps(hull, np.array([[9., 9., 9.]]), np.ones((1, 3, 3)), np.ones(3),
                 minimum_gap_m=0.)
