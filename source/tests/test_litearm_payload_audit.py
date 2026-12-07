import itertools

import numpy as np

from litearm_migration.audit_payload_rejections import intersection_radius


def test_intersection_certificate_sign():
    cube = np.asarray(list(itertools.product((-1., 1.), repeat=3)))
    assert np.isclose(intersection_radius(cube, cube), 1.)
    assert np.isclose(intersection_radius(cube, cube+[2., 0., 0.]), 0.)
    assert intersection_radius(cube, cube+[3., 0., 0.]) < 0.
    assert intersection_radius(cube, cube+[1.5, 0., 0.]) > 0.
