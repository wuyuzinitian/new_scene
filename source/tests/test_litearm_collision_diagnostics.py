import numpy as np
import pytest

from litearm_migration.audit_rejected_geometry import separation
from litearm_migration.collision_diagnostics import record


def test_source_hull_separation_certificate():
    cube = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    assert separation(cube, cube+[1.02, 0., 0.]) == pytest.approx(.02)
    assert separation(cube, cube+[.9, 0., 0.]) == pytest.approx(0.)
    assert separation(cube, cube+[1., 0., 0.]) == pytest.approx(0.)


def test_diagnostics_disabled_has_no_planner_access(monkeypatch):
    monkeypatch.delenv('LITEARM_COLLISION_DIAGNOSTICS', raising=False)
    record(object(), [], [], [False])
