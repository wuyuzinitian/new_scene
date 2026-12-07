import numpy as np
import pytest

from p1_migration import return_route
from p1_migration.motion_limits import ARM_ACCELERATION_RAD_S2
from p1_migration.route_probe import screen_margin_escape


def report(value):
    return dict(self_unresolved=[], world_unresolved=[] if value is None else [
        dict(pair=['finger', 'landed'], witness_m=value)])


def test_return_allows_departure_from_initial_margin_only():
    base = lambda _: report(None)
    assert screen_margin_escape([-.004, -.002, None, None], base, report) is None
    assert screen_margin_escape([-.004, -.005, None], base, report) == report(-.005)
    assert screen_margin_escape([-.004, None, -.001], base, report) == report(-.001)
    assert screen_margin_escape([-.004, -.002], base, report) == report(-.002)


def test_return_does_not_accept_actual_collision_at_start():
    assert screen_margin_escape([-.004, None], lambda _: report(-.001), report) == report(-.001)


def test_return_timeout_never_publishes_a_partially_checked_blend(monkeypatch):
    def incomplete(*_args, **kwargs):
        list(return_route._budgeted_samples([np.zeros(2)], kwargs['deadline']))
        raise AssertionError('Unverified path reached the result')

    readings = iter([3., 4.])
    monkeypatch.setattr(return_route.time, 'perf_counter', lambda: next(readings))
    monkeypatch.setattr(return_route, '_vertical_return_blend', incomplete)
    assert return_route.clear_return_blend(
        None, None, .01, None, None, None, None, None, deadline=4.) == (None, None, 'budget_exhausted')


def test_return_relief_reduces_only_optional_landed_box_padding(monkeypatch):
    monkeypatch.setattr(return_route, 'SourceClearance',
                        lambda _directory, boxes, **kwargs: (boxes, kwargs))
    older, recent, observed = [dict(name=name, dimensions=[.23, .13, .13]) for name in
                               ('p1_delivered_1', 'p1_delivered_2', 'p1_observed_instance_3')]
    guarded, baseline = return_route.return_checkers(None, [older, recent, observed], None, True)
    np.testing.assert_allclose(guarded[0][0]['dimensions'], [.26, .16, .144])
    np.testing.assert_allclose(guarded[0][1]['dimensions'], [.22, .12, .12])
    np.testing.assert_allclose(baseline[0][1]['dimensions'], [.20, .10, .10])
    assert baseline[0][0] == older
    assert guarded[0][2] == baseline[0][2] == observed
    assert guarded[1]['outlet_margin_m'] == .010


def test_fast_pregrasp_enlarges_only_the_roller_even_before_first_pick(monkeypatch):
    monkeypatch.setattr(return_route, 'ARM_ACCELERATION_RAD_S2', 30.)
    monkeypatch.setattr(return_route, 'SourceClearance',
                        lambda _directory, boxes, **kwargs: (boxes, kwargs))
    nominal = object()
    guarded, baseline = return_route.return_checkers(None, [], nominal, True)
    assert guarded == ([], {'roller_margin_m': .009})
    assert baseline is nominal


@pytest.mark.parametrize('actual_collision', [False, True])
def test_oblique_departure_clears_only_optional_margin(monkeypatch, actual_collision):
    start = np.zeros(3)
    goal = np.array([.2, .1, .1])

    class World:
        def __init__(self, limit):
            self.limit = limit

        def screen(self, q, **_):
            return report(q[0] - self.limit if q[0] < self.limit else None)

    def fk(q):
        pose = np.eye(4)
        pose[:3, 3] = q
        return pose

    def vertical(q, goal, *_args, **_kwargs):
        if not q[0]:
            return None, None, None
        step = goal - q
        return (100, .3, lambda u: (q + step*u*u*(3.-2.*u),
                                  6.*u*(1.-u)*step, (6.-12.*u)*step)), (.02, .08), 'vertical'

    monkeypatch.setattr(return_route, '_vertical_return_blend', vertical)
    monkeypatch.setattr(return_route, 'offset_joints', lambda q, dist, direction, *_: q + dist*direction)
    guarded = World(.005)
    nominal = World(.001 if actual_collision else 0.)
    blend, _, mode = return_route.clear_return_blend(
        start, goal, .01, None, fk, np.array([0., 0., 1.]), guarded, nominal)
    if actual_collision:
        assert blend is None
        return
    assert mode == 'oblique_clearance'
    ticks, _, sample = blend
    q, dq, ddq = sample(np.linspace(0., 1., ticks + 1))
    assert np.allclose(q[0], start) and np.allclose(q[-1], goal)
    assert np.max(np.abs(dq)) <= 5.
    assert np.max(np.abs(ddq)) <= ARM_ACCELERATION_RAD_S2
    assert return_route.screen_path(q, 0., None, None, guarded, nominal) is None
