"""Collision checks shared by return lookahead and measured-state execution."""

from functools import lru_cache
import time

import numpy as np

from .motion_limits import ARM_ACCELERATION_RAD_S2, quintic_motion_ticks
from .route_probe import SourceClearance, screen_margin_escape


LANDED_BOX_MARGIN_M = .015
RETURN_MARGIN_RELIEF_M = .005
RETURN_SEARCH_BUDGET_S = .90
FAST_PREGRASP_ROLLER_MARGIN_M = .009
REGRASP_TARGET_PADDING_M = .004


class ReturnSearchBudgetExhausted(Exception):
    pass


def _check_budget(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise ReturnSearchBudgetExhausted()


def _budgeted_samples(samples, deadline):
    for q in samples:
        _check_budget(deadline)
        yield q


def return_checkers(directory, obstacles, checker, guard_margin):
    landed = [box['name'] for box in obstacles if box['name'].startswith('p1_delivered_')]
    roller_margin = FAST_PREGRASP_ROLLER_MARGIN_M if ARM_ACCELERATION_RAD_S2 > 5. else 0.
    if not guard_margin or not landed:
        if roller_margin:
            return SourceClearance(directory, obstacles, roller_margin_m=roller_margin), checker
        return checker, checker
    older = set(landed[:-1])
    growth = np.array([.040, .040, .024]) - 2. * RETURN_MARGIN_RELIEF_M
    expanded = [dict(box, dimensions=(np.asarray(box['dimensions']) + growth).tolist())
                if box['name'] in older else
                dict(box, dimensions=(np.asarray(box['dimensions']) - 2. * RETURN_MARGIN_RELIEF_M).tolist())
                if box['name'] == landed[-1] else box for box in obstacles]
    nominal = [dict(box, dimensions=(np.asarray(box['dimensions']) - 2. * LANDED_BOX_MARGIN_M).tolist())
               if box['name'] == landed[-1] else box for box in obstacles]
    return (SourceClearance(directory, expanded, outlet_margin_m=.010, roller_margin_m=roller_margin),
            SourceClearance(directory, nominal))


def screen_path(samples, aperture, payload, target_core, clearance, baseline, target_padding=0., *, returning=False):
    padded = target_core
    if target_core is not None and target_padding:
        padded = target_core[0], target_core[1] + 2. * target_padding
    options = {'allow_return_pad_overlap': True} if returning else {}
    if clearance is not baseline or padded is not target_core:
        return screen_margin_escape(
            samples,
            lambda q: baseline.screen(q, aperture=aperture, payload=payload, target_core=target_core, **options),
            lambda q: clearance.screen(q, aperture=aperture, payload=payload, target_core=padded, **options))
    for q in samples:
        check = clearance.screen(q, aperture=aperture, payload=payload, target_core=target_core, **options)
        if check['self_unresolved'] or check['world_unresolved']:
            return check
    return None


def direct_samples(start, goal):
    return np.linspace(start, goal, max(2, 1 + int(np.ceil(np.max(np.abs(goal - start)) / .02))))


def offset_joints(q, distance, direction, solver, fk):
    pose = fk(q)
    pose[:3, 3] += distance * direction
    solutions, valid = solver.solve(pose[None], seed=q)
    options = [j for j in solutions[0, valid[0]] if np.max(np.abs(j - q)) <= .65]
    return min(options, key=lambda value: np.linalg.norm(value - q), default=None)


def _vertical_return_blend(start, goal, dt, solver, fk, up, clearance, baseline,
                           target_core, *, target_padding=0., vertical_departures=None, path_screen=None,
                           deadline=None):
    from .transport_blend import make_blend

    directions = [('vertical', up)]
    if target_padding:
        directions.insert(0, ('reverse_approach', -fk(start)[:3, 2]))
    arrival_groups = [[(height, q) for height in heights
                       if (q := offset_joints(goal, height, up, solver, fk)) is not None]
                      for heights in ((.08, .14, .22), (.06, .04, .02))]
    for mode, retreat in directions:
        departures = vertical_departures if mode == 'vertical' else None
        if departures is None:
            departures = [(height, q) for height in (.02, .04, .08, .14)
                          if (q := offset_joints(start, height, retreat, solver, fk)) is not None]
        for group in arrival_groups:
            for depart_height, depart in departures:
                for arrival_height, arrival in group:
                    _check_budget(deadline)
                    blend = make_blend([start, depart, arrival, goal], dt, solver.limits.T)
                    if blend is None:
                        continue
                    _, speed_u, sample = blend
                    params = np.linspace(0., 1., max(2, 1 + int(np.ceil(speed_u / .02))))
                    if path_screen is None:
                        samples = _budgeted_samples((sample(u)[0] for u in params), deadline)
                        conflict = screen_path(samples, 0., None, target_core,
                                               clearance, baseline, target_padding, returning=True)
                    else:
                        conflict = path_screen(sample(params)[0], reject_first=True)
                    if conflict is None:
                        _check_budget(deadline)
                        return blend, (depart_height, arrival_height), mode
    return None, None, None


def _prepend_departure(start, depart, dt, suffix):
    delta = depart - start
    span = np.max(np.abs(delta))
    ticks = quintic_motion_ticks(span, dt)
    m, speed, follow = suffix
    total, duration = ticks + m, ticks * dt

    def sample(u):
        if np.ndim(u):
            return tuple(map(np.stack, zip(*map(sample, u))))
        t = u * total
        if t > ticks:
            return follow(min(1., (t - ticks) / m))
        x = t / ticks
        return (start + x**3 * (10. - 15. * x + 6. * x*x) * delta,
                30. * x*x * (1. - x)**2 * delta / duration,
                60. * x * (1. - x) * (1. - 2. * x) * delta / duration**2)

    return total, max(1.875 * span * total / ticks, speed * total / m), sample


def clear_return_blend(start, goal, dt, solver, fk, up, clearance, baseline,
                       target_core=None, *, target_padding=0., vertical_departures=None, path_screen=None,
                       deadline=None):
    try:
        _check_budget(deadline)
        return _clear_return_blend(start, goal, dt, solver, fk, up, clearance, baseline, target_core,
                                   target_padding=target_padding, vertical_departures=vertical_departures,
                                   path_screen=path_screen, deadline=deadline)
    except ReturnSearchBudgetExhausted:
        return None, None, 'budget_exhausted'


def _clear_return_blend(start, goal, dt, solver, fk, up, clearance, baseline, target_core, *,
                        target_padding, vertical_departures, path_screen, deadline):
    result = _vertical_return_blend(
        start, goal, dt, solver, fk, up, clearance, baseline, target_core,
        target_padding=target_padding, vertical_departures=vertical_departures, path_screen=path_screen,
        deadline=deadline)
    if result[0] is not None or clearance is baseline or target_padding:
        return result

    aim = fk(goal)[:3, 3] - fk(start)[:3, 3]
    aim -= up * (aim @ up)
    if (norm := np.linalg.norm(aim)) < 1e-6:
        return result
    aim /= norm
    side = np.cross(up, aim)
    for distance in (.025, .045, .065):
        for theta in np.deg2rad((45., -45., 90., -90., 0., 180.)):
            _check_budget(deadline)
            direction = (up + np.cos(theta) * aim + np.sin(theta) * side) / np.sqrt(2.)
            depart = offset_joints(start, distance, direction, solver, fk)
            if depart is None or screen_path(
                    _budgeted_samples(direct_samples(start, depart), deadline),
                    0., None, target_core, clearance, baseline, returning=True) is not None:
                continue
            suffix, offsets, _ = _vertical_return_blend(
                depart, goal, dt, solver, fk, up, clearance, baseline, target_core, deadline=deadline)
            if suffix is not None:
                return _prepend_departure(start, depart, dt, suffix), offsets, 'oblique_clearance'
    return result


def return_forecast_probe(start, dt, solver, fk, up, clearance, baseline, target_core, *, target_padding=0.):
    padded_core = target_core
    if target_core is not None and target_padding:
        padded_core = target_core[0], target_core[1] + 2. * target_padding

    def cached_screen(model, core):
        @lru_cache(maxsize=4096)
        def evaluate(joints):
            return model.screen(np.asarray(joints), target_core=core, allow_return_pad_overlap=True)

        return lambda q: evaluate(tuple(q))

    padded = cached_screen(clearance, padded_core)
    nominal = (padded if clearance is baseline and padded_core is target_core
               else cached_screen(baseline, target_core))
    departures = None

    def check(samples, *, reject_first=False, deadline=None):
        if reject_first:
            n = len(samples) - 1
            for index in dict.fromkeys((0, n, n // 2, n // 4, 3 * n // 4)):
                _check_budget(deadline)
                q = samples[index]
                result = padded(q)
                if result['self_unresolved']:
                    return result
                # A real overlap at any existing sample cannot be a margin escape.
                if result['world_unresolved']:
                    real = nominal(q)
                    if real['self_unresolved'] or real['world_unresolved']:
                        return real
        samples = _budgeted_samples(samples, deadline)
        if nominal is not padded:
            return screen_margin_escape(samples, nominal, padded)
        for q in samples:
            result = padded(q)
            if result['self_unresolved'] or result['world_unresolved']:
                return result
        return None

    def probe(goal):
        nonlocal departures
        conflict = check(direct_samples(start, goal))
        if conflict is None:
            return None
        if departures is None:
            departures = [(h, q) for h in (.02, .04, .08, .14)
                          if (q := offset_joints(start, h, up, solver, fk)) is not None]
        deadline = time.perf_counter() + RETURN_SEARCH_BUDGET_S
        blend, _, _ = clear_return_blend(
            start, goal, dt, solver, fk, up, clearance, baseline, target_core,
            target_padding=target_padding,
            vertical_departures=departures, path_screen=lambda samples, **kwargs: check(
                samples, deadline=deadline, **kwargs), deadline=deadline)
        return conflict if blend is None else None

    return probe
