"""Diagnostic gravity equilibrium for averaged contacts; never an execution gate."""
import numpy as np
from scipy.optimize import linprog


def gravity_contact_feasibility(normal_on_fingers, contact_positions, center_of_mass,
        mass_kg, coefficient, *, force_cap_per_jaw_n=125., cone_sides=32,
        torsional_patch_radius_m=0.):
    normals = np.asarray(normal_on_fingers, dtype=float)
    points = np.asarray(contact_positions, dtype=float)
    center = np.asarray(center_of_mass, dtype=float)
    if (normals.shape != (2, 3) or points.shape != (2, 3) or center.shape != (3,) or
            not all(np.isfinite(value).all() for value in (normals, points, center)) or
            not np.isfinite([mass_kg, coefficient, force_cap_per_jaw_n, torsional_patch_radius_m]).all() or
            min(mass_kg, coefficient, force_cap_per_jaw_n) <= 0. or
            torsional_patch_radius_m < 0. or
            not isinstance(cone_sides, int) or cone_sides < 8):
        raise ValueError('Expected finite two-contact data and positive physical bounds')
    result = dict(diagnostic_only=True, used_for_acceptance=False,
        physical_grasp_proven=False, mass_kg=float(mass_kg), coefficient=float(coefficient),
        force_cap_per_jaw_n=float(force_cap_per_jaw_n), cone_sides=cone_sides,
        torsional_patch_radius_m=float(torsional_patch_radius_m),
        model='Inscribed polyhedral point-friction cones; no pad torsion or support surface',
        sign_convention='Input force on finger; object receives opposite force')
    lengths = np.linalg.norm(normals, axis=1)
    if min(lengths) <= .1 or np.linalg.norm(points[0] - points[1]) <= 1.e-5:
        return dict(result, available=False, feasible=False, reason='No distinct bilateral contact')
    columns = []
    for normal, point in zip(-normals / lengths[:, None], points):
        axis = np.eye(3)[np.argmin(abs(normal))]
        tangent = np.cross(normal, axis)
        tangent /= np.linalg.norm(tangent)
        other = np.cross(normal, tangent)
        for angle in np.arange(cone_sides) * (2. * np.pi / cone_sides):
            force = normal + coefficient * (np.cos(angle) * tangent + np.sin(angle) * other)
            columns.append(np.r_[force, np.cross(point - center, force)])
    nforce = 2 * cone_sides
    if torsional_patch_radius_m:
        # Optimistic soft-finger bound: tangential friction and torsion share
        # no friction budget here. Feasibility is only a diagnostic upper bound.
        for normal in -normals / lengths[:, None]:
            columns.extend((np.r_[np.zeros(3), normal], np.r_[np.zeros(3), -normal]))
        result['model'] = 'Optimistic soft-finger torsion bound; not a calibrated patch model'
    matrix = np.array(columns).T
    bounds = np.zeros((2 + (2 if torsional_patch_radius_m else 0), len(columns)))
    bounds[0, :cone_sides] = 1.
    bounds[1, cone_sides:nforce] = 1.
    bound_values = [force_cap_per_jaw_n, force_cap_per_jaw_n]
    if torsional_patch_radius_m:
        for side in (0, 1):
            bounds[2 + side, side * cone_sides:(side + 1) * cone_sides] = -coefficient * torsional_patch_radius_m
            bounds[2 + side, nforce + 2 * side:nforce + 2 * side + 2] = 1.
        bound_values.extend((0., 0.))
    load = np.array([0., 0., mass_kg * 9.81, 0., 0., 0.])
    solved = linprog(np.ones(len(columns)), A_ub=bounds,
        b_ub=np.asarray(bound_values), A_eq=matrix, b_eq=load,
        bounds=(0., None), method='highs')
    result.update(available=True, feasible=bool(solved.success), solver_status=int(solved.status))
    if solved.success:
        residual = matrix @ solved.x - load
        result.update(required_normal_force_per_jaw_n=(bounds[:2] @ solved.x).tolist(),
            force_balance_residual_n=float(np.linalg.norm(residual[:3])),
            moment_balance_residual_nm=float(np.linalg.norm(residual[3:])))
    return result
