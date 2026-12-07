"""Offline torque-constrained timing; results require collision/execution validation.

Run in the isolated piper_dynamics_py311 environment, not the Isaac environment.
All payload quantities are expressed in the named tool frame, in SI units.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pinocchio as pin
import toppra as ta
import toppra.algorithm as algo
import toppra.constraint as constraint

from .dynamics_client import source_cubic_path, DynamicsRetimingError


class RobotDynamics:
    def tool_kinematics_batch(self,positions):
        """Exact URDF TCP pose and base-expressed geometric Jacobian."""
        values=np.asarray(positions,dtype=float)
        if (values.ndim!=2 or values.shape[1]!=self.model.nq or not len(values)
                or len(values)>4096 or not np.isfinite(values).all()):
            raise ValueError('Tool kinematics requires1..4096 finite arm states')
        frame_id=self.model.getFrameId(self.wrench_frame)
        poses=[];jacobians=[]
        for q in values:
            pin.framesForwardKinematics(self.model,self.data,q)
            poses.append(self.data.oMf[frame_id].homogeneous.copy())
            jacobians.append(pin.computeFrameJacobian(self.model,self.data,q,frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).copy())
        return dict(tool_poses_base_m=np.asarray(poses),jacobians_base=np.asarray(jacobians),
            frame_name=self.wrench_frame,jacobian_reference_frame='LOCAL_WORLD_ALIGNED',
            twist_order='linear_xyz_angular_xyz')

    def __init__(self, urdf, parameters):
        self.model = pin.buildModelFromUrdf(str(urdf))
        locked = parameters.get('locked_gripper_joint_positions')
        if locked is not None:
            from .grasp_asset import GRIPPER_JOINTS
            if set(locked) != set(GRIPPER_JOINTS):
                raise ValueError('All six measured gripper joints must bind the dynamics model')
            reference = pin.neutral(self.model)
            ids = []
            for name in GRIPPER_JOINTS:
                if not self.model.existJointName(name) or not np.isfinite(locked[name]):
                    raise ValueError('Invalid locked gripper joint')
                joint_id = self.model.getJointId(name)
                reference[self.model.joints[joint_id].idx_q] = float(locked[name])
                ids.append(joint_id)
            self.model = pin.buildReducedModel(self.model, ids, reference)
        self.parameters = parameters
        n = self.model.nv
        if self.model.nq != n:
            raise ValueError('Only fixed-base bounded revolute joints are supported')
        self.names = list(self.model.names)[1:]
        if self.names != parameters['joint_names']:
            raise ValueError('Dynamics joint order must match the execution contract')
        self.effort = np.asarray(parameters['effort_limits_nm'], dtype=float)
        self.armature = np.asarray(parameters['armature_kg_m2'], dtype=float)
        if (self.effort.shape != (n,) or self.armature.shape != (n,)
                or not np.isfinite(self.effort).all() or np.any(self.effort <= 0)
                or not np.isfinite(self.armature).all() or np.any(self.armature < 0)):
            raise ValueError('Invalid effort or rotor inertia limits')
        self.gravity = np.asarray(parameters['gravity_base_m_s2'], dtype=float)
        if self.gravity.shape != (3,) or not np.isfinite(self.gravity).all():
            raise ValueError('Invalid base-frame gravity')
        self.model.gravity.linear = self.gravity
        self.base_model = self.model.copy()
        self.base_data = self.base_model.createData()
        self.robot_gravity_enabled = parameters['robot_gravity_enabled']
        if not isinstance(self.robot_gravity_enabled, bool):
            raise ValueError('robot_gravity_enabled must be explicit boolean')
        self.speed = np.asarray(parameters.get('velocity_limits_rad_s', self.model.velocityLimit), dtype=float).copy()
        acceleration_limits = parameters.get('joint_acceleration_limits_rad_s2')
        self.acceleration_limits = (
            None if acceleration_limits is None else np.asarray(acceleration_limits, dtype=float)
        )
        if self.acceleration_limits is not None and (
                self.acceleration_limits.shape != (n,)
                or not np.isfinite(self.acceleration_limits).all()
                or np.any(self.acceleration_limits <= 0)):
            raise ValueError('Invalid joint acceleration limits')
        if self.speed.shape != (n,) or np.any(self.speed <= 0) or not np.isfinite(self.speed).all():
            raise ValueError('Invalid velocity limits')
        if 'velocity_limits_rad_s' in parameters and not parameters.get('velocity_limits_source'):
            raise ValueError('Velocity overrides require a source')
        if np.any(self.speed > self.model.velocityLimit + 1e-9):
            raise ValueError('Velocity limits cannot exceed the robot model limits')
        payload = parameters.get('payload')
        self.payload = payload
        if payload is not None:
            mass = float(payload['mass_kg'])
            com = np.asarray(payload['com_tool_m'], dtype=float)
            inertia = np.asarray(payload['inertia_com_tool_kg_m2'], dtype=float)
            if (not np.isfinite(mass) or mass <= 0 or com.shape != (3,)
                    or inertia.shape != (3, 3) or not np.isfinite(com).all()
                    or not np.isfinite(inertia).all()
                    or not np.allclose(inertia, inertia.T)
                    or np.linalg.eigvalsh(inertia).min() <= 0):
                raise ValueError('Invalid payload spatial inertia')
            eigenvalues = np.linalg.eigvalsh(inertia)
            if eigenvalues[-1] > eigenvalues[:2].sum() + 1e-10:
                raise ValueError('Payload inertia violates the triangle inequality')
            if not self.model.existFrame(payload['tool_frame']):
                raise ValueError('Unknown payload tool frame')
            frame = self.model.frames[self.model.getFrameId(payload['tool_frame'])]
            inertia = .5 * (inertia + inertia.T)
            self.model.appendBodyToJoint(
                frame.parentJoint, pin.Inertia(mass, com, inertia), frame.placement,
            )
        self.data = self.model.createData()
        self.wrench_frame = parameters.get('attachment_frame', 'graspgen_base')
        if not self.model.existFrame(self.wrench_frame):
            raise ValueError('Unknown attachment frame')
        self.wrench_limits = parameters.get('attachment_wrench_limits')
        if self.wrench_limits is not None:
            self.wrench_limits = np.asarray(self.wrench_limits, dtype=float)
            if (self.wrench_limits.shape != (6,) or not np.isfinite(self.wrench_limits).all()
                    or np.any(self.wrench_limits <= 0)):
                raise ValueError('Attachment limits must be positive [Fx,Fy,Fz,Mx,My,Mz] in N/Nm')
            if not parameters.get('attachment_wrench_source'):
                raise ValueError('Attachment limits require a source, not assumed values')
        from .native_rnea import load_native_rnea
        self._native_batch_rnea, self.inverse_dynamics_batch_backend = load_native_rnea(
            pin.__version__, np.__version__)

    def inverse_dynamics(self, q, velocity, acceleration):
        torque = (np.asarray(pin.rnea(self.model, self.data, q, velocity, acceleration))
                  .copy() + self.armature * acceleration)
        if not self.robot_gravity_enabled:
            # Isaac disables gravity on robot links, but not on the parcel.
            torque -= pin.computeGeneralizedGravity(self.base_model, self.base_data, q)
        return torque

    def inverse_dynamics_batch(self, positions, velocities, accelerations):
        values = [np.asarray(a, dtype=float) for a in (positions, velocities, accelerations)]
        if (values[0].ndim != 2 or values[0].shape[1] != self.model.nv
                or any(a.shape != values[0].shape for a in values[1:])):
            raise ValueError('Invalid inverse-dynamics batch dimensions')
        if not len(values[0]):
            return np.empty_like(values[0])
        if self._native_batch_rnea is None:
            return np.asarray([self.inverse_dynamics(q, v, a) for q, v, a in zip(*values)])
        return np.asarray(self._native_batch_rnea(self.model, self.base_model, *values,
            self.armature, self.robot_gravity_enabled)).reshape(values[0].shape)

    def payload_wrench(self, q, velocity, acceleration):
        """Rigid payload wrench about the attachment origin, in attachment axes."""
        if self.payload is None:
            return np.zeros(6)
        pin.forwardKinematics(self.model, self.data, q, velocity, acceleration)
        pin.updateFramePlacements(self.model, self.data)
        contact = self.model.getFrameId(self.wrench_frame)
        tool = self.model.getFrameId(self.payload['tool_frame'])
        transform = self.data.oMf[contact].inverse() * self.data.oMf[tool]
        com = transform.act(np.asarray(self.payload['com_tool_m'], dtype=float))
        inertia = np.asarray(self.payload['inertia_com_tool_kg_m2'], dtype=float)
        inertia = transform.rotation @ (.5 * (inertia + inertia.T)) @ transform.rotation.T
        v = pin.getFrameVelocity(self.model, self.data, contact, pin.ReferenceFrame.LOCAL)
        a = pin.getFrameClassicalAcceleration(self.model, self.data, contact, pin.ReferenceFrame.LOCAL)
        com_acceleration = (a.linear + np.cross(a.angular, com)
                            + np.cross(v.angular, np.cross(v.angular, com)))
        gravity_local = self.data.oMf[contact].rotation.T @ self.gravity
        force = float(self.payload['mass_kg']) * (com_acceleration - gravity_local)
        moment = (inertia @ a.angular + np.cross(v.angular, inertia @ v.angular)
                  + np.cross(com, force))
        return np.r_[force, moment]


class BatchedJointTorqueConstraint(constraint.JointTorqueConstraint):
    """Use the existing native RNEA batch for TOPPRA's unchanged coefficients."""

    def __init__(self, dynamics):
        self.dynamics = dynamics
        super().__init__(lambda q, v, a: dynamics.inverse_dynamics(q, v, a) / dynamics.effort,
            np.column_stack([-np.ones(dynamics.model.nv), np.ones(dynamics.model.nv)]),
            np.zeros(dynamics.model.nv),
            discretization_scheme=constraint.DiscretizationType.Interpolation)

    def compute_constraint_params(self, path, gridpoints):
        from toppra.constraint.linear_constraint import canlinear_colloc_to_interpolate

        if path.dof != self.get_dof():
            raise ValueError('Torque constraint and path dimensions differ')
        positions, tangent, curvature = path.eval(gridpoints), path.evald(gridpoints), path.evaldd(gridpoints)
        zeros = np.zeros_like(positions)
        batch = self.dynamics.inverse_dynamics_batch
        c = batch(positions, zeros, zeros) / self.dynamics.effort
        a = batch(positions, zeros, tangent) / self.dynamics.effort - c
        b = batch(positions, tangent, curvature) / self.dynamics.effort - c
        for index in range(self.dof):
            c[:, index] += self.fs_coef[index] * np.sign(tangent[:, index])
        identity = np.eye(self.dof)
        F = np.vstack([identity, -identity])
        g = np.r_[self.tau_lim[:, 1], -self.tau_lim[:, 0]]
        if self.discretization_type == constraint.DiscretizationType.Collocation:
            return a, b, c, F, g, None, None
        if self.discretization_type == constraint.DiscretizationType.Interpolation:
            return canlinear_colloc_to_interpolate(a, b, c, F, g, None, None, gridpoints, identical=True)
        raise NotImplementedError('Unsupported torque constraint discretization')


class CubicIntervalAccelerationConstraint(constraint.LinearConstraint):
    """Bound the full quadratic acceleration curve inside each cubic path span."""

    def __init__(self, limits):
        super().__init__()
        self.limits = np.asarray(limits, dtype=float)
        if (self.limits.ndim != 1 or not np.isfinite(self.limits).all()
                or np.any(self.limits <= 0.)):
            raise ValueError('Invalid cubic interval acceleration limits')
        self.dof = len(self.limits)
        self.identical = True
        self._format_string = '    Continuous cubic-interval acceleration bounds\n'

    def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
        grid = np.asarray(gridpoints, dtype=float)
        if (path.dof != self.dof or grid.ndim != 1 or len(grid) < 2
                or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0.)):
            raise ValueError('Invalid cubic interval path/grid')
        spline = path.cspl
        knots = spline.x
        spans = np.searchsorted(knots, (grid[:-1] + grid[1:]) * .5, side='right') - 1
        spans = np.clip(spans, 0, len(knots) - 2)
        if (np.any(grid[:-1] < knots[spans] - 1e-13)
                or np.any(grid[1:] > knots[spans + 1] + 1e-13)):
            raise ValueError('Acceleration grid must include every cubic spline knot')
        cubic, quadratic, linear, _ = spline.c[:, spans]
        offset = (grid[:-1] - knots[spans])[:, None]
        width = np.diff(grid)[:, None]
        first = (3. * cubic * offset + 2. * quadratic) * offset + linear
        second = 6. * cubic * offset + 2. * quadratic
        third = 6. * cubic
        # qdd(s) = (q'(s) + 2*(s-si)*q''(s))*u + q''(s)*x_i.
        # Its three Bernstein coefficients bound every interior acceleration,
        # not just the endpoints used by ordinary interpolation constraints.
        a = np.stack([first, first + 1.5 * width * second,
                      first + 3. * width * second + 2.5 * width**2 * third], axis=1)
        b = np.stack([second, second + .5 * width * third,
                      second + width * third], axis=1)
        a = a.reshape(len(grid) - 1, -1)
        b = b.reshape(len(grid) - 1, -1)
        endpoint_first = np.tile(np.asarray(path(grid[-1], 1)), 3)
        endpoint_second = np.tile(np.asarray(path(np.nextafter(grid[-1], grid[0]), 2)), 3)
        a = np.vstack([a, endpoint_first])
        b = np.vstack([b, endpoint_second])
        identity = np.eye(3 * self.dof)
        return (a, b, np.zeros_like(a), np.vstack([identity, -identity]),
                np.tile(self.limits, 6), None, None)


def validate_path_intervals(path, grid, speeds, dynamics, samples_per_interval=9):
    """Check both acceleration sides of every switch, including short intervals."""
    return _validate_path_fractions(path, grid, speeds, dynamics,
                                    np.linspace(0., 1., samples_per_interval))


def _validate_path_fractions(path, grid, speeds, dynamics, fractions):
    delta = np.diff(grid)
    acceleration = np.diff(speeds**2) / (2 * delta)
    ss = grid[:-1, None] + delta[:, None] * fractions
    # PCHIP is C1, not C2. The left interval must use its own curvature at a
    # knot; the next interval's first sample checks the right-hand acceleration.
    if fractions[-1] == 1.:
        ss[:, -1] = np.nextafter(grid[1:], grid[:-1])
    squared_speed = (speeds[:-1, None]**2
                     + 2 * acceleration[:, None] * delta[:, None] * fractions)
    velocity = np.sqrt(np.maximum(squared_speed, 0.)).reshape(-1)
    positions = path(ss.ravel())
    tangent = path(ss.ravel(), 1)
    velocities = tangent * velocity[:, None]
    accelerations = (path(ss.ravel(), 2) * velocity[:, None]**2
                     + tangent * np.repeat(acceleration, len(fractions))[:, None])
    batch = getattr(dynamics, 'inverse_dynamics_batch', None)
    torques = (batch(positions, velocities, accelerations) if batch is not None else
               np.asarray([dynamics.inverse_dynamics(q, v, a)
                           for q, v, a in zip(positions, velocities, accelerations)]))
    if not all(np.isfinite(x).all() for x in (positions, velocities, accelerations, torques)):
        raise RuntimeError('Nonfinite dynamics samples; do not execute')
    torque_ratio = np.max(np.abs(torques) / dynamics.effort, axis=1)
    speed_ratio = np.max(np.abs(velocities) / dynamics.speed, axis=1)
    lower, upper = dynamics.model.lowerPositionLimit, dynamics.model.upperPositionLimit
    if np.any(positions < lower - 1e-8) or np.any(positions > upper + 1e-8):
        raise RuntimeError('Spline leaves joint limits; replan geometry')
    ratios = np.maximum(torque_ratio, speed_ratio)
    if dynamics.acceleration_limits is not None:
        ratios = np.maximum(ratios, np.max(np.abs(accelerations) / dynamics.acceleration_limits, axis=1))
    wrench_checks = {}
    if dynamics.payload is not None and dynamics.wrench_limits is not None:
        wrench = np.asarray([dynamics.payload_wrench(q, v, a)
                             for q, v, a in zip(positions, velocities, accelerations)])
        if not np.isfinite(wrench).all():
            raise RuntimeError('Nonfinite attachment wrench; do not execute')
        wrench_ratio = np.max(np.abs(wrench) / dynamics.wrench_limits, axis=1)
        ratios = np.maximum(ratios, wrench_ratio)
        wrench_checks['maximum_attachment_utilization'] = float(wrench_ratio.max())
    violations = ratios.reshape(ss.shape) > 1.001
    if dynamics.acceleration_limits is not None:
        acceleration_ratio = np.max(np.abs(accelerations) / dynamics.acceleration_limits, axis=1)
        violations |= acceleration_ratio.reshape(ss.shape) > 1.0000001
    return dict(
        **wrench_checks,
        maximum_torque_utilization=float(torque_ratio.max()),
        maximum_speed_utilization=float(speed_ratio.max()),
        max_joint_acceleration_rad_s2=np.max(np.abs(accelerations), axis=0).tolist(),
        validation_samples=int(len(positions)),
    ), np.flatnonzero(violations.any(axis=1))


def validate_nested_path_intervals(path, grid, speeds, dynamics):
    """Preserve the 9-then-33 policy while evaluating shared samples only once."""
    coarse, bad = validate_path_intervals(path, grid, speeds, dynamics)
    if len(bad):
        return coarse, bad
    fractions = np.linspace(0., 1., 33)[np.arange(33) % 4 != 0]
    extra, bad = _validate_path_fractions(path, grid, speeds, dynamics, fractions)
    checks = dict(coarse)
    for key in ('maximum_torque_utilization', 'maximum_speed_utilization', 'maximum_attachment_utilization'):
        if key in checks:
            checks[key] = max(checks[key], extra[key])
    checks['max_joint_acceleration_rad_s2'] = np.maximum(
        coarse['max_joint_acceleration_rad_s2'], extra['max_joint_acceleration_rad_s2']).tolist()
    checks['validation_samples'] += extra['validation_samples']
    return checks, bad


def _distinct_grid(values, mandatory=()):
    grid = np.unique(values)
    knots = np.unique(mandatory)
    if len(knots):
        # Optional solver samples must never displace a source spline knot.
        locations = np.searchsorted(knots, grid)
        left = knots[np.maximum(locations - 1, 0)]
        right = knots[np.minimum(locations, len(knots) - 1)]
        grid = grid[np.minimum(np.abs(grid - left), np.abs(grid - right)) > 1e-10]
        if len(grid):
            grid = grid[np.r_[True, np.diff(grid) > 1e-10]]
        return np.unique(np.r_[grid, knots])
    keep = np.r_[True, np.diff(grid) > 1e-10]
    result = grid[keep]
    result[-1] = grid[-1]
    return result


def _remove_collinear_waypoints(q, tolerance=1e-7):
    """Remove redundant float32 waypoints without changing path shape."""
    keep = {0, len(q) - 1}
    pending = [(0, len(q) - 1)]
    while pending:
        first, last = pending.pop()
        if last <= first + 1:
            continue
        delta = q[last] - q[first]
        length_squared = float(delta @ delta)
        points = q[first + 1:last]
        weights = np.clip((points - q[first]) @ delta / max(length_squared, 1e-30), 0., 1.)
        distance = np.linalg.norm(points - q[first] - weights[:, None] * delta, axis=1)
        offset = int(np.argmax(distance))
        if distance[offset] > tolerance:
            middle = first + 1 + offset
            keep.add(middle)
            pending.extend(((first, middle), (middle, last)))
    return q[sorted(keep)]


def retime(positions, dynamics, maximum_gridpoints=8193, start_path_speed=0., end_path_speed=0.,
           export_wrench_diagnostics=True, export_trajectory_samples=True,
           validate_intervals=True):
    """Use inverse dynamics, not fixed acceleration constants or ramp fractions."""
    q = np.asarray(positions, dtype=float)
    if q.ndim != 2 or q.shape[1] != dynamics.model.nq or not np.isfinite(q).all():
        raise ValueError('Invalid joint path')
    # Collinear vertices still constrain a component-wise PCHIP fit. Dropping
    # them can bow an otherwise straight approach far outside the checked path.
    interpolation = dynamics.parameters.get('path_interpolation', 'pchip')
    arc, q, spline = source_cubic_path(q, interpolation)
    source_arc, source_coefficients = arc.copy(), spline.c.copy()
    span = float(np.max(np.ptp(q, axis=0)))
    path_scale = min(1., max(span, 1e-5))
    # Solver coordinates affect LP conditioning, not the executed source cubic.
    def path_in_coordinates(scale):
        from scipy.interpolate import PPoly
        scaled_knots = source_arc * scale
        path = ta.SplineInterpolator(scaled_knots, q)
        path.cspl = PPoly(source_coefficients / scale**np.arange(3, -1, -1)[:, None, None], scaled_knots)
        path.cspld = path.cspl.derivative()
        path.cspldd = path.cspld.derivative()
        return path
    path = path_in_coordinates(path_scale)
    arc = source_arc * path_scale
    velocity_constraint = constraint.JointVelocityConstraint(dynamics.speed)
    torque_constraint = BatchedJointTorqueConstraint(dynamics)
    constraints = [velocity_constraint, torque_constraint]
    if dynamics.acceleration_limits is not None:
        constraints.append(CubicIntervalAccelerationConstraint(
            dynamics.acceleration_limits * (1.0 - 1e-3)))
    if dynamics.payload is not None and dynamics.wrench_limits is not None:
        constraints.append(constraint.JointTorqueConstraint(
            lambda q, v, a: dynamics.payload_wrench(q, v, a) / dynamics.wrench_limits,
            np.column_stack([-np.ones(6), np.ones(6)]),
            np.zeros(6), discretization_scheme=constraint.DiscretizationType.Interpolation,
        ))
    started = time.perf_counter()
    boundary = np.asarray([start_path_speed, end_path_speed], dtype=float) * path_scale
    if not np.isfinite(boundary).all() or np.any(boundary < 0):
        raise ValueError('Boundary path speeds must be finite and nonnegative')
    # Source spline knots can be much closer together than a uniform grid.
    # Include them so TOPPRA cannot skip a short, high-curvature transition.
    grid = _distinct_grid(np.linspace(0., path_scale, 257), mandatory=arc)
    iterations = 0
    solver_grid_retries = 0
    initial_path_scale = path_scale
    alternate_coordinates = iter((path_scale * .5, path_scale * 2.))
    solver_coordinate_retries = 0
    coordinate_failures = []
    # Tiny intervals eventually make midpoint inserts collapse under _distinct_grid's
    # knot-proximity filter. Treat non-growth as failure; never spin forever at ~500 pts.
    maximum_refinement_iterations = max(32, min(512, maximum_gridpoints))
    while len(grid) <= maximum_gridpoints and iterations < maximum_refinement_iterations:
        iterations += 1
        solver = algo.TOPPRA(constraints, path,
                             gridpoints=grid, solver_wrapper='seidel',
                             parametrizer='ParametrizeConstAccel')
        trajectory = solver.compute_trajectory(*boundary)
        if trajectory is None:
            # A recorded feasible path is singular at scale1, but solves at
            # scale0.5 with identical spline coefficients and physical limits.
            # Try bounded equivalent coordinates before expensive densification.
            coordinate_failures.append(dict(scale=path_scale, gridpoints=len(grid),
                status=str(solver.problem_data.return_code)))
            next_scale = next(alternate_coordinates, None)
            if next_scale is not None:
                ratio = next_scale / path_scale
                grid, boundary = grid * ratio, boundary * ratio
                path_scale = next_scale
                path = path_in_coordinates(path_scale)
                grid = _distinct_grid(grid, mandatory=path.cspl.x)
                solver_coordinate_retries += 1
                continue
            if path_scale != initial_path_scale:
                ratio = initial_path_scale / path_scale
                grid, boundary = grid * ratio, boundary * ratio
                path_scale = initial_path_scale
                path = path_in_coordinates(path_scale)
                grid = _distinct_grid(grid, mandatory=path.cspl.x)
            # Seidel can report an uncontrollable set for a numerically singular
            # discretization. Retry with a finer grid, never relaxed limits.
            if solver_grid_retries < 3 and 2 * len(grid) - 1 <= maximum_gridpoints:
                solver_grid_retries += 1
                grid = _distinct_grid(np.r_[grid, (grid[:-1] + grid[1:]) * .5],
                                      mandatory=path.cspl.x)
                continue
            raise DynamicsRetimingError(f'No torque-feasible trajectory with requested endpoint speeds: '
                               f'iteration={iterations}, gridpoints={len(grid)}, '
                               f'status={solver.problem_data.return_code}')
        if validate_intervals:
            checks, bad = validate_nested_path_intervals(path, grid, solver.problem_data.sd_vec, dynamics)
        else:
            checks, bad = {
                'maximum_torque_utilization': None,
                'maximum_speed_utilization': None,
                'max_joint_acceleration_rad_s2': None,
                'validation_samples': 0,
            }, np.empty(0, dtype=int)
        if not len(bad):
            retiming_wall = time.perf_counter() - started
            path_speeds = solver.problem_data.sd_vec
            grid_times = np.r_[0., np.cumsum(2*np.diff(grid)/(path_speeds[:-1]+path_speeds[1:]))]
            ts = np.linspace(0., trajectory.duration, 2001) if export_trajectory_samples else np.empty(0)
            pos = trajectory(ts) if len(ts) else np.empty((0, dynamics.model.nq))
            vel = trajectory(ts, 1) if len(ts) else np.empty_like(pos)
            acc = trajectory(ts, 2) if len(ts) else np.empty_like(pos)
            torques = (dynamics.inverse_dynamics_batch(pos, vel, acc)
                       if len(ts) else np.empty_like(pos))
            wrenches = (np.asarray([dynamics.payload_wrench(a, b, c)
                                    for a, b, c in zip(pos, vel, acc)])
                        if len(ts) and (export_wrench_diagnostics or dynamics.wrench_limits is not None)
                        else np.empty((0, 6)))
            output_ratio = (max(float(np.max(np.abs(torques) / dynamics.effort)),
                                float(np.max(np.abs(vel) / dynamics.speed)))
                            if len(ts) else 0.)
            if len(ts) and dynamics.acceleration_limits is not None:
                output_ratio = max(output_ratio, float(np.max(np.abs(acc) / dynamics.acceleration_limits)))
            if len(ts) and dynamics.payload is not None and dynamics.wrench_limits is not None:
                output_ratio = max(output_ratio, float(np.max(np.abs(wrenches) / dynamics.wrench_limits)))
            if len(ts) and (not np.isfinite(output_ratio) or output_ratio > 1.001):
                if not np.isfinite(output_ratio):
                    raise RuntimeError('Nonfinite output validation; do not execute')
                ratios = np.maximum(np.max(np.abs(torques)/dynamics.effort, axis=1),
                                    np.max(np.abs(vel)/dynamics.speed, axis=1))
                if dynamics.acceleration_limits is not None:
                    ratios = np.maximum(ratios, np.max(np.abs(acc) / dynamics.acceleration_limits, axis=1))
                if dynamics.payload is not None and dynamics.wrench_limits is not None:
                    ratios = np.maximum(ratios, np.max(np.abs(wrenches)/dynamics.wrench_limits, axis=1))
                bad = np.unique(np.clip(np.searchsorted(grid_times, ts[ratios > 1.001], side='right')-1,
                                        0, len(grid)-2))
                additions = grid[bad, None] + np.diff(grid)[bad, None]*np.array([.25, .5, .75])
                next_grid = _distinct_grid(np.r_[grid, additions.ravel()], mandatory=path.cspl.x)
                if len(next_grid) <= len(grid):
                    raise DynamicsRetimingError(
                        'Time-sampled validation cannot refine further; do not execute')
                grid = next_grid
                continue
            values = dict(path_knots=source_arc, path_positions=q,
                          path_spline_coefficients=source_coefficients,
                          timing_grid=grid / path_scale,
                          timing_speeds=path_speeds / path_scale, timing_times=grid_times)
            if export_trajectory_samples:
                values.update(times=ts, positions=pos, velocities=vel,
                              accelerations=acc, torques=torques,
                              attachment_wrenches=wrenches)
            endpoint_velocity = np.max(np.abs(path(np.asarray([0., path_scale]), 1)
                                                  * boundary[:, None]), axis=1)
            return values, dict(
                duration_s=float(trajectory.duration), gridpoints=len(grid),
                solve_and_validation_wall_s=time.perf_counter()-started,
                retiming_and_interval_validation_wall_s=retiming_wall,
                output_sampling_wall_s=time.perf_counter()-started-retiming_wall,
                **checks,
                refinement_iterations=iterations,
                solver_grid_retries=solver_grid_retries,
                solver_coordinate_retries=solver_coordinate_retries,
                solver_coordinate_failures=coordinate_failures,
                endpoint_speed_rad_s=endpoint_velocity.tolist(),
                boundary_path_speeds=(boundary / path_scale).tolist(),
                solver_path_coordinate_scale=path_scale,
                validation_relative_tolerance=.001,
                interval_resampling_enabled=bool(validate_intervals),
                inverse_dynamics_validation_backend=getattr(
                    dynamics, 'inverse_dynamics_batch_backend', 'python_scalar'),
                acceleration_constraint=(None if dynamics.acceleration_limits is None
                                         else 'cubic_interval_bernstein'),
                path_waypoint_count=len(q),
                source_waypoint_policy='coalesce_float32_ulp_jitter_preserve_source_endpoints',
                path_interpolation=interpolation,
                collision_revalidation_required=True,
                execution_validated=False,
                attachment_limits_checked=dynamics.wrench_limits is not None and dynamics.payload is not None,
                hardware_parameters_verified=False,
                joint_speed_limits_rad_s=dynamics.speed.tolist(),
                joint_effort_limits_nm=dynamics.effort.tolist(),
                joint_acceleration_limits_rad_s2=(None if dynamics.acceleration_limits is None else dynamics.acceleration_limits.tolist()),
                robot_gravity_enabled=dynamics.robot_gravity_enabled,
                max_sampled_attachment_wrench=np.max(np.abs(wrenches), axis=0).tolist() if len(wrenches) else None,
            )
        refined = (grid[bad, None] + np.diff(grid)[bad, None] * np.array([.25, .5, .75]))
        next_grid = _distinct_grid(np.r_[grid, refined.ravel()], mandatory=path.cspl.x)
        if len(next_grid) <= len(grid):
            raise DynamicsRetimingError(
                f'Interval validation cannot refine further (gridpoints={len(grid)}, '
                f'bad_intervals={int(len(bad))}); do not execute')
        grid = next_grid
    raise DynamicsRetimingError(
        f'Interval validation did not converge within {maximum_gridpoints} gridpoints '
        f'after {iterations} refinements; do not execute')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, required=True)
    parser.add_argument('--parameters', type=Path, required=True)
    parser.add_argument('--trajectory', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    parameters = json.loads(args.parameters.read_text())
    dynamics = RobotDynamics(args.urdf, parameters)
    with np.load(args.trajectory) as source:
        if list(source['joint_names']) != dynamics.names:
            raise ValueError('Trajectory joint names differ from the dynamics model')
        values, report = retime(source['positions'], dynamics)
        report['source_duration_s'] = float(source['waypoint_times_s'][-1])
    report['parameters'] = parameters
    report['urdf'] = str(args.urdf.resolve())
    report['source_trajectory'] = str(args.trajectory.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_dir/'dynamic_trajectory.npz', **values)
    (args.out_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
