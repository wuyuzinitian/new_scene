"""Replay TOPPRA timing on the source cuRobo polyline."""
import json
import copy
import hashlib
import os
from pathlib import Path
import select
import subprocess
import sys

import numpy as np


class DynamicsRetimingError(RuntimeError):
    """No certified timing was returned; the source curve must not execute."""


def dynamics_model_signature():
    from .grasp_asset import URDF
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for name in (str(URDF.relative_to(root)),
                 'isaaclab_pipeline/grasp_asset.py',
                 'isaaclab_pipeline/dynamic_retiming.py',
                 'isaaclab_pipeline/dynamics_client.py',
                 'isaaclab_pipeline/dynamics_worker.py'):
        digest.update(name.encode('ascii'))
        digest.update((root/name).read_bytes())
    from .native_rnea import native_rnea_files
    for path in [root / 'isaaclab_pipeline/native_rnea.py', *native_rnea_files()]:
        digest.update(str(path.relative_to(root)).encode('ascii'))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def dynamics_request_key(positions, joint_names, parameters, model_signature=None):
    q = np.ascontiguousarray(positions, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != len(joint_names) or not np.isfinite(q).all():
        raise ValueError('Invalid prepared dynamics geometry')
    header = dict(shape=list(q.shape), joint_names=list(joint_names), parameters=parameters,
                  model_signature=model_signature or dynamics_model_signature())
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, allow_nan=False,
                                     separators=(',', ':')).encode('ascii'))
    digest.update(q.tobytes())
    return digest.hexdigest()


def prepare_dynamics_result(positions, joint_names, parameters, curve, report,
                            wall_s, model_signature=None):
    q = np.asarray(positions, dtype=float)
    distinct = distinct_source_positions(q)
    if not np.array_equal(distinct, curve.positions):
        raise ValueError('Prepared dynamics curve does not match source vertices')
    return dict(request_key=dynamics_request_key(positions, joint_names, parameters, model_signature),
                values={key: value.copy() for key, value in curve.values.items()},
                report=copy.deepcopy(report), wall_s=float(wall_s))


def reuse_prepared_dynamics(prepared, positions, joint_names, parameters, model_signature=None):
    if not prepared or prepared['request_key'] != dynamics_request_key(
            positions, joint_names, parameters, model_signature):
        return None
    report = copy.deepcopy(prepared['report'])
    report.update(prepared_dynamics_reused=True,
                  background_parameterization_wall_s=prepared['wall_s'])
    # Timing reuse is deliberately not a collision certificate.
    return DynamicsCurve({key: value.copy() for key, value in prepared['values'].items()}), report


def first_feasible_dynamics_time(curve, duration, dt, progress_scale, previous_velocity,
                                 acceleration_limits):
    """Try a bounded positive first interval before falling back to the old hold."""
    previous = np.asarray(previous_velocity, dtype=float)
    limits = np.asarray(acceleration_limits, dtype=float)
    if (not np.isfinite([duration, dt, progress_scale]).all() or duration <= 0. or dt <= 0.
            or not 0. <= progress_scale <= 1. or previous.ndim != 1
            or limits.shape != previous.shape or not len(previous)
            or not np.isfinite(previous).all() or not np.isfinite(limits).all()
            or np.any(limits <= 0.)):
        raise ValueError('Invalid first dynamics interval or acceleration envelope')
    upper = min(float(duration), float(dt)*float(progress_scale))
    if upper == 0.:
        return 0.
    envelope = limits*dt + 1e-12

    def admissible(velocity):
        values = np.asarray(velocity, dtype=float)
        if values.shape != previous.shape or not np.isfinite(values).all():
            raise ValueError('Invalid first dynamics velocity sample')
        return bool(np.all(np.abs(values*progress_scale-previous) <= envelope))

    if admissible(curve.sample(upper)[1]):
        return upper
    # No monotonic-velocity assumption: all joints must admit the SAME time.
    # Keep the complete physical dt; only the first reference-time advance varies.
    times = upper*(np.arange(1, 33, dtype=float)/33.)
    batch = getattr(curve, 'sample_many', None)
    velocities = (np.asarray(batch(times)[1], dtype=float) if callable(batch) else
                  np.asarray([curve.sample(t)[1] for t in times], dtype=float))
    if velocities.shape != (len(times), len(previous)) or not np.isfinite(velocities).all():
        raise ValueError('Invalid first dynamics velocity batch')
    clear = np.all(np.abs(velocities*progress_scale-previous) <= envelope, axis=1)
    feasible = np.flatnonzero(clear)
    if len(feasible):
        selected = float(times[feasible[-1]])
        # The scalar sampler issues commands; a batch result alone is not authority.
        if admissible(curve.sample(selected)[1]):
            return selected
    return 0.


def cubic_collision_samples(knots, positions, coefficients, maximum_joint_step_rad=.025):
    if not np.isfinite(maximum_joint_step_rad) or maximum_joint_step_rad <= 0.:
        raise ValueError('Collision sampling step must be finite and positive')
    positions = np.asarray(positions)
    widths = np.diff(knots)
    if not len(widths):
        return positions[-1:].copy()
    if coefficients is None:
        controls = np.stack([positions[:-1], positions[1:]], axis=1)
    else:
        a, b, c, d = coefficients
        w = widths[:, None]
        controls = np.stack([d, d + c*w/3.,
            d + 2*c*w/3. + b*w**2/3., positions[1:]], axis=1)
    bound = (controls.shape[1]-1) * np.max(np.abs(np.diff(controls, axis=1)), axis=(1, 2))
    required = np.ceil(bound/maximum_joint_step_rad)
    if not np.isfinite(required).all() or np.any(required >= np.iinfo(np.intp).max):
        raise ValueError('Collision sample count is not representable')
    counts = np.maximum(2, required.astype(np.intp))
    segments = np.repeat(np.arange(len(widths)), counts)
    offsets = np.r_[0, np.cumsum(counts)]
    local = np.arange(offsets[-1])-np.repeat(offsets[:-1], counts)
    # Match linspace's multiply-by-step rounding, not integer division.
    phase = (local*(1./counts[segments]))[:, None]
    if coefficients is None:
        rows = (1-phase)*controls[segments, 0] + phase*controls[segments, 1]
    else:
        a, b, c, d = coefficients[:, segments]
        s = phase*widths[segments, None]
        rows = ((a*s+b)*s+c)*s+d
    return np.vstack([rows, positions[-1:]])


def distinct_source_positions(positions):
    """Coalesce float32 solver jitter without accumulating a spatial drift."""
    q = np.atleast_2d(np.asarray(positions, dtype=float))
    if not np.isfinite(q).all() or not len(q):
        raise ValueError('Source positions must contain finite states')
    retained = [0]
    for index in range(1, len(q)):
        anchor = q[retained[-1]]
        resolution = np.spacing(np.maximum(abs(anchor), abs(q[index])).astype(np.float32)).astype(float)
        near = np.all(abs(q[index] - anchor) <= resolution)
        if not near and np.linalg.norm(q[index] - anchor) > 1e-9:
            retained.append(index)
    # A model-predicted contact/release endpoint must remain exact.
    if len(retained) > 1 and retained[-1] != len(q) - 1:
        retained[-1] = len(q) - 1
    return q[retained]


def source_cubic_path(positions, interpolation='pchip'):
    """One source-vertex fit for collision preflight and dynamics execution."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    q = np.atleast_2d(np.asarray(positions, dtype=float))
    if not np.isfinite(q).all():
        raise ValueError('Cubic collision path must contain finite motion')
    q = distinct_source_positions(q)
    if len(q) < 2 or not np.isfinite(q).all():
        raise ValueError('Cubic collision path must contain finite motion')
    knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    knots /= knots[-1]
    if interpolation == 'pchip':
        spline = PchipInterpolator(knots, q, axis=0)
    elif interpolation == 'natural':
        spline = CubicSpline(knots, q, axis=0, bc_type='natural')
    else:
        raise ValueError(f'Unknown dynamics path interpolation: {interpolation}')
    return knots, q, spline


def source_cubic_collision_samples(positions, maximum_joint_step_rad=.025, interpolation='pchip'):
    knots, q, spline = source_cubic_path(positions, interpolation)
    return cubic_collision_samples(knots, q, spline.c, maximum_joint_step_rad)


def source_cubic_joint_limit_check(positions, joint_names, limits, interpolation='natural'):
    """Analytic position extrema of the executed cubic; no dense GPU rollout."""
    q = np.asarray(positions, dtype=float)
    bounds = np.asarray([limits[name] for name in joint_names], dtype=float)
    if (q.ndim != 2 or not len(q) or q.shape[1] != len(joint_names)
            or bounds.shape != (q.shape[1], 2) or not np.isfinite(q).all()
            or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError('Invalid source curve or joint limits')
    low, high = q.min(axis=0), q.max(axis=0)
    if np.any(np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-9):
        knots, _, spline = source_cubic_path(q, interpolation)
        cubic, quadratic, linear, constant = spline.c
        a, b, c = 3.*cubic, 2.*quadratic, linear
        width = np.diff(knots)[:, None]
        discriminant = b*b-4.*a*c
        # Stable quadratic roots also cover linear derivatives and flat spans.
        with np.errstate(divide='ignore', invalid='ignore'):
            root_term = -.5*(b + np.copysign(np.sqrt(np.maximum(discriminant, 0.)), b))
            first = np.where(a != 0., root_term/a, -c/b)
            second = c/root_term
        for root in (first, second):
            interior = (np.isfinite(root) & (root > 0.) & (root < width)
                        & ((a == 0.) | (discriminant >= 0.)))
            offset = np.where(interior, root, 0.)
            values = ((cubic*offset+quadratic)*offset+linear)*offset+constant
            low = np.minimum(low, np.min(np.where(interior, values, np.inf), axis=0))
            high = np.maximum(high, np.max(np.where(interior, values, -np.inf), axis=0))
    margins = np.minimum(low-bounds[:, 0], bounds[:, 1]-high)
    worst = int(np.argmin(margins))
    passed = bool(margins[worst] >= -1e-8)
    return {'passed': passed, 'geometry': 'analytic_source_cubic_extrema',
            'minimum_margin_rad': float(margins[worst]), 'worst_joint': joint_names[worst],
            'maximum_violation_rad': max(0., -float(margins[worst])),
            'reason': None if passed else 'source_cubic_joint_limit_violation'}


class DynamicsCurve:
    def __init__(self, values):
        self.values = {k: np.asarray(v) for k, v in values.items()}
        self.grid = self.values['timing_grid']
        self.times = self.values['timing_times']
        self.speeds = self.values['timing_speeds']
        self.acceleration = np.diff(self.speeds**2)/(2*np.diff(self.grid))
        self.knots = self.values['path_knots']
        self.positions = self.values['path_positions']
        self.spline_coefficients = self.values.get('path_spline_coefficients')
        self.segment_tangents = np.diff(self.positions, axis=0) / np.diff(self.knots)[:, None]

    def collision_samples(self, maximum_joint_step_rad=.025):
        # Derivative control points resolve interior bends, not just endpoints.
        return cubic_collision_samples(self.knots, self.positions,
                                       self.spline_coefficients, maximum_joint_step_rad)

    def sample(self, elapsed):
        t = np.clip(elapsed, 0., self.times[-1])
        i = int(np.clip(np.searchsorted(self.times, t, side='right')-1, 0, len(self.grid)-2))
        dt = t-self.times[i]
        speed = max(0., self.speeds[i]+self.acceleration[i]*dt)
        s = np.clip(self.grid[i]+self.speeds[i]*dt+.5*self.acceleration[i]*dt**2, 0., 1.)
        segment = int(np.clip(np.searchsorted(self.knots, s, side='right')-1,
                              0, len(self.knots)-2))
        if self.spline_coefficients is not None:
            offset = s - self.knots[segment]
            a, b, c, d = self.spline_coefficients[:, segment]
            return ((a * offset + b) * offset + c) * offset + d, ((3 * a * offset + 2 * b) * offset + c) * speed, 1.
        blend = (s-self.knots[segment])/(self.knots[segment+1]-self.knots[segment])
        position = ((1.-blend)*self.positions[segment] + blend*self.positions[segment+1])
        return position, self.segment_tangents[segment]*speed, 1.

    def sample_many(self, elapsed):
        """Batch metadata samples; live playback still uses the scalar sampler."""
        t = np.asarray(elapsed, dtype=float)
        if t.ndim != 1 or not np.isfinite(t).all():
            raise ValueError('Batch sample times must be a finite one-dimensional array')
        t = np.clip(t, 0., self.times[-1])
        i = np.clip(np.searchsorted(self.times, t, side='right')-1, 0, len(self.grid)-2)
        dt = t-self.times[i]
        speed = np.maximum(0., self.speeds[i]+self.acceleration[i]*dt)
        s = np.clip(self.grid[i]+self.speeds[i]*dt+.5*self.acceleration[i]*dt**2, 0., 1.)
        segment = np.clip(np.searchsorted(self.knots, s, side='right')-1, 0, len(self.knots)-2)
        if self.spline_coefficients is not None:
            offset = (s-self.knots[segment])[:, None]
            a, b, c, d = self.spline_coefficients[:, segment]
            position = ((a*offset+b)*offset+c)*offset+d
            velocity = ((3*a*offset+2*b)*offset+c)*speed[:, None]
        else:
            blend = ((s-self.knots[segment])/(self.knots[segment+1]-self.knots[segment]))[:, None]
            position = (1.-blend)*self.positions[segment]+blend*self.positions[segment+1]
            velocity = self.segment_tangents[segment]*speed[:, None]
        return position, velocity, np.ones(len(t))

    def waypoint_times(self, positions):
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
        arc /= arc[-1]
        indices = np.clip(np.searchsorted(self.grid, arc, side='right')-1, 0, len(self.grid)-2)
        ds = arc-self.grid[indices]
        end_speed = np.sqrt(np.maximum(0., self.speeds[indices]**2+2*self.acceleration[indices]*ds))
        delta = np.divide(2*ds, self.speeds[indices]+end_speed,
                          out=np.zeros_like(ds), where=self.speeds[indices]+end_speed > 1e-12)
        return self.times[indices]+delta

class DynamicsClient:
    def __init__(self):
        self.model_signature = dynamics_model_signature()
        local_default = Path("/data1/conda_envs/piper_dynamics_py311/bin/python")
        self._python = os.environ.get(
            "PIPER_DYNAMICS_PYTHON",
            str(local_default if local_default.is_file() else Path(sys.executable)),
        )
        self._cwd = Path(__file__).resolve().parents[1]
        timeout = float(os.environ.get('PIPER_DYNAMICS_REQUEST_TIMEOUT_S', '60'))
        if not np.isfinite(timeout) or timeout <= 0.:
            raise ValueError('PIPER_DYNAMICS_REQUEST_TIMEOUT_S must be a positive finite timeout')
        self.request_timeout_s = timeout
        self.process = None
        self._start_worker()

    def _start_worker(self):
        self.process = subprocess.Popen(
            [self._python, '-m', 'isaaclab_pipeline.dynamics_worker'],
            cwd=self._cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )

    def _worker_alive(self):
        process = self.process
        if process is None:
            return False
        poll = getattr(process, 'poll', None)
        if callable(poll) and poll() is not None:
            return False
        stdin = getattr(process, 'stdin', None)
        stdout = getattr(process, 'stdout', None)
        if stdin is None or stdout is None:
            return False
        if getattr(stdin, 'closed', False) or getattr(stdout, 'closed', False):
            return False
        return True

    def _ensure_worker(self):
        if self._worker_alive():
            return
        self.close()
        self._start_worker()

    def _kill_worker(self):
        """Hard-stop a hung worker so the next request can respawn cleanly."""
        process = self.process
        if process is None:
            return
        try:
            poll = getattr(process, 'poll', None)
            if callable(poll) and poll() is None and hasattr(process, 'kill'):
                process.kill()
                wait = getattr(process, 'wait', None)
                if callable(wait):
                    try:
                        wait(timeout=5.)
                    except TypeError:
                        wait()
                    except subprocess.TimeoutExpired:
                        wait()
        finally:
            for stream in (getattr(process, 'stdin', None), getattr(process, 'stdout', None)):
                if stream is not None and not getattr(stream, 'closed', False):
                    try:
                        stream.close()
                    except BrokenPipeError:
                        pass
            self.process = None

    def _request(self, positions, joint_names, parameters, operation):
        if dynamics_model_signature() != self.model_signature:
            raise RuntimeError('Dynamics model/source changed; restart the worker before execution')
        request = dict(positions=np.asarray(positions).tolist(), joint_names=list(joint_names),
                       parameters=parameters, operation=operation)
        self.last_failed_request = None
        payload = json.dumps(request) + '\n'
        timeout = float(getattr(self, 'request_timeout_s', 60.))
        last_transport_error = None
        for attempt in range(2):
            self._ensure_worker()
            try:
                self.process.stdin.write(payload)
                self.process.stdin.flush()
            except (BrokenPipeError, ValueError) as exc:
                last_transport_error = exc
                self._kill_worker()
                continue
            if not select.select([self.process.stdout], [], [], timeout)[0]:
                self._kill_worker()
                raise RuntimeError('Dynamics worker timed out; no old-timing fallback')
            line = self.process.stdout.readline()
            if not line:
                self._kill_worker()
                if attempt == 0:
                    last_transport_error = RuntimeError('Dynamics worker exited; no old-timing fallback')
                    continue
                raise RuntimeError('Dynamics worker exited; no old-timing fallback')
            response = json.loads(line)
            if not response['ok']:
                self.last_failed_request = dict(request=request, response=response,
                                                model_signature=self.model_signature)
                if response.get('error_kind') == 'retiming_failed':
                    raise DynamicsRetimingError(response['error'])
                raise RuntimeError(response['error'])
            return response
        raise RuntimeError(f'Dynamics worker I/O failed; no old-timing fallback: {last_transport_error}')

    def static_reports(self, positions, joint_names, parameters):
        positions=np.asarray(positions)
        if positions.ndim!=2 or positions.shape[1]!=len(joint_names) or not np.isfinite(positions).all():
            raise ValueError('Invalid static dynamics positions')
        if not len(positions):
            return []
        response=self._request(positions,joint_names,parameters,'static_torque')
        torques=np.asarray(response['static_torques_nm'])
        limits=np.asarray(parameters['effort_limits_nm'])
        if torques.shape!=positions.shape or not np.isfinite(torques).all():
            raise RuntimeError('Invalid static torque response')
        if limits.shape!=(len(joint_names),) or np.any(limits<=0) or not np.isfinite(limits).all():
            raise ValueError('Invalid static effort limits')
        utilization=np.max(abs(torques)/limits,axis=1)
        return [dict(passed=bool(value<=1.+1e-9),maximum_torque_utilization=float(value),
            static_torques_nm=torque.tolist()) for value,torque in zip(utilization,torques)]

    def tool_kinematics(self,positions,joint_names,parameters):
        positions=np.asarray(positions,dtype=float)
        if (positions.ndim!=2 or positions.shape[1]!=len(joint_names) or not 0<len(positions)<=4096
                or not np.isfinite(positions).all()):
            raise ValueError('Tool kinematics requires1..4096 finite arm states')
        response=self._request(positions,joint_names,parameters,'tool_kinematics')
        poses=np.asarray(response['tool_poses_base_m'],dtype=float)
        jacobians=np.asarray(response['jacobians_base'],dtype=float)
        if (poses.shape!=(len(positions),4,4) or jacobians.shape!=(len(positions),6,len(joint_names))
                or not np.isfinite(poses).all() or not np.isfinite(jacobians).all()
                or response.get('frame_name')!=parameters.get('attachment_frame','graspgen_base')
                or response.get('jacobian_reference_frame')!='LOCAL_WORLD_ALIGNED'
                or response.get('twist_order')!='linear_xyz_angular_xyz'):
            raise RuntimeError('Invalid tool kinematics response or frame convention')
        rotations=poses[:,:3,:3]
        if (not np.allclose(poses[:,3,:],[0.,0.,0.,1.],atol=1e-8,rtol=0.)
                or not np.allclose(rotations@rotations.transpose(0,2,1),np.eye(3),atol=1e-6,rtol=0.)
                or not np.allclose(np.linalg.det(rotations),1.,atol=1e-6,rtol=0.)):
            raise RuntimeError('Invalid rigid TCP pose response')
        return dict(tool_poses_base_m=poses,jacobians_base=jacobians,
            frame_name=response['frame_name'],jacobian_reference_frame=response['jacobian_reference_frame'],
            twist_order=response['twist_order'])

    def compute(self, positions, joint_names, parameters):
        response=self._request(positions,joint_names,parameters,'retime')
        report = {**response['report'], 'worker_pid': self.process.pid,
                  'prepared_dynamics_reused': False}
        return DynamicsCurve(response['values']), report

    def close(self):
        process = self.process
        if process is None:
            return
        stdin = getattr(process, 'stdin', None)
        try:
            if stdin is not None and not getattr(stdin, 'closed', False):
                stdin.close()
        except BrokenPipeError:
            # A supervisor may interrupt the worker before buffered stdin flushes.
            pass
        poll = getattr(process, 'poll', None)
        if callable(poll) and poll() is None:
            wait = getattr(process, 'wait', None)
            terminate = getattr(process, 'terminate', None)
            kill = getattr(process, 'kill', None)
            try:
                if callable(wait):
                    wait(timeout=5.)
            except subprocess.TimeoutExpired:
                if callable(terminate):
                    terminate()
                try:
                    if callable(wait):
                        wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    if callable(kill):
                        kill()
                    if callable(wait):
                        wait()
        stdout = getattr(process, 'stdout', None)
        if stdout is not None and not getattr(stdout, 'closed', False):
            stdout.close()
        self.process = None
