"""Bounded, sensor-driven normal compliance for experimental nonprehensile contact."""
import numpy as np


def left_right_finger_forces(forces,body_names):
    expected=('rq_left_inner_finger','rq_right_inner_finger')
    if len(body_names)!=2 or set(body_names)!=set(expected):
        raise ValueError('Force leveling needs exactly the named left and right finger sensors')
    values=np.asarray(forces,dtype=float)
    if values.shape!=(2,3) or not np.isfinite(values).all():
        raise ValueError('Finite two-finger forces required')
    return values[[body_names.index(name) for name in expected]]


class TwoTipContactAcquisition:
    """Hold tangential progress until both sensed tips are stably loaded."""
    def __init__(self,target_force_n=3.,force_aggregation='maximum'):
        if (not np.isfinite(target_force_n) or not 0.<target_force_n<=10. or
                force_aggregation not in ('maximum','mean')):
            raise ValueError('Finite bounded normal target and known aggregation required')
        self.target_force_n=float(target_force_n);self.force_aggregation=force_aggregation
        self.elapsed=0.;self.stable=0.;self.ready=False

    def loads_ready(self,forces):
        values=np.asarray(forces,dtype=float)
        if values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<0.):
            raise ValueError('Contact acquisition requires two finite nonnegative normal loads')
        load=float(values.mean() if self.force_aggregation=='mean' else values.max())
        return bool(values.min()>=.5 and np.ptp(values)<=1. and abs(load-self.target_force_n)<=.75)

    def update(self,forces,dt):
        if not np.isfinite(dt) or not 0.<dt<=.01:raise ValueError('Invalid contact acquisition step')
        loaded=self.loads_ready(forces)
        if self.ready:return None
        self.elapsed+=dt
        self.stable=self.stable+dt if loaded else 0.
        self.ready=self.stable>=.05-1.e-12
        return 'two_tip_contact_acquisition_timeout' if not self.ready and self.elapsed>=4.-1.e-12 else None

    def report(self):
        return dict(ready=self.ready,elapsed_s=self.elapsed,stable_s=self.stable,
            minimum_normal_force_per_tip_n=.5,maximum_force_difference_n=1.,
            target_normal_force_n=self.target_force_n,force_aggregation=self.force_aggregation,
            target_load_settling_band_n=.75,
            required_continuous_s=.05,maximum_acquisition_s=4.,
            scope='Sensor-driven top-drag contact acquisition, NOT opposing grasp or delivery acceptance')


class TwoTipContactRetention:
    def __init__(self):
        self.lost_s=0.;self.last_loads=None;self.both_unloaded=False

    def update(self,forces,dt):
        values=np.asarray(forces,dtype=float)
        if (values.shape!=(2,) or not np.isfinite(values).all() or np.any(values<0.) or
                not np.isfinite(dt) or not 0.<dt<=.01):
            raise ValueError('Contact retention requires two finite normal loads')
        self.last_loads=values.tolist()
        self.both_unloaded=bool(values.max()<.1)
        self.lost_s=self.lost_s+dt if values.min()<.2 else 0.
        return self.both_unloaded or self.lost_s>=.02-1.e-12

    def report(self):
        return dict(lost_s=self.lost_s,last_normal_loads_n=self.last_loads,
            minimum_retained_load_n=.2,maximum_continuous_loss_s=.02,
            both_tips_unloaded=self.both_unloaded,immediate_complete_loss_threshold_n=.1,
            scope='No intentional one-tip tangent dragging after two-tip acquisition')


class StationaryContactReference:
    """A timed hold reference, not a fabricated nonzero motion trajectory."""
    def __init__(self,joints):
        self.joints=np.asarray(joints,dtype=float).copy()
        if self.joints.ndim!=1 or not len(self.joints) or not np.isfinite(self.joints).all():
            raise ValueError('Stationary contact reference requires finite joints')
        self.times=np.asarray([0.,4.])

    def sample(self,time_s):
        return self.joints.copy(),np.zeros_like(self.joints),np.zeros_like(self.joints)

    def collision_samples(self,**kwargs):
        return self.joints[None].copy()


def normal_velocity_budgets(physical_limits,contact_limit):
    """Reserve part of the existing contact budget for measured-force correction."""
    physical=np.asarray(physical_limits,dtype=float)
    if (physical.ndim!=1 or not len(physical) or not np.isfinite(physical).all() or
            np.any(physical<=0.) or not np.isfinite(contact_limit) or contact_limit<=0.):
        raise ValueError('Finite positive physical/contact velocity limits required')
    command=np.minimum(physical,float(contact_limit))
    return command*(2./3.),command


class NormalAdmittance:
    def __init__(self,initial_q,normal,velocity_limits,acceleration_limits,*,force_aggregation='maximum',
            contact_pivot=None,tip_span=None,target_force_n=3.):
        if force_aggregation not in ('maximum','mean'):
            raise ValueError('Normal force aggregation must be maximum or mean')
        self.force_aggregation=force_aggregation
        self.q=np.asarray(initial_q,dtype=float).copy()
        self.normal=np.asarray(normal,dtype=float)
        self.velocity=np.asarray(velocity_limits,dtype=float)
        self.acceleration=np.asarray(acceleration_limits,dtype=float)
        if (self.q.ndim!=1 or self.normal.shape!=(3,) or self.velocity.shape!=self.q.shape
                or self.acceleration.shape!=self.q.shape or not all(np.isfinite(x).all() for x in (
                    self.q,self.normal,self.velocity,self.acceleration))
                or not np.isclose(np.linalg.norm(self.normal),1.)
                or np.any(self.velocity<=0.) or np.any(self.acceleration<=0.)):
            raise ValueError('Normal compliance needs finite states, unit observed normal and explicit positive limits')
        self.v=np.zeros_like(self.q);self.offset=0.;self.filtered_force=None
        if not np.isfinite(target_force_n) or not 0.<target_force_n<=10.:
            raise ValueError('Normal load target must be finite and within the experimental10N per-finger bound')
        self.target_force_n=float(target_force_n);self.gain_m_per_ns=.0005;self.maximum_normal_speed_m_s=.005
        self.minimum_offset_m=-.003;self.maximum_offset_m=.008
        self.contact_pivot=None;self.tilt_axis=None;self.tilt_offset=0.;self.filtered_per_finger=None
        if contact_pivot is not None or tip_span is not None:
            pivot=np.asarray(contact_pivot,dtype=float);span=np.asarray(tip_span,dtype=float)
            if (pivot.shape!=(3,) or span.shape!=(3,) or not np.isfinite([pivot,span]).all() or
                    not .01<=np.linalg.norm(span)<=.15 or np.linalg.norm(pivot)>.4 or
                    abs(span@self.normal)>.1*np.linalg.norm(span)):
                raise ValueError('Leveling requires a finite TCP-relative pivot and left-minus-right tangent span')
            self.contact_pivot=pivot
            self.tilt_axis=np.cross(span,self.normal);self.tilt_axis/=np.linalg.norm(self.tilt_axis)

    def step(self,nominal_q,jacobian,forces_base,dt):
        nominal=np.asarray(nominal_q,dtype=float);jacobian=np.asarray(jacobian,dtype=float)
        forces=np.asarray(forces_base,dtype=float)
        if (nominal.shape!=self.q.shape or jacobian.shape!=(6,len(self.q)) or forces.shape!=(2,3)
                or not np.isfinite(dt) or not 0.<dt<=.01
                or not all(np.isfinite(x).all() for x in (nominal,jacobian,forces))):
            raise ValueError('Invalid observed-force compliance step')
        per_finger=np.abs(forces@self.normal)
        measured=float(np.mean(per_finger) if self.force_aggregation=='mean' else np.max(per_finger))
        self.filtered_force=measured if self.filtered_force is None else (
            self.filtered_force+(1.-np.exp(-dt/.02))*(measured-self.filtered_force))
        self.filtered_per_finger=(per_finger.copy() if self.filtered_per_finger is None else
            self.filtered_per_finger+(1.-np.exp(-dt/.02))*(per_finger-self.filtered_per_finger))
        error=self.filtered_force-self.target_force_n
        error=np.sign(error)*max(0.,abs(error)-.5)
        speed=float(np.clip(self.gain_m_per_ns*error,-self.maximum_normal_speed_m_s,self.maximum_normal_speed_m_s))
        next_offset=self.offset+speed*dt
        report=dict(normal_force_n=measured,filtered_normal_force_n=self.filtered_force,
            per_finger_normal_force_n=per_finger.tolist(),total_normal_force_n=float(per_finger.sum()),
            requested_normal_speed_m_s=speed,normal_offset_m=self.offset,tilt_offset_rad=self.tilt_offset)
        if not self.minimum_offset_m<=next_offset<=self.maximum_offset_m:
            return None,None,{**report,'stop_reason':'normal_offset_guard'}
        system=jacobian@jacobian.T+1e-8*np.eye(6)
        unit_normal=np.r_[self.normal,[0.,0.,0.]]
        normal_direction=jacobian.T@np.linalg.solve(system,unit_normal)
        if np.linalg.norm(jacobian@normal_direction-unit_normal)>.05:
            return None,None,{**report,'stop_reason':'normal_jacobian_guard'}
        tilt=self.tilt_offset;angular=np.zeros(3);translation=self.normal*next_offset
        if self.tilt_axis is not None:
            difference=float(self.filtered_per_finger[0]-self.filtered_per_finger[1])
            difference=np.sign(difference)*max(0.,abs(difference)-.5)
            tilt+=float(np.clip(.004*difference,-.01,.01))*dt
            if abs(tilt)>np.deg2rad(2.):
                return None,None,{**report,'stop_reason':'normal_tilt_offset_guard'}
            angular=self.tilt_axis*tilt
            translation-=np.cross(angular,self.contact_pivot)
        desired_twist=np.r_[translation,angular]
        offset=(normal_direction*next_offset if self.tilt_axis is None else
            jacobian.T@np.linalg.solve(system,desired_twist))
        if np.linalg.norm(jacobian@offset-desired_twist)>.0005:
            return None,None,{**report,'stop_reason':'normal_jacobian_guard'}
        report.update(requested_joint_correction_rad=offset.tolist(),
            maximum_requested_joint_correction_rad=float(np.max(abs(offset))))
        if np.max(abs(offset))>.05:
            return None,None,{**report,'stop_reason':'normal_joint_offset_guard'}
        desired=nominal+offset
        requested_v=(desired-self.q)/dt
        lower=np.maximum(-self.velocity,self.v-self.acceleration*dt)
        upper=np.minimum(self.velocity,self.v+self.acceleration*dt)
        v=np.clip(requested_v,lower,upper);q=self.q+v*dt
        correction=jacobian@(q-nominal)
        pivot_correction=correction[:3].copy()
        if self.contact_pivot is not None:pivot_correction+=np.cross(correction[3:],self.contact_pivot)
        tangent=pivot_correction-self.normal*(pivot_correction@self.normal)
        angular_error=correction[3:]-angular
        report.update(normal_offset_m=float(next_offset),
            command_normal_correction_m=float(pivot_correction@self.normal),tilt_offset_rad=float(tilt),
            tangential_reference_error_m=float(np.linalg.norm(tangent)),
            angular_reference_error_rad=float(np.linalg.norm(angular_error)),
            maximum_command_acceleration_rad_s2=float(np.max(abs((v-self.v)/dt))),
            maximum_command_velocity_rad_s=float(np.max(abs(v))),
            maximum_joint_reference_error_rad=float(np.max(abs(q-desired))))
        if np.linalg.norm(tangent)>.001 or np.linalg.norm(angular_error)>.01:
            return None,None,{**report,'stop_reason':'normal_reference_coupling_guard'}
        self.offset=float(next_offset);self.tilt_offset=float(tilt);self.q=q;self.v=v
        return q.copy(),v.copy(),{**report,'stop_reason':None}

    def settings(self):
        return dict(target_force_per_finger_n=self.target_force_n,gain_m_per_ns=self.gain_m_per_ns,
            force_aggregation=self.force_aggregation,
            total_normal_force_target_n=(2*self.target_force_n if self.force_aggregation=='mean' else None),
            load_scope=('Mean force seeks twice the target total; does not prove balanced two-tip contact' if
                self.force_aggregation=='mean' else 'Maximum finger force seeks the target; legacy aggregation'),
            force_leveling=self.tilt_axis is not None,contact_pivot_robot_m=self.contact_pivot,
            tilt_axis_robot=self.tilt_axis,maximum_intentional_tilt_rad=float(np.deg2rad(2.)),
            maximum_tilt_speed_rad_s=.01,tilt_force_gain_rad_ns=.004,
            reference_error_scope='1mm contact-pivot tangent / .01rad error relative to bounded intentional tilt reference',
            maximum_normal_speed_m_s=self.maximum_normal_speed_m_s,
            minimum_offset_m=self.minimum_offset_m,maximum_offset_m=self.maximum_offset_m,
            maximum_joint_offset_rad=.05,normal_robot=self.normal,
            velocity_limits_rad_s=self.velocity,acceleration_limits_rad_s2=self.acceleration,
            scope='Uncalibrated experimental contact compliance; not hardware maxima or a corrected-path dynamics certificate')
