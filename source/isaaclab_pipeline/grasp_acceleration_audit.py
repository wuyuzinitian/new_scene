"""Measure acceleration duty without changing the executor's time law."""
import numpy as np


class AccelerationAudit:
    def __init__(self, limits):
        self.limits=np.asarray(limits,dtype=float)
        if self.limits.ndim!=1 or not len(self.limits) or not np.isfinite(self.limits).all() or np.any(self.limits<=0.):
            raise ValueError('Positive finite command acceleration limits required')
        self.samples=[]

    def sample(self, simulation_s, command_velocity, actual_velocity, *, motion=True):
        command=np.asarray(command_velocity,dtype=float)
        actual=np.asarray(actual_velocity,dtype=float)
        if (command.shape!=self.limits.shape or actual.shape!=command.shape
                or not np.isfinite(command).all() or not np.isfinite(actual).all()
                or not np.isfinite(simulation_s)):
            raise ValueError('Finite same-sized arm velocity observations required')
        if self.samples and simulation_s<=self.samples[-1][0]:
            raise ValueError('Acceleration samples must advance simulation time')
        self.samples.append((float(simulation_s),command.copy(),actual.copy(),bool(motion)))

    def arrays(self):
        return dict(simulation_time_s=np.asarray([row[0] for row in self.samples]),
            command_joint_velocity_rad_s=np.asarray([row[1] for row in self.samples]),
            actual_joint_velocity_rad_s=np.asarray([row[2] for row in self.samples]),
            motion_interval=np.asarray([row[3] for row in self.samples],dtype=bool),
            command_acceleration_limits_rad_s2=self.limits.copy())

    def report(self):
        if len(self.samples)<2:
            return dict(available=False,samples=len(self.samples),reason='insufficient_velocity_samples')
        values=self.arrays()
        time=values['simulation_time_s'];dt=np.diff(time)
        active=values['motion_interval'][1:]
        if not active.any():
            return dict(available=False,samples=len(time),reason='no_motion_intervals')
        command_velocity=values['command_joint_velocity_rad_s']
        actual_velocity=values['actual_joint_velocity_rad_s']
        command=(np.diff(command_velocity,axis=0)/dt[:,None])[active]
        actual=(np.diff(actual_velocity,axis=0)/dt[:,None])[active]
        actual_mean_speed=.5*(abs(actual_velocity[:-1])+abs(actual_velocity[1:]))
        command_mean_speed=.5*(abs(command_velocity[:-1])+abs(command_velocity[1:]))
        excluded=float(dt[~active].sum())
        dt=dt[active]
        ratio=abs(command)/self.limits
        duration=float(dt.sum())
        return dict(available=True,samples=len(time),observed_simulation_s=duration,
            excluded_callback_simulation_s=excluded,
            mean_actual_joint_speed_rad_s=(
                (actual_mean_speed[active]*dt[:,None]).sum(axis=0)/duration).tolist(),
            mean_command_joint_speed_rad_s=(
                (command_mean_speed[active]*dt[:,None]).sum(axis=0)/duration).tolist(),
            command_acceleration_limits_rad_s2=self.limits.tolist(),near_limit_ratio=.95,
            maximum_command_acceleration_rad_s2=abs(command).max(axis=0).tolist(),
            maximum_actual_acceleration_rad_s2=abs(actual).max(axis=0).tolist(),
            command_near_limit_time_fraction_per_joint=(
                ((ratio>=.95)*dt[:,None]).sum(axis=0)/duration).tolist(),
            actual_near_command_limit_time_fraction_per_joint=(
                ((abs(actual)/self.limits>=.95)*dt[:,None]).sum(axis=0)/duration).tolist(),
            any_joint_command_near_limit_time_fraction=float(dt[(ratio>=.95).any(axis=1)].sum()/duration),
            all_joints_command_near_limit_time_fraction=float(dt[(ratio>=.95).all(axis=1)].sum()/duration),
            any_joint_command_exceeds_limit_time_fraction=float(dt[(ratio>1.001).any(axis=1)].sum()/duration),
            scope='Physics-time weighted absolute joint velocities and acceleration duty; callback steps excluded',
            physical_maximum_acceleration_certified=False,commands_modified=False)
