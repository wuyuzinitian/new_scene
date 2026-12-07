"""Scoped model gravity feedforward for contact actions; actuator caps unchanged."""
import numpy as np
from contextlib import contextmanager
import torch


@contextmanager
def measured_recovery_gravity_hold(task,report):
    """Freeze the measured arm without reintroducing its unloaded PD sag."""
    if getattr(task,'attached',None) is not None:
        raise RuntimeError('Failed-contact gravity hold requires no certified attached payload')
    previous=task.robot.data.joint_effort_target[:,task.arm_ids].clone()
    existed=hasattr(task,'_recovery_gravity_hold_active')
    prior=getattr(task,'_recovery_gravity_hold_active',False)
    q=np.asarray(task.q(),dtype=float)
    report.update(measured_start_q_rad=q.tolist(),entered=False,
        prior_effort_target_nm=previous.detach().cpu().numpy().tolist(),
        external_contact_load_certified=False,actuator_limits_unchanged=True)
    try:
        rows=task.dynamics.static_reports([q],task.planner.joint_names,task.timing_parameters())
        if len(rows)!=1 or rows[0].get('passed') is not True:
            raise RuntimeError('Recovery gravity hold exceeds unchanged actuator torque budget')
        torque=np.asarray(rows[0]['static_torques_nm'],dtype=float)
        if torque.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(torque).all():
            raise RuntimeError('Invalid measured recovery gravity torque')
        task.robot.set_joint_position_target(torch.tensor(q[None],dtype=torch.float32),joint_ids=task.arm_ids)
        task.robot.set_joint_velocity_target(torch.zeros((1,len(q))),joint_ids=task.arm_ids)
        task.robot.set_joint_effort_target(torch.tensor(torque[None],dtype=torch.float32),joint_ids=task.arm_ids)
        task._recovery_gravity_hold_active=True
        report.update(entered=True,static_torque_report=rows[0])
        yield
    finally:
        try:
            task.robot.set_joint_effort_target(previous,joint_ids=task.arm_ids)
            report['effort_target_restored']=True
        finally:
            if existed:task._recovery_gravity_hold_active=prior
            elif hasattr(task,'_recovery_gravity_hold_active'):del task._recovery_gravity_hold_active
        try:report['measured_final_q_rad']=np.asarray(task.q()).tolist()
        except Exception as error:report['final_state_error']=str(error)


class GravityFeedforward:
    def __init__(self,dynamics,curve,joint_names,parameters):
        duration=float(curve.times[-1])
        if not np.isfinite(duration) or duration<=0.:
            raise ValueError('Gravity feedforward requires a timed curve')
        self.times=np.linspace(0.,duration,64)
        positions=[curve.sample(float(t))[0] for t in self.times]
        rows=dynamics.static_reports(positions,joint_names,parameters)
        if len(rows)!=len(self.times) or not all(row['passed'] for row in rows):
            raise RuntimeError('Pusher gravity exceeds the unchanged actuator torque budget')
        self.torques=np.asarray([row['static_torques_nm'] for row in rows],dtype=float)
        if self.torques.shape!=(64,len(joint_names)) or not np.isfinite(self.torques).all():
            raise RuntimeError('Invalid native-model gravity torque table')

    def sample(self,time_s):
        return np.asarray([np.interp(time_s,self.times,axis) for axis in self.torques.T])
