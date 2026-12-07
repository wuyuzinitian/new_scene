"""Captured contact-load feedforward, not a growing measured-force feedback loop."""
import numpy as np
from .grasp_normal_admittance import left_right_finger_forces


def contact_wrench(normal,friction,points,tcp_world,rotation_robot_from_world):
    normal=np.asarray(normal,dtype=float);friction=np.asarray(friction,dtype=float)
    points=np.asarray(points,dtype=float);tcp=np.asarray(tcp_world,dtype=float)
    rotation=np.asarray(rotation_robot_from_world,dtype=float)
    if (normal.ndim!=2 or normal.shape[1]!=3 or normal.shape!=friction.shape or points.shape!=normal.shape or
            tcp.shape!=(3,) or rotation.shape!=(3,3) or not np.isfinite(normal).all() or
            not np.isfinite(tcp).all() or not np.isfinite(rotation).all() or
            not np.allclose(rotation@rotation.T,np.eye(3),atol=1.e-6) or np.linalg.det(rotation)<0.):
        raise ValueError('Finite aligned contact samples and a rigid frame rotation required')
    active=np.linalg.norm(normal,axis=1)>1.e-7
    if not active.any():raise ValueError('No measured load to capture')
    if not np.isfinite(friction[active]).all() or not np.isfinite(points[active]).all():
        raise ValueError('Active contact is missing friction or contact-point measurements')
    forces=normal[active]+friction[active]
    force=forces.sum(0);moment=np.cross(points[active]-tcp,forces).sum(0)
    return np.r_[rotation@force,rotation@moment]


def capture_contact_load(task,state,*,allow_unloaded=False):
    samples=[];normal_sums=[]
    for side in ('left','right'):
        data=task.scene[f'{side}_parcel_contacts'].data
        if data.friction_forces_w is None or data.contact_pos_w is None:
            raise ValueError('Contact-load capture requires actual point and friction sensing')
        values=[value[0,0].cpu().numpy().copy() for value in
            (data.force_matrix_w,data.friction_forces_w,data.contact_pos_w)]
        samples.append(values);normal_sums.append(values[0].sum(0))
    sensor=task.scene['finger_contacts']
    unfiltered=left_right_finger_forces(sensor.data.net_forces_w[0].cpu().numpy(),sensor.body_names)
    normal_sums=np.asarray(normal_sums)
    if not np.isfinite(normal_sums).all() or not np.isfinite(unfiltered).all():
        raise ValueError('Nonfinite measured normal contact load')
    if np.any(np.linalg.norm(normal_sums-unfiltered,axis=1)>.05+.05*np.linalg.norm(unfiltered,axis=1)):
        raise ValueError('Filtered contact measurements do not cover the unfiltered finger load')
    frame=np.asarray(task.frame(),dtype=float)
    if (frame.shape!=(4,4) or not np.isfinite(frame).all() or
            not np.allclose(frame[3],[0.,0.,0.,1.]) or
            not np.allclose(frame[:3,:3]@frame[:3,:3].T,np.eye(3),atol=1.e-6) or
            np.linalg.det(frame[:3,:3])<0.):
        raise ValueError('Measured load requires a valid rigid robot frame even when unloaded')
    tcp=frame[:3,:3]@state['position']+frame[:3,3]
    if tcp.shape!=(3,) or not np.isfinite(tcp).all():raise ValueError('Nonfinite measured TCP')
    normal,friction,points=(np.concatenate([sample[index] for sample in samples]) for index in range(3))
    unloaded=bool(allow_unloaded and np.isfinite(normal).all() and
        np.max(np.linalg.norm(normal,axis=1))<=1.e-7 and np.max(np.linalg.norm(unfiltered,axis=1))<=1.e-7)
    wrench=(np.zeros(6) if unloaded else contact_wrench(normal,friction,points,tcp,frame[:3,:3].T))
    return dict(wrench_robot=wrench,normal_loads_world_n=normal_sums,
        source='All sensed finger contact pairs, no object-identity selection; averaged points approximate moments',
        frame='Robot base, wrench about measured TCP',frozen_for_segment=True,
        full_wrench_sensor_validated=False,object_truth_used=False,measured_unloaded=unloaded)


def compensated_feedforward(gravity,jacobian,wrench,effort_limits):
    gravity=np.asarray(gravity,dtype=float);jacobian=np.asarray(jacobian,dtype=float)
    wrench=np.asarray(wrench,dtype=float);limits=np.asarray(effort_limits,dtype=float)
    if (gravity.ndim!=1 or jacobian.shape!=(6,len(gravity)) or wrench.shape!=(6,) or
            limits.shape!=gravity.shape or np.any(limits<=0.) or
            not all(np.isfinite(value).all() for value in (gravity,jacobian,wrench,limits))):
        raise ValueError('Finite contact feedforward inputs and explicit physical effort limits required')
    external=jacobian.T@wrench;effort=gravity-external
    return dict(feasible=bool(np.all(abs(effort)<=limits+1.e-6)),effort_nm=effort,
        external_contact_torque_nm=external,maximum_utilization=float(np.max(abs(effort)/limits)),
        native_drive_reserve_nm=np.maximum(limits-abs(effort),0.),
        total_pd_plus_feedforward_torque_certified=False)
