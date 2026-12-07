"""One-time scene initialization after the simulator's articulation warmup."""
import numpy as np


def robot_mount_report(expected_world_m,measured_world_m):
    expected=np.asarray(expected_world_m,dtype=float);measured=np.asarray(measured_world_m,dtype=float)
    if expected.shape!=(3,) or measured.shape!=(3,) or not np.isfinite([expected,measured]).all():
        raise ValueError('Finite expected and measured robot root positions required')
    error=float(np.linalg.norm(expected-measured))
    return dict(passed=error<=1e-4,expected_root_world_m=expected.tolist(),
        measured_root_world_m=measured.tolist(),error_m=error,tolerance_m=1e-4,
        scope='One-time startup placement consistency only; no pose correction')


def initialize_parcels_after_robot_reset(parcels,poses,simulation_step_index):
    if simulation_step_index not in (0,1,2):
        raise RuntimeError('Parcel initialization is forbidden after simulator reset warmup')
    values=np.asarray([list(position)+list(quaternion) for position,quaternion in poses],dtype=float)
    if (values.ndim!=2 or values.shape[1]!=7 or not len(values)
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values[:,3:],axis=1),1.,atol=1e-6)):
        raise ValueError('Expected unchanged finite scene poses with unit wxyz quaternions')
    tensor=parcels.data.object_link_pos_w.new_tensor
    parcels.write_object_pose_to_sim(tensor(values[None]))
    parcels.write_object_velocity_to_sim(tensor(np.zeros((1,len(values),6))))
    return dict(one_time_initialization_only=True,simulation_step_index=int(simulation_step_index),
        parcel_count=len(values),poses_world=values.tolist(),velocities_zeroed=True,
        reason='Discard pre-home warmup impulses; original configured scene poses retained',
        runtime_pose_override=False)
