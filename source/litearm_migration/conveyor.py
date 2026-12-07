"""Observe physical gravity/contact transport without controlling parcel states."""
import numpy as np
import json
import os
import torch
from scipy.spatial.transform import Rotation
from .workspace import belt_frame, belt_geometry
from isaaclab_pipeline import grasp_conveyor as source


class BeltObjects:
    def __init__(self, objects):
        self.objects = objects

    def write_object_pose_to_sim(self, pose, **kwargs):
        matrix = belt_frame()
        values = pose.detach().cpu().numpy().copy()
        values[..., :3] = values[..., :3] @ matrix[:3, :3].T + matrix[:3, 3]
        rotation = Rotation.from_matrix(matrix[:3, :3]) * Rotation.from_quat(values[..., [4, 5, 6, 3]].reshape(-1, 4))
        values[..., 3:] = rotation.as_quat()[:, [3, 0, 1, 2]].reshape(values[..., 3:].shape)
        self.objects.write_object_pose_to_sim(torch.as_tensor(values, device=pose.device, dtype=pose.dtype), **kwargs)

    def write_object_velocity_to_sim(self, velocity, **kwargs):
        rotation = torch.as_tensor(belt_frame()[:3, :3], device=velocity.device, dtype=velocity.dtype)
        values = velocity.clone()
        values[..., :3] = values[..., :3] @ rotation.T
        values[..., 3:] = values[..., 3:] @ rotation.T
        self.objects.write_object_velocity_to_sim(values, **kwargs)


class LiteArmConveyor(source.GraspConveyor):
    def __init__(self, parcels, *args, **kwargs):
        super().__init__(parcels, *args, **kwargs)
        self.world_objects = parcels
        self.parcels = BeltObjects(parcels)
        self.discharge_tasks = []

    def before_step(self):
        # PhysX's moving contact surface supplies tangential friction. Never
        # invoke the V2 pose-driven belt or modify parcel velocity/orientation.
        length = float(belt_geometry('placement_belt')[1][0])
        remaining = []
        for task in self.discharge_tasks:
            p, q, velocity = self.state(task['index'])
            speed = source.SCENE2_CONVEYOR_ADVANCE_SPEED_M_S
            task.setdefault('discharge_deadline_s', 1. + 2.*max(0., length-float(p[0]))/speed)
            task['discharge_elapsed_s'] = task.get('discharge_elapsed_s', 0.) + self.dt
            rotation = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            half = abs(rotation) @ (np.asarray(self.assets[task['index']].dimensions_m)/2)
            surface, dimensions = belt_geometry('placement_belt')
            top = surface[2, 3]+dimensions[2]/2
            off_end = p[0] >= length or (p[0]+half[0] >= length and p[2]+half[2] < top-.01)
            if off_end:
                (task['cycle_dir'] / 'conveyor_discharge.json').write_text(json.dumps(dict(
                    index=task['index'], position_belt_m=p.tolist(),
                    velocity_belt=velocity.tolist(), mode='physx_contact_and_gravity_after_belt_end',
                    parcel_state_overridden=False), indent=2)+'\n')
                continue
            if task['discharge_elapsed_s'] > task['discharge_deadline_s']:
                failure = dict(index=task['index'], reason='Physical end-of-belt discharge stalled',
                               position_belt_m=p.tolist(), elapsed_s=task['discharge_elapsed_s'])
                self.failures.append(failure)
                (task['cycle_dir'] / 'conveyor_discharge_failure.json').write_text(
                    json.dumps(failure, indent=2)+'\n')
                continue
            remaining.append(task)
        self.discharge_tasks = remaining

    def after_step(self):
        pending = {task['index']: task for task in self.tasks}
        if os.environ.get('LITEARM_TRACE_BELT') == '1':
            for task in pending.values():
                p, q, v = self.state(task['index'])
                task.setdefault('diagnostic_trace', []).append(
                    [task['elapsed_s'], float(task['phase'] == 'drive'), *p, *q, *v])
        record_count, failure_count = len(self.records), len(self.failures)
        super().after_step()
        for record in self.records[record_count:]:
            task = pending[record['index']]
            record['mode'] = 'physx_gravity_and_contact_surface_velocity'
            record['parcel_state_overridden'] = False
            (task['cycle_dir']/'conveyor_delivery.json').write_text(json.dumps(record, indent=2)+'\n')
            self.discharge_tasks.append(task)
        for failure in self.failures[failure_count:]:
            task = pending[failure['index']]
            (task['cycle_dir'] / 'litearm_landing_diagnostics.json').write_text(json.dumps(dict(
                coordinate_frame='placement_belt', belt_to_world= belt_frame().tolist(),
                failure=failure, force_samples_time_xyz=task['support_history']), indent=2)+'\n')
        for item in self.records[record_count:]+self.failures[failure_count:]:
            task = pending[item['index']]
            if 'diagnostic_trace' in task:
                np.savez_compressed(task['cycle_dir']/'belt_step_trace.npz',
                    samples=task['diagnostic_trace'], dt=self.dt)

    def state(self, index):
        data = self.world_objects.data
        matrix = belt_frame()
        p = matrix[:3, :3].T @ (data.object_link_pos_w[0, index].cpu().numpy()-matrix[:3, 3])
        q = data.object_link_quat_w[0, index].cpu().numpy()
        q = (Rotation.from_matrix(matrix[:3, :3].T)*Rotation.from_quat(q[[1, 2, 3, 0]])).as_quat()[[3, 0, 1, 2]]
        v = data.object_link_vel_w[0, index].cpu().numpy().reshape(2, 3) @ matrix[:3, :3]
        return p, q, v.reshape(6)


def contact_force(scene, index):
    data = scene[f'parcel_{index:02d}_belt_contacts'].data.force_matrix_w
    if data is None or tuple(data.shape) != (1, 1, 1, 3):
        raise RuntimeError('Expected physical parcel-to-placement-belt contact sensor')
    force = data[0, 0, 0].detach().cpu().numpy()
    if not np.isfinite(force).all():
        raise RuntimeError('Nonfinite support force')
    return belt_frame()[:3, :3].T @ force


def install():
    source.GraspConveyor = LiteArmConveyor
    source.main_belt_contact_force = contact_force
    source.SCENE2_BELT_WIDTH_M = float(belt_geometry('placement_belt')[1][1])
    length = float(belt_geometry('placement_belt')[1][0])
    source.scene2_conveyor_parking_x = lambda slot: length-.15
