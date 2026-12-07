"""Nonblocking landed-parcel belt transport, adapted from the Piper baseline.

Airborne release is untouched PhysX gravity. Pose-driven, orientation-locked
transport starts only after the parcel has landed on the main belt. It never
handles a gripped object or creates an attachment constraint.
"""
from pathlib import Path
import json
import numpy as np
import torch
from .geometry import quat_wxyz_to_matrix
from .scene2_conveyor import (SCENE2_BELT_WIDTH_M,
    SCENE2_CONVEYOR_ADVANCE_SPEED_M_S,scene2_conveyor_parking_x)


def main_belt_contact_force(scene,index):
    data=scene[f'parcel_{index:02d}_belt_contacts'].data.force_matrix_w
    if data is None or tuple(data.shape)!=(1,1,2,3):
        raise RuntimeError('Expected one parcel sensor filtered against both main belt surfaces')
    force=data[0,0].sum(dim=0).detach().cpu().numpy().copy()
    if not np.isfinite(force).all():
        raise RuntimeError('Nonfinite main-belt support force')
    return force


class GraspConveyor:
    def __init__(self,parcels,assets,dt,*,support_force):
        if not callable(support_force):
            raise ValueError('Physical belt contact sensing is required')
        self.parcels,self.assets,self.dt=parcels,assets,dt
        self.support_force=support_force
        self.tasks=[];self.records=[];self.failures=[]

    def queue(self,index,cycle_dir,slot):
        if any(task['index']==index for task in self.tasks):
            raise ValueError('Parcel already queued for belt transport')
        task=dict(index=index,phase='landing',elapsed_s=0.,slot=slot,
            support_samples=[],support_history=[],
            target_x=scene2_conveyor_parking_x(slot),cycle_dir=Path(cycle_dir),
            object_ids=torch.tensor([index],dtype=torch.long))
        self.tasks.append(task)
        p,q,v=self.state(index)
        (task['cycle_dir']/'conveyor_release_state.json').write_text(json.dumps(dict(
            index=index,position_world_m=p.tolist(),quaternion_wxyz=q.tolist(),
            velocity_world=v.tolist(),gravity_landing_required=True),indent=2)+'\n')

    def state(self,index):
        p=self.parcels.data.object_link_pos_w[0,index].cpu().numpy().copy()
        q=self.parcels.data.object_link_quat_w[0,index].cpu().numpy().copy()
        v=self.parcels.data.object_link_vel_w[0,index].cpu().numpy().copy()
        return p,q,v

    def before_step(self):
        for task in self.tasks:
            if task['phase']!='drive':
                continue
            p,q,_=self.state(task['index'])
            x=min(task['target_x'],p[0]+SCENE2_CONVEYOR_ADVANCE_SPEED_M_S*self.dt)
            pose=torch.tensor([[[x,task['y'],task['z'],*task['quaternion']]]],dtype=torch.float32)
            self.parcels.write_object_pose_to_sim(pose,object_ids=task['object_ids'])
            self.parcels.write_object_velocity_to_sim(torch.zeros((1,1,6)),object_ids=task['object_ids'])

    def after_step(self):
        done=[]
        for task in self.tasks:
            task['elapsed_s']+=self.dt
            p,q,v=self.state(task['index'])
            half=abs(quat_wxyz_to_matrix(q))@np.asarray(self.assets[task['index']].dimensions_m)/2
            if task['phase']=='landing':
                support=np.asarray(self.support_force(task['index']),dtype=float)
                if support.shape!=(3,) or not np.isfinite(support).all():
                    raise RuntimeError('Invalid measured main-belt support force')
                task['support_history'].append([task['elapsed_s'],*support.tolist()])
                task['support_samples']=(task['support_samples']+[[task['elapsed_s'],*support.tolist()]])[-3:]
                supported=(len(task['support_samples'])==3 and
                    all(sample[3]>.1 for sample in task['support_samples']))
                landed=(p[0]-half[0]>.03 and abs(p[1])+half[1]<SCENE2_BELT_WIDTH_M/2 and
                    supported and abs(v[2])<.10)
                if landed:
                    travel=max(0.,task['target_x']-float(p[0]))/SCENE2_CONVEYOR_ADVANCE_SPEED_M_S
                    task.update(phase='drive',y=float(p[1]),z=float(p[2]),quaternion=q.tolist(),
                        start=p.tolist(),landing_s=task['elapsed_s'],
                        delivery_deadline_s=task['elapsed_s']+2.*travel+1.)
                    (task['cycle_dir']/'conveyor_landing_contact.json').write_text(json.dumps(dict(
                        index=task['index'],source='physx_parcel_to_main_belt_contact',
                        force_samples_time_xyz=task['support_history'],
                        landing_sim_s=task['elapsed_s'],velocity_world=v.tolist()),indent=2)+'\n')
                elif task['elapsed_s']>2.:
                    failure=dict(
                        index=task['index'],elapsed_s=task['elapsed_s'],position_world_m=p.tolist(),
                        quaternion_wxyz=q.tolist(),velocity_world=v.tolist(),
                        oriented_half_extents_world_m=half.tolist(),reason='Physical belt landing not verified')
                    (task['cycle_dir']/'conveyor_landing_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                    self.failures.append(failure);done.append(task)
                continue
            if p[0]>=task['target_x']-.003:
                record=dict(index=task['index'],slot=task['slot'],start_world_m=task['start'],
                    landing_contact_source='physx_parcel_to_main_belt_contact',
                    landing_support_samples_time_xyz=task['support_samples'],
                    end_world_m=p.tolist(),elapsed_sim_s=task['elapsed_s'],landing_sim_s=task['landing_s'],
                    mode='physx_free_fall_then_baseline_pose_driven_nonrolling_belt',
                    speed_m_s=SCENE2_CONVEYOR_ADVANCE_SPEED_M_S)
                (task['cycle_dir']/'conveyor_delivery.json').write_text(json.dumps(record,indent=2)+'\n')
                self.records.append(record);done.append(task)
            elif task['elapsed_s']>task['delivery_deadline_s']:
                failure=dict(index=task['index'],elapsed_s=task['elapsed_s'],
                    position_world_m=p.tolist(),target_x_m=task['target_x'],
                    reason='Belt delivery stalled after verified landing')
                (task['cycle_dir']/'conveyor_delivery_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                self.failures.append(failure);done.append(task)
        self.tasks=[task for task in self.tasks if task not in done]
