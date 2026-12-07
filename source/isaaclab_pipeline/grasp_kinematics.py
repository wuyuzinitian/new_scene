"""Exact locked-finger transform updates without rebuilding the arm model."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .grasp_asset import URDF,DRIVE_JOINT,GRIPPER_JOINTS,origin_transform
from .contact_escape import obstacle_sphere_penetrations,validate_contact_escape


def check_finger_opening_escape(planner,hand,joint_names,joints,start_angle,end_angle,contact_links):
    """Check a locked-arm hand sweep under the existing monotonic exit rule."""
    if getattr(planner,'_attached_payload_box',None) is not None:
        return dict(passed=False,reason='opening_recovery_has_attached_payload')
    open_limit_reentry=bool(-.02<=start_angle<0. and end_angle==0.)
    if not (np.isfinite([start_angle,end_angle]).all() and
            (-.02<=end_angle<=start_angle<=.725 or open_limit_reentry)):
        return dict(passed=False,reason='invalid_physical_opening_interval',
            start_angle_rad=float(start_angle),requested_angle_rad=float(end_angle))
    angles=np.linspace(start_angle,end_angle,max(2,int(np.ceil(abs(start_angle-end_angle)/.01))+1))
    with planner._motion_gen_lock:
        checker=planner.motion_gen.world_collision
        sizes,poses,enabled=[value[0].detach().cpu().numpy().copy() for value in checker._cube_tensor_list]
        names=list(checker._env_obbs_names[0])
        obstacles=[dict(name=name,dimensions=sizes[i],inverse_pose=poses[i])
            for i,name in enumerate(names) if name and enabled[i]]
        config=planner.motion_gen.kinematics.kinematics_config
        links=config.link_sphere_idx_map.detach().cpu().numpy()
        allowed={int(config.link_name_to_idx_map[name]) for name in contact_links}
        order=[joint_names.index(name) for name in planner.joint_names]
        state=planner.tensor_args.to_device(np.asarray(joints,dtype=float)[None,order])
        spheres=[];previous=[]
        try:
            for angle in angles:
                hand.set_angle(float(angle))
                spheres.append(planner.motion_gen.kinematics.get_state(state).get_link_spheres().detach().cpu().numpy()[0].copy())
            sequence=np.asarray(spheres)
            report=validate_contact_escape(sequence,links,obstacles,allowed)
            refined=[]
            if not report['passed']:
                refiner=getattr(planner,'grasp_pad_refiner',None)
                prove=getattr(refiner,'opening_link_separation',None)
                if prove is not None:
                    contacts=set();refined=[]
                    for obstacle in obstacles:
                        local=sequence.copy()
                        result=validate_contact_escape(local,links,[obstacle],allowed)
                        while (not result['passed'] and result.get('reason')=='contact_penetration_increased'
                                and result['link_index'] not in allowed):
                            certificate=prove(obstacle,joint_names,joints,angles,result['link_index'])
                            if not certificate or not certificate['passed']:break
                            local[:,links==result['link_index'],3]=-1.
                            refined.append(certificate)
                            result=validate_contact_escape(local,links,[obstacle],allowed)
                        contacts.update(result.get('initial_contacts',[]))
                        if not result['passed']:
                            report=result;break
                    else:
                        report=dict(passed=True,initial_contacts=sorted(contacts),sample_count=len(angles))
            report['rigid_link_clearance_certificates']=refined
            report.update(angles_rad=angles.tolist(),scope='locked-arm finger opening; unchanged initial distal-contact escape')
            report['measured_open_limit_reentry']=open_limit_reentry
            if not report['passed']:
                return report
            proved=set(report['initial_contacts'])|{row['obstacle'] for row in refined}
            previous=[(name,bool(enabled[i])) for i,name in enumerate(names) if name in proved]
            planner.set_obstacle_states([(name,False) for name,_ in previous])
            for angle in angles:
                hand.set_angle(float(angle))
                if not all(planner.check_states(joint_names,[joints])):
                    return {**report,'passed':False,'reason':'opening_other_obstacle_or_self_collision',
                        'failed_angle_rad':float(angle)}
            return {**report,'other_obstacles_and_self_checked':True}
        finally:
            try:
                planner.set_obstacle_states(previous)
            finally:
                hand.set_angle(start_angle)


def world_clearance_reports(planner,joint_names,positions,minimum_gap_m=.005):
    """Extra endpoint clearance beyond the unchanged native sphere buffer."""
    values=np.atleast_2d(np.asarray(positions,dtype=np.float64))
    ordered=values[:,[joint_names.index(name) for name in planner.joint_names]]
    with planner._motion_gen_lock:
        state=planner.tensor_args.to_device(np.ascontiguousarray(ordered))
        spheres=planner.motion_gen.kinematics.get_state(state).get_link_spheres().detach().cpu().numpy()
        checker=planner.motion_gen.world_collision
        sizes,poses,enabled=[value[0].detach().cpu().numpy() for value in checker._cube_tensor_list]
        names=list(checker._env_obbs_names[0])
        depths=np.full(len(values),-np.inf);owners=[None]*len(values)
        certificates=[[] for _ in values]
        refiner=getattr(planner,'grasp_pad_refiner',None)
        prove=getattr(refiner,'endpoint_link_separation',None)
        links=(planner.motion_gen.kinematics.kinematics_config.link_sphere_idx_map.detach().cpu().numpy()
            if prove is not None else None)
        for index,name in enumerate(names):
            if not name or not enabled[index]:
                continue
            pair_depths=obstacle_sphere_penetrations(spheres,poses[index],sizes[index])
            if prove is not None:
                obstacle=dict(name=name,dimensions=sizes[index],inverse_pose=poses[index])
                for row in np.flatnonzero(pair_depths.max(axis=1)>-minimum_gap_m):
                    for link in np.unique(links[pair_depths[row]>-minimum_gap_m]):
                        proof=prove(obstacle,joint_names,values[row],int(link),minimum_gap_m)
                        if proof and proof['passed']:
                            pair_depths[row,links==link]=-proof['certified_extra_gap_m']
                            certificates[row].append(proof)
            candidate=pair_depths.max(axis=1)
            for row in np.flatnonzero(candidate>depths):
                owners[row]=name
            depths=np.maximum(depths,candidate)
    return [dict(passed=bool(depth<=-minimum_gap_m),minimum_gap_m=float(-depth),
                 required_gap_m=minimum_gap_m,nearest_obstacle=owner,
                 source_hand_clearance_certificates=proofs)
            for depth,owner,proofs in zip(depths,owners,certificates)]


class GraspHandKinematics:
    def __init__(self,planner):
        self.planner=planner
        self.config=planner.motion_gen.kinematics.kinematics_config
        root=ET.parse(URDF).getroot();self.joints=[];indices=[]
        for name in GRIPPER_JOINTS:
            joint=root.find(f'joint[@name="{name}"]')
            mimic=joint.find('mimic')
            multiplier=1. if mimic is None else float(mimic.get('multiplier','1'))
            offset=0. if mimic is None else float(mimic.get('offset','0'))
            if mimic is not None and mimic.get('joint')!=DRIVE_JOINT:
                raise ValueError('Hand topology changed; refuse a partial lock update')
            origin=origin_transform(joint.find('origin'))
            axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
            axis/=np.linalg.norm(axis)
            child=joint.find('child').get('link')
            index=self.config.link_name_to_idx_map[child]
            native=self.config.fixed_transforms[index].detach().cpu().numpy()
            expected=origin.copy();expected[:3,:3]=origin[:3,:3]@Rotation.from_rotvec(axis*offset).as_matrix()
            if not np.allclose(native,expected,atol=2e-6):
                raise ValueError(f'cuRobo locked transform topology differs from URDF: {name}')
            indices.append(index);self.joints.append((name,origin,axis,multiplier,offset))
        self.indices=torch.as_tensor(indices,device=self.config.fixed_transforms.device,dtype=torch.long)
        self.metadata={name:(m,o) for name,_,_,m,o in self.joints}
        if self.config.lock_jointstate is None or not set(self.config.lock_jointstate.joint_names)<=set(GRIPPER_JOINTS):
            raise ValueError('Unexpected native locked joint state')

    def set_angle(self,angle):
        if not np.isfinite(angle) or not -.02<=angle<=.725:
            raise ValueError('Invalid actual/planned finger motor angle')
        matrices=[]
        for _,origin,axis,multiplier,offset in self.joints:
            matrix=origin.copy()
            matrix[:3,:3]=origin[:3,:3]@Rotation.from_rotvec(axis*(multiplier*angle+offset)).as_matrix()
            matrices.append(matrix)
        with self.planner._motion_gen_lock,torch.no_grad():
            target=self.config.fixed_transforms
            target.index_copy_(0,self.indices,torch.as_tensor(np.asarray(matrices),device=target.device,dtype=target.dtype))
            state=self.config.lock_jointstate
            values=[self.metadata[name][0]*angle+self.metadata[name][1] for name in state.joint_names]
            state.position.copy_(torch.as_tensor(values,device=state.position.device,
                                                 dtype=state.position.dtype).reshape_as(state.position))
