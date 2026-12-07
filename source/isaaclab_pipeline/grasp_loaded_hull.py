"""Positive source-hull certificates for false carried-box world overlaps."""
from collections import OrderedDict
import os

import numpy as np

from .contact_escape import obstacle_sphere_penetrations,validate_contact_escape,validate_box_escape
from .grasp_clearance_profile import source_gap,exit_gap
from .geometry import pose_matrix
from .grasp_asset import DRIVE_JOINT,link_poses

POLICY='source_payload_hull_native_buffer_v1'
HAND_POLICY='source_loaded_hand_hull_endpoint_exit_v2'


def source_tool_poses(refiner,names,rows):
    cache=getattr(refiner,'_loaded_source_fk_cache',None)
    if cache is None:cache=refiner._loaded_source_fk_cache=OrderedDict()
    result=[];missing=[];keys=[]
    for row in rows:
        key=(refiner.root,tuple(names),np.ascontiguousarray(row,dtype='<f8').tobytes())
        pose=cache.get(key)
        if pose is None:
            missing.append(len(result));keys.append(key)
        else:cache.move_to_end(key)
        result.append(pose)
    if missing:
        batch=getattr(refiner,'batch_link_poses',None)
        selected=np.asarray(rows)[missing]
        poses=(batch(names,selected)['graspgen_base'] if batch is not None else
            np.asarray([link_poses(refiner.root,dict(zip(names,row)))['graspgen_base'] for row in selected]))
        for index,key,pose in zip(missing,keys,poses):
            pose=pose.copy();pose.setflags(write=False);cache[key]=pose;result[index]=pose
            if len(cache)>2048:cache.popitem(last=False)
    return np.asarray(result)


def payload_binding(refiner):
    planner=refiner.planner
    payload=getattr(planner,'_attached_payload_box',None)
    if not isinstance(payload,dict) or not {'name','local_pose','dimensions'}<=payload.keys():return None
    target=getattr(refiner,'target',None)
    bound=list(getattr(refiner,'scene_targets',()))+([target] if target is not None else [])
    targets=[row for row in bound if row['name']==payload['name']]
    if not targets:return None
    target=targets[0]
    checker=planner.motion_gen.world_collision
    indices=[i for i,name in enumerate(checker._env_obbs_names[0]) if name==payload['name']]
    if len(indices)!=1:return None
    sizes,poses=[a[0].detach().cpu().numpy() for a in checker._cube_tensor_list[:2]]
    index=indices[0]
    if (not np.array_equal(sizes[index],target['native_dimensions']) or
            not np.array_equal(poses[index],target['native_inverse']) or
            not np.allclose(payload['dimensions'],sizes[index][:3],rtol=0.,atol=1e-7)):
        return None
    source=np.eye(4);source[:3,:3]=target['rotation'];source[:3,3]=target['center']
    inverse=pose_matrix(target['native_inverse'][:3],target['native_inverse'][3:7])
    local=np.asarray(payload['local_pose'])@inverse@source
    if local.shape!=(4,4) or not np.isfinite(local).all():return None
    return dict(index=target['index'],local=local)


def certified_pairs(refiner,joint_names,positions,obstacles,minimum_gap_m,*,binding=None):
    """Every supplied state must meet the configured nonnegative hull gap."""
    rows=np.asarray(positions,dtype=float)
    if (rows.ndim!=2 or rows.shape[1]!=len(joint_names) or not len(rows)
            or not np.isfinite(rows).all() or not np.isfinite(minimum_gap_m) or minimum_gap_m<0.):
        raise ValueError('Finite source states and nonnegative hull clearance required')
    binding=payload_binding(refiner) if binding is None else binding
    if binding is None:return {}
    source=refiner.hulls[binding['index']]
    payload_poses=source_tool_poses(refiner,joint_names,rows)@binding['local']
    cache=getattr(refiner,'_loaded_source_gap_cache',None)
    if cache is None:cache=refiner._loaded_source_gap_cache=OrderedDict()
    targets={target['name']:target for target in refiner.scene_targets}
    if refiner.target is not None:targets[refiner.target['name']]=refiner.target
    result={}
    for obstacle in obstacles:
        target=targets.get(obstacle['name'])
        if obstacle['name']==refiner.planner._attached_payload_box['name']:continue
        if target is not None:
            if (not np.array_equal(obstacle['dimensions'],target['native_dimensions']) or
                    not np.array_equal(obstacle['inverse_pose'],target['native_inverse'])):
                continue
            inverse=np.eye(4);inverse[:3,:3]=target['rotation'].T
            inverse[:3,3]=-target['rotation'].T@target['center']
            other=refiner.hulls[target['index']]
        elif obstacle['name'].startswith('parcel_'):
            # Never substitute an unknown parcel's analytic proxy for its source mesh.
            continue
        else:
            inverse=pose_matrix(obstacle['inverse_pose'][:3],obstacle['inverse_pose'][3:7])
            other=None
        gap=np.inf
        chunk=32 if os.environ.get('GRASP_BATCH_LOADED_HULLS','1')=='1' else 1
        for first in range(0,len(payload_poses),chunk):
            # Preserve scalar transform arithmetic and exact cache identities.
            relatives=np.asarray([inverse@pose for pose in payload_poses[first:first+chunk]])
            keys=[(source,other,np.ascontiguousarray(relative,dtype='<f8').tobytes(),
                np.ascontiguousarray(obstacle['dimensions'],dtype='<f8').tobytes(),float(minimum_gap_m))
                for relative in relatives]
            values=[cache.get(key) for key in keys]
            missing=list({key:i for i,(key,value) in enumerate(zip(keys,values)) if value is None}.values())
            coarse_keys=set()
            if missing:
                selected=relatives[missing]
                if len(missing)==1:
                    relative=selected[0]
                    if other is not None:
                        measured=[other.sufficient_convex_gap(source,relative[:3,3],relative[:3,:3],
                            minimum_gap_m=minimum_gap_m)]
                    else:
                        box=np.linalg.inv(relative)
                        measured=[source.sufficient_gap(box[:3,3],box[:3,:3],obstacle['dimensions'][:3],
                            minimum_gap_m=minimum_gap_m)]
                elif other is not None:
                    measured=other.sufficient_convex_gaps(source,selected[:,:3,3],selected[:,:3,:3],
                        minimum_gap_m=minimum_gap_m,resolve=False)
                    coarse_keys={keys[index] for index in missing}
                else:
                    boxes=np.linalg.inv(selected)
                    measured=source.sufficient_gaps(boxes[:,:3,3],boxes[:,:3,:3],obstacle['dimensions'][:3],
                        minimum_gap_m=minimum_gap_m,resolve=False)
                    coarse_keys={keys[index] for index in missing}
                computed={keys[index]:float(value) for index,value in zip(missing,measured)}
                values=[computed[key] if value is None else value for key,value in zip(keys,values)]
            for key,value,relative in zip(keys,values,relatives):
                if key in cache:
                    value=cache[key]
                elif key in coarse_keys and (not np.isfinite(value) or value<minimum_gap_m+1e-12):
                    # Resolve uncertain/near-boundary states in original order;
                    # never run expensive GJK/SAT past the first actual failure.
                    if other is not None:
                        value=other.sufficient_convex_gap(source,relative[:3,3],relative[:3,:3],
                            minimum_gap_m=minimum_gap_m)
                    else:
                        box=np.linalg.inv(relative)
                        value=source.sufficient_gap(box[:3,3],box[:3,:3],obstacle['dimensions'][:3],
                            minimum_gap_m=minimum_gap_m)
                cache[key]=value;cache.move_to_end(key)
                if len(cache)>4096:cache.popitem(last=False)
                gap=min(gap,value)
                if gap<minimum_gap_m:break
            if gap<minimum_gap_m:break
        if gap>=minimum_gap_m:
            result[obstacle['name']]=dict(minimum_certified_gap_m=float(gap),samples=len(rows),
                required_gap_m=float(minimum_gap_m),policy=POLICY)
    return result


def certified_hand_pairs(refiner,names,positions,spheres,links,obstacles,*,contact_links=(),minimum_exit_clearance_m=0.,frames=None,hand_angle=None):
    """Replace only false hand/parcel overlaps, at the unchanged native margin."""
    config=refiner.planner.motion_gen.kinematics.kinematics_config
    hand={int(index):name for name,index in config.link_name_to_idx_map.items() if name.startswith('rq_')}
    if not hand or not getattr(refiner,'refine_neighbors',False):return {}
    rows=np.asarray(positions,dtype=float);links=np.asarray(links)
    if len(rows)!=len(spheres):raise ValueError('Hand certificates require matching source/FK samples')
    locked=config.lock_jointstate
    angle=(float(locked.position.reshape(-1)[locked.joint_names.index(DRIVE_JOINT)].detach().cpu())
        if hand_angle is None else float(hand_angle))
    if frames is None and getattr(refiner,'batch_link_poses',None) is not None:
        frames=refiner.batch_link_poses(names,rows,{DRIVE_JOINT:angle})
    targets={target['name']:target for target in refiner.scene_targets}
    result={}
    for obstacle in obstacles:
        target=targets.get(obstacle['name'])
        if target is None or not np.array_equal(target['native_dimensions'],obstacle['dimensions']) or not np.array_equal(
                target['native_inverse'],obstacle['inverse_pose']):continue
        depths=obstacle_sphere_penetrations(spheres,obstacle['inverse_pose'],obstacle['dimensions'])
        certificates={}
        for index,name in hand.items():
            mask=links==index
            endpoint_gap=exit_gap(refiner,minimum_exit_clearance_m) if index in contact_links else 0.
            gap=source_gap(refiner)
            if not mask.any():continue
            # Native-clear samples already meet the existing conservative
            # criterion. Recheck source geometry only where its proxy rejects.
            needs_exact=np.any(depths[:,mask]>0.,axis=1)
            if endpoint_gap:needs_exact[-1]|=bool(np.any(depths[-1,mask]>-endpoint_gap))
            if not needs_exact.any():continue
            measured=np.inf
            pad=next((item for item in refiner.pad_boxes if item[0]==name),None)
            for sample in np.flatnonzero(needs_exact):
                joints=rows[sample]
                required=max(gap,endpoint_gap) if sample==len(rows)-1 else gap
                if pad is None:
                    proof=refiner.opening_link_separation(obstacle,names,joints,[angle],index,minimum_gap_m=required,
                        frames=None if frames is None else {key:value[sample] for key,value in frames.items()})
                    if not proof or not proof['passed']:measured=-np.inf;break
                    value=min(item['separating_gap_m'] for item in proof['samples'])
                else:
                    _,origin,size=pad
                    pose=(frames[name][sample] if frames is not None else
                        link_poses(refiner.root,{**dict(zip(names,joints)),DRIVE_JOINT:angle})[name])@origin
                    value=refiner.hulls[target['index']].sufficient_gap(
                        target['rotation'].T@(pose[:3,3]-target['center']),target['rotation'].T@pose[:3,:3],
                        size,minimum_gap_m=required)
                measured=min(measured,value)
                if value<required:measured=-np.inf;break
            if measured>=gap:
                certificates[index]=dict(link=name,minimum_certified_gap_m=float(measured),samples=len(rows),
                    exact_source_samples=int(needs_exact.sum()),native_clear_samples=int((~needs_exact).sum()),
                    required_gap_m=gap,required_endpoint_exit_gap_m=endpoint_gap,policy=HAND_POLICY)
        if certificates:result[obstacle['name']]=certificates
    return result


def contact_escape(refiner,names,positions,spheres,links,obstacles,contact_links,*,minimum_exit_clearance_m=.005):
    minimum_exit_clearance_m=exit_gap(refiner,minimum_exit_clearance_m)
    gap=max(refiner.neighbor_gap_m,minimum_exit_clearance_m)
    payload_link=int(refiner.planner.motion_gen.kinematics.kinematics_config.link_name_to_idx_map['graspgen_base'])
    payload_mask=np.asarray(links)==payload_link
    payload_obstacles=[obstacle for obstacle in obstacles if np.any(obstacle_sphere_penetrations(
        np.asarray(spheres)[:,payload_mask],obstacle['inverse_pose'],obstacle['dimensions'])>-minimum_exit_clearance_m)]
    certificates=certified_pairs(refiner,names,positions,payload_obstacles,gap)
    hand_certificates=certified_hand_pairs(refiner,names,positions,spheres,links,obstacles,
        contact_links=contact_links,minimum_exit_clearance_m=minimum_exit_clearance_m)
    if not certificates and not hand_certificates:return validate_contact_escape(spheres,links,obstacles,contact_links,
        minimum_exit_clearance_m=minimum_exit_clearance_m)
    contacts=set()
    for obstacle in obstacles:
        certified_links=set(hand_certificates.get(obstacle['name'],{}))
        if obstacle['name'] in certificates:certified_links.add(payload_link)
        values=np.array(spheres,copy=True)
        values[:,np.isin(links,list(certified_links)),3]=-10.
        report=validate_contact_escape(values,links,[obstacle],contact_links,
            minimum_exit_clearance_m=minimum_exit_clearance_m)
        if not report['passed']:return report
        contacts.update(report['initial_contacts'])
    return dict(passed=True,initial_contacts=sorted(contacts),sample_count=len(spheres),
        tolerance_m=.0005,payload_hull_certificates=certificates,
        hand_hull_certificates=hand_certificates,
        uncertified_contacts_and_exit_checks_unchanged=True)


def box_escape(refiner,names,positions,centers,rotations,dimensions,boxes):
    obstacles=[dict(name=box['name'],dimensions=np.asarray(box['dimensions']),
        inverse_pose=None) for box in boxes]
    # Use the exact native binding, not independently rounded box poses.
    checker=refiner.planner.motion_gen.world_collision
    sizes,poses=[a[0].detach().cpu().numpy() for a in checker._cube_tensor_list[:2]]
    native_names=list(checker._env_obbs_names[0])
    for obstacle in obstacles:
        matches=[i for i,name in enumerate(native_names) if name==obstacle['name']]
        if len(matches)!=1:return validate_box_escape(centers,rotations,dimensions,boxes)
        index=matches[0];obstacle.update(dimensions=sizes[index],inverse_pose=poses[index])
    clearance=exit_gap(refiner,.005)
    certificates=certified_pairs(refiner,names,positions,obstacles,max(clearance,refiner.neighbor_gap_m))
    report=validate_box_escape(centers,rotations,dimensions,
        [box for box in boxes if box['name'] not in certificates],minimum_exit_clearance_m=clearance)
    if certificates:report['payload_hull_certificates']=certificates
    return report


def attached_box_escape(refiner,names,positions):
    payload=refiner.planner._attached_payload_box
    poses=source_tool_poses(refiner,names,positions)@payload['local_pose']
    return box_escape(refiner,names,positions,poses[:,:3,3],poses[:,:3,:3],payload['dimensions'],
        [box for name,box in refiner.planner._collision_cuboids.items() if name!=payload['name']])


def refine_native_states(refiner,names,positions):
    """Keep native self/arm checks; refine only positively separated tool pairs."""
    rows=np.asarray(positions,dtype=float);planner=refiner.planner
    result=np.zeros(len(rows),dtype=bool)
    if getattr(refiner,'_loaded_native_active',False):return result
    binding=payload_binding(refiner)
    if binding is None:return result
    checker=planner.motion_gen.world_collision
    sizes,poses,flags=[a[0].detach().cpu().numpy().copy() for a in checker._cube_tensor_list]
    obstacle_names=list(checker._env_obbs_names[0])
    active=[i for i,name in enumerate(obstacle_names) if name and flags[i]]
    previous=[(obstacle_names[i],bool(flags[i])) for i in active]
    refiner._loaded_native_active=True
    planner.set_obstacle_states([(name,False) for name,_ in previous])
    try:
        clear=np.asarray(planner.check_states(names,rows),dtype=bool)
    finally:
        planner.set_obstacle_states(previous);refiner._loaded_native_active=False
    indices=np.flatnonzero(clear)
    if not len(indices):return result
    config=planner.motion_gen.kinematics.kinematics_config
    order=[names.index(name) for name in planner.joint_names]
    state=planner.tensor_args.to_device(np.ascontiguousarray(rows[indices][:,order]))
    spheres=planner.motion_gen.kinematics.get_state(state).get_link_spheres().detach().cpu().numpy()
    links=config.link_sphere_idx_map.detach().cpu().numpy()
    payload=links==int(config.link_name_to_idx_map['graspgen_base'])
    depths_by_obstacle={i:obstacle_sphere_penetrations(spheres,poses[i],sizes[i]) for i in active}
    source_tool_poses(refiner,names,rows[indices])
    locked=config.lock_jointstate
    angle=float(locked.position.reshape(-1)[locked.joint_names.index(DRIVE_JOINT)].detach().cpu())
    batch=getattr(refiner,'batch_link_poses',None)
    frames=batch(names,rows[indices],{DRIVE_JOINT:angle}) if batch is not None else None
    for local,index in enumerate(indices):
        overlaps=[];other_clear=True
        for obstacle_index in active:
            depths=depths_by_obstacle[obstacle_index][local]
            if np.any(depths[~payload]>0.):
                obstacle=dict(name=obstacle_names[obstacle_index],dimensions=sizes[obstacle_index],inverse_pose=poses[obstacle_index])
                hand=certified_hand_pairs(refiner,names,rows[index:index+1],spheres[local:local+1],links,[obstacle],
                    frames=None if frames is None else {key:value[local:local+1] for key,value in frames.items()},
                    hand_angle=angle)
                certified=list(hand.get(obstacle['name'],{}))
                if np.any(depths[~payload&~np.isin(links,certified)]>0.):other_clear=False;break
            if np.any(depths[payload]>0.):overlaps.append(dict(name=obstacle_names[obstacle_index],
                dimensions=sizes[obstacle_index],inverse_pose=poses[obstacle_index]))
        if not other_clear:continue
        certificates=certified_pairs(refiner,names,rows[index:index+1],overlaps,source_gap(refiner),binding=binding)
        result[index]=len(certificates)==len(overlaps)
    return result
