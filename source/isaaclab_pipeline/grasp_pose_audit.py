"""Offline frame/geometry diagnostics; never edits grasps, assets or actors."""
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote,urlparse
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from .grasp_asset import URDF,PAD_LINKS,GRIPPER_JOINTS,link_poses,origin_transform
from .piper_asset import PIPER_ARM_JOINT_NAMES,PIPER_JOINT_LIMITS


def rigid_pose_error(expected,actual):
    expected,actual=np.asarray(expected),np.asarray(actual)
    if expected.shape!=(4,4) or actual.shape!=(4,4) or not (
            np.isfinite(expected).all() and np.isfinite(actual).all()):
        raise ValueError('Expected finite homogeneous poses')
    for pose in (expected,actual):
        if (not np.allclose(pose[3],[0,0,0,1],atol=1e-6) or
                not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-5) or
                not np.isclose(np.linalg.det(pose[:3,:3]),1.,atol=1e-5)):
            raise ValueError('Pose is not an SE(3) transform')
    return dict(position_error_mm=float(np.linalg.norm(actual[:3,3]-expected[:3,3])*1000),
        rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(expected[:3,:3].T@actual[:3,:3]).magnitude())))


def points_to_local(points,pose):
    return (np.asarray(points)-np.asarray(pose)[:3,3])@np.asarray(pose)[:3,:3]


def signed_box_distance(points,dimensions):
    delta=np.abs(np.asarray(points))-np.asarray(dimensions)/2
    return np.linalg.norm(np.maximum(delta,0),axis=1)+np.minimum(delta.max(axis=1),0)


def open_hand_mesh(urdf=URDF):
    root=ET.parse(urdf).getroot();frames=link_poses(root)
    base_inverse=np.linalg.inv(frames['graspgen_base']);meshes=[]
    for link in root.findall('link'):
        name=link.get('name')
        if not name.startswith('rq_'):
            continue
        for collision in link.findall('collision'):
            geometry=collision.find('geometry');node=geometry.find('mesh')
            if node is not None:
                uri=node.get('filename');parsed=urlparse(uri)
                path=Path(unquote(parsed.path)) if parsed.scheme=='file' else Path(urdf).parent/uri
                mesh=trimesh.load_mesh(path,process=False)
                mesh.apply_scale(np.fromstring(node.get('scale','1 1 1'),sep=' '))
            elif geometry.find('box') is not None:
                mesh=trimesh.creation.box(np.fromstring(geometry.find('box').get('size'),sep=' '))
            elif geometry.find('cylinder') is not None:
                node=geometry.find('cylinder')
                mesh=trimesh.creation.cylinder(float(node.get('radius')),float(node.get('length')),sections=64)
            else:
                raise ValueError(f'Unsupported hand geometry: {name}')
            mesh.apply_transform(base_inverse@frames[name]@origin_transform(collision.find('origin')))
            meshes.append(mesh)
    return trimesh.util.concatenate(meshes)


def mesh_frame_report(official_path,urdf=URDF):
    official=trimesh.load_mesh(official_path,process=False)
    actual=open_hand_mesh(urdf)
    distances=np.r_[cKDTree(actual.vertices).query(official.vertices)[0],
                    cKDTree(official.vertices).query(actual.vertices)[0]]
    return dict(official_mesh=str(official_path),official_sha256=hashlib.sha256(Path(official_path).read_bytes()).hexdigest(),
        urdf_sha256=hashlib.sha256(Path(urdf).read_bytes()).hexdigest(),
        comparison='identity transform, no ICP, no fitted translation/rotation/scale',
        official_bounds_m=official.bounds,actual_bounds_m=actual.bounds,
        maximum_bound_difference_mm=float(abs(official.bounds-actual.bounds).max()*1000),
        bidirectional_vertex_nn_mm=dict(zip(('p50','p95','p99','max'),
            np.quantile(distances,[.5,.95,.99,1])*1000)),
        limitation='Vertex NN compares geometry/frame, not physical friction or grasp success')


def recorded_contact_joints(directory,closure):
    directory=Path(directory)
    source=directory/'held_loaded_pair_search.json'
    if 'measured_arm_joints_rad_after_close' in closure:
        q=closure['measured_arm_joints_rad_after_close'];state_source='measured_at_closure_end'
    elif source.exists():
        q=json.loads(source.read_text())['start_joints_rad'];state_source='post_closure_pre_lift_joints'
    elif not closure['closure_control']['accepted']:
        q=json.loads((directory/'physical_failure_state.json').read_text())['measured_arm_joints_rad']
        state_source='failed_empty_closure_before_recovery_joints'
    else:
        raise ValueError('No archived contact-time arm state; do not substitute post-slip joints')
    q=np.asarray(q,dtype=float)
    if q.shape!=(6,) or not np.isfinite(q).all():
        raise ValueError('Invalid archived contact-time arm state')
    return q,state_source


def recorded_case_report(directory):
    from .piper_analytic_ik import inverse_suction_batch
    directory=Path(directory)
    selected=json.loads((directory/'selected_grasp.json').read_text())
    world=json.loads((directory/'planning_world.json').read_text())
    archived_hash=world.get('robot_collision_model',{}).get('robot_urdf_sha256')
    if archived_hash is not None and archived_hash!=hashlib.sha256(URDF.read_bytes()).hexdigest():
        raise ValueError('Archived robot URDF differs from current asset; refuse a mixed-model pose audit')
    closure=json.loads((directory/'closure.json').read_text())
    q,state_source=recorded_contact_joints(directory,closure)
    values=dict(zip(PIPER_ARM_JOINT_NAMES,q));values.update(zip(GRIPPER_JOINTS,closure['finger_q']))
    frames=link_poses(ET.parse(URDF).getroot(),values)
    expected=np.asarray(selected['pose']);actual=frames['graspgen_base']
    result=dict(directory=str(directory),target=selected['target']['name'],state_source=state_source,
        candidate_index=selected['candidate'],selected_score=selected['score'],
        commanded_vs_urdf_encoder_fk=rigid_pose_error(expected,actual))
    w=np.asarray(world['robot_frame_world_m'])
    pads=np.asarray([(w@frames[name])[:3,3] for name in PAD_LINKS])
    measured=np.asarray(closure['physical_pad_centers_world_m'])
    result['urdf_vs_sim_pad_center_errors_mm']=np.linalg.norm(pads-measured,axis=1)*1000
    prediction=Path(selected['perception_predictions'])
    request=json.loads((directory/'request.json').read_text())
    with np.load(prediction,allow_pickle=False) as data:
        scores=data['scores'];result['executed_score_rank_one_based']=int(np.sum(scores>selected['score']))+1
        transform=np.eye(4);extrinsic=request['camera_to_robot']
        transform[:3,:3]=Rotation.from_quat(extrinsic['quaternion_xyzw']).as_matrix()
        transform[:3,3]=extrinsic['translation_m']
        result['camera_to_robot_pose_array_max_abs_error']=float(abs(
            data['poses_robot_m']-transform[None]@data['poses_camera_m']).max())
    with np.load(prediction.parent/'observed_instances.npz',allow_pickle=False) as data:
        from .grasp_scene_candidates import observed_pixel_selection
        points=data['points_robot_m'][observed_pixel_selection(data,selected.get('target_mask_indices'))]
    target=selected['target'];target_pose=np.eye(4)
    target_pose[:3,:3]=Rotation.from_quat(np.asarray(target['quaternion_wxyz'])[[1,2,3,0]]).as_matrix()
    target_pose[:3,3]=target['center']
    sdf=signed_box_distance(points_to_local(points,target_pose),target['dimensions'])
    result['observed_cloud_vs_sim_obb_diagnostic']=dict(points=len(points),
        absolute_distance_mm=dict(zip(('p50','p95','p99'),np.quantile(abs(sdf),[.5,.95,.99])*1000)),
        outside_over_5mm_fraction=float(np.mean(sdf>.005)),
        limitation='OBB is only a diagnostic envelope; this is not mesh-surface error or action input')
    records=json.loads((directory/'candidate_plans.json').read_text())
    pages=[row for row in records if row.get('stage')=='batch_pregrasp_ik']
    evidence=[item for row in pages for item in row['candidate_evidence']]
    if evidence:
        solutions=inverse_suction_batch([item['pregrasp_position_m'] for item in evidence],
            [item['pregrasp_quaternion_wxyz'] for item in evidence],world['arm_q'])
        clear=[n for page in pages for n in page['valid_branches']]
        rank=result['executed_score_rank_one_based']-1
        result['better_ranked_pregrasp_screen']=dict(count=rank,
            within_joint_limits=sum(len(s)>0 for s in solutions[:rank]),
            native_collision_clear=sum(n>0 for n in clear[:rank]),
            first100_within_joint_limits=sum(len(s)>0 for s in solutions[:min(rank,100)]))
    return result


def counterfactual_layout_scan(directory,topk=100):
    """Rigidly move the base in a bounded diagnostic grid, not the grasps."""
    from .piper_analytic_ik import inverse_suction_batch
    directory=Path(directory)
    selected=json.loads((directory/'selected_grasp.json').read_text())
    world=json.loads((directory/'planning_world.json').read_text())
    with np.load(selected['perception_predictions'],allow_pickle=False) as data:
        poses=data['poses_robot_m'][:topk].copy()
    positions=poses[:,:3,3]-.015*poses[:,:3,2]
    old_world=np.asarray(world['robot_frame_world_m'])
    records=[]
    for dx in (-.10,-.05,0.,.05,.10):
        for dy in (-.10,-.05,0.,.05,.10):
            for yaw in (-15.,0.,15.):
                delta=np.array([dx,dy,0.])
                rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()
                p=(positions-delta)@rotation
                r=rotation.T@poses[:,:3,:3]
                quats=Rotation.from_matrix(r).as_quat()[:,[3,0,1,2]]
                reachable=inverse_suction_batch(p,quats,world['arm_q'],return_reachability=True)
                records.append(dict(base_translation_world_m=old_world[:3,:3]@delta,
                    base_yaw_change_deg=yaw,reachable_topk=sum(reachable),topk=len(poses),
                    top1_reachable=bool(reachable[0]),base_translation_old_base_m=delta))
    records.sort(key=lambda row:(-row['reachable_topk'],
        np.linalg.norm(row['base_translation_world_m']),abs(row['base_yaw_change_deg'])))
    baseline=next(row for row in records if row['base_yaw_change_deg']==0. and
        np.all(np.asarray(row['base_translation_old_base_m'])==0.))
    return dict(scope='IK screening only; no collision, support or task-success certification',
        model_world_grasps_unchanged=True,base_height_unchanged=True,
        configurations=len(records),baseline=baseline,best=records[:10])


def equivalent_target_for_mount(targets,current_flange_to_tool,new_flange_to_tool):
    """Virtual original-tool targets for a different PHYSICAL mount experiment."""
    current=np.asarray(current_flange_to_tool);new=np.asarray(new_flange_to_tool)
    rigid_pose_error(current,new)
    targets=np.asarray(targets)
    if targets.ndim!=3 or targets.shape[1:]!=(4,4) or not np.isfinite(targets).all():
        raise ValueError('Expected a finite SE(3) target batch')
    return targets@np.linalg.inv(new)@current


def counterfactual_mount_scan(directory,topk=100):
    from .piper_analytic_ik import inverse_suction_batch
    directory=Path(directory)
    selected=json.loads((directory/'selected_grasp.json').read_text())
    world=json.loads((directory/'planning_world.json').read_text())
    current=np.asarray(json.loads((URDF.parent/'assembly_manifest.json').read_text())['flange_to_graspgen_base'])
    with np.load(selected['perception_predictions'],allow_pickle=False) as data:
        pre=data['poses_robot_m'][:topk].copy()
    pre[:,:3,3]-=.015*pre[:,:3,2]
    records=[]
    for axis,angle in [('z',0),('z',90),('z',-90),('z',180),('x',90),('x',-90),('y',90),('y',-90)]:
        delta=np.eye(4);delta[:3,:3]=Rotation.from_euler(axis,angle,degrees=True).as_matrix()
        mount=current@delta
        virtual=equivalent_target_for_mount(pre,current,mount)
        quaternion=Rotation.from_matrix(virtual[:,:3,:3]).as_quat()[:,[3,0,1,2]]
        reachable=inverse_suction_batch(virtual[:,:3,3],quaternion,world['arm_q'],return_reachability=True)
        records.append(dict(rotation_about_original_tool_axis=axis,angle_deg=angle,
            reachable_topk=sum(reachable),topk=len(pre),top1_reachable=bool(reachable[0]),
            hypothetical_flange_to_tool=mount))
    return dict(scope='hypothetical physical mounting only, NOT a grasp-pose correction',
        model_world_grasps_unchanged=True,robot_base_unchanged=True,
        runtime_urdf_and_cad_unchanged=True,collision_and_contact_not_validated=True,results=records)


def fk_crosscheck(samples=100):
    from .piper_analytic_ik import forward_suction,inverse_suction_batch
    rng=np.random.default_rng(42);limits=np.asarray(list(PIPER_JOINT_LIMITS.values()))
    root=ET.parse(URDF).getroot();errors=[];urdf_poses=[];analytic_poses=[]
    joints=rng.uniform(limits[:,0]+.02,limits[:,1]-.02,size=(samples,6))
    for q in joints:
        urdf=link_poses(root,dict(zip(PIPER_ARM_JOINT_NAMES,q)))['graspgen_base']
        analytic=forward_suction(q)
        errors.append(rigid_pose_error(urdf,analytic));urdf_poses.append(urdf);analytic_poses.append(analytic)
    roundtrips={}
    for name,poses in [('urdf_fk',urdf_poses),('analytic_fk',analytic_poses)]:
        poses=np.asarray(poses);quats=Rotation.from_matrix(poses[:,:3,:3]).as_quat()[:,[3,0,1,2]]
        solutions=inverse_suction_batch(poses[:,:3,3],quats,joints)
        roundtrips[name]=dict(recovered=sum(len(s)>0 for s in solutions),total=samples,
            missing_indices=[i for i,s in enumerate(solutions) if len(s)==0])
    return dict(samples=samples,maximum_position_error_mm=max(e['position_error_mm'] for e in errors),
        maximum_rotation_error_deg=max(e['rotation_error_deg'] for e in errors),ik_roundtrips=roundtrips,
        scope='kinematic consistency only, no collision or task success claim')
