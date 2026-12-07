"""Build the separate cuRobo model from actual gripper collision geometry."""
import json
import math
from pathlib import Path
from urllib.parse import urlparse,unquote
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
import yaml

from isaaclab_pipeline.grasp_asset import ROOT,URDF,DRIVE_JOINT
from isaaclab_pipeline.grasp_clearance_profile import clearance_profile


def configuration_paths(cover_mode,urdf=None,*,clearance='strict'):
    policy=clearance_profile(clearance)
    if cover_mode not in ('aabb','convex-clipped'):
        raise ValueError('Unknown robot collision cover mode')
    urdf=Path(urdf or URDF)
    directory=(ROOT/'isaaclab_pipeline/config' if urdf.parent==ROOT/'robot_assets'
        else urdf.parent/'planner')
    suffix='_convex_clipped' if cover_mode=='convex-clipped' else ''
    if '_SIM_DEMO_' in urdf.stem:
        suffix += '_SIM_DEMO'
    if policy.name!='strict':suffix += '_'+policy.name.replace('-','_')
    return (directory/f'piper_grasp{suffix}.yml',directory/f'piper_grasp{suffix}_spheres.yml',
        urdf.parent/f'planner_config{suffix}_manifest.json')


def cover_box(low,high,spacing=.018):
    low,high=np.asarray(low),np.asarray(high)
    counts=np.maximum(1,np.ceil((high-low)/spacing).astype(int))
    widths=(high-low)/counts
    axes=[np.linspace(a+w/2,b-w/2,n) for a,b,w,n in zip(low,high,widths,counts)]
    centers=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    radius=float(np.linalg.norm(widths)*.5+.001)
    return [dict(center=p.tolist(),radius=radius) for p in centers]


def build(cover_mode='aabb',*,clearance='strict'):
    policy=clearance_profile(clearance)
    if cover_mode not in ('aabb','convex-clipped'):
        raise ValueError('Unknown robot collision cover mode')
    from isaaclab_pipeline.grasp_asset import origin_transform
    root=ET.parse(URDF).getroot()
    original=yaml.safe_load((ROOT/'isaaclab_pipeline/config/piper_suction_spheres.yml').read_text())['collision_spheres']
    spheres={name:original[name] for name in (f'link{i}' for i in range(1,7))};mesh_reports=[]
    for link in root.findall('link'):
        name=link.get('name')
        if name in spheres or name in ('base_link','base_footprint','grasp_tcp','graspgen_base','rq_robotiq_base_link'):
            continue
        cover=[]
        for collision in link.findall('collision'):
            t=origin_transform(collision.find('origin'));g=collision.find('geometry')
            mesh=g.find('mesh');box=g.find('box');cylinder=g.find('cylinder')
            if mesh is not None:
                path=unquote(urlparse(mesh.get('filename')).path)
                points=trimesh.load_mesh(path).vertices*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
            elif box is not None:
                half=np.fromstring(box.get('size'),sep=' ')*.5
                points=trimesh.creation.box(half*2).vertices
            elif cylinder is not None:
                r=float(cylinder.get('radius'));h=float(cylinder.get('length'))
                points=trimesh.creation.cylinder(r,h).vertices
            else:
                raise ValueError(f'Unsupported collision geometry: {name}')
            # One layer through the thin pad normal avoids wasting most of
            # the native sphere budget on thickness while refining its face.
            spacing=np.asarray([.003,.0032,.008]) if name.endswith('_finger_pad') else (
                .012 if name.endswith('_inner_finger') else .018)
            # Tile the geometry frame BEFORE its collision-origin rotation.
            # A link-frame AABB unnecessarily inflates oblique thin pads.
            if cover_mode=='convex-clipped' and mesh is not None:
                from .grasp_robot_collision_cover import convex_cell_spheres
                cells,geometry_report=convex_cell_spheres(points,spacing=spacing)
                mesh_reports.append(dict(link=name,**geometry_report))
            else:
                cells=cover_box(points.min(0),points.max(0),spacing=spacing)
            for cell in cells:
                cell['center']=(t[:3,:3]@np.asarray(cell['center'])+t[:3,3]).tolist()
            cover.extend(cells)
        if cover:
            spheres[name]=cover
    # Attached payload has its own reserved slots on the fixed grasp base.
    spheres['graspgen_base']=[dict(center=[0.,0.,0.],radius=.001)]
    if sum(len(value) for value in spheres.values())+127>=1024:
        raise ValueError('Collision cover exceeds native cuRobo sphere capacity, including payload slots')
    config=yaml.safe_load((ROOT/'isaaclab_pipeline/config/piper_suction.yml').read_text())
    k=config['robot_cfg']['kinematics']
    suffix='_convex_clipped' if cover_mode=='convex-clipped' else ''
    target,sphere_path,manifest=configuration_paths(cover_mode,clearance=clearance)
    target.parent.mkdir(parents=True,exist_ok=True)
    k.update(urdf_path=str(URDF),asset_root_path=str(ROOT/'robot_assets'),ee_link='graspgen_base',
        collision_link_names=list(spheres),link_names=list(spheres),extra_collision_spheres={'graspgen_base':128},
        collision_spheres=str(sphere_path),
        lock_joints={DRIVE_JOINT:0.})
    ignored={name:set() for name in spheres}
    old=yaml.safe_load((ROOT/'isaaclab_pipeline/config/piper_suction.yml').read_text())['robot_cfg']['kinematics']['self_collision_ignore']
    for name,others in old.items():
        if name in ignored:
            ignored[name].update(n for n in others if n in ignored)
    hand={name for name in spheres if name.startswith('rq_')}
    # graspgen_base contains the reserved payload spheres, not mount geometry.
    mount={'link6','adapter_link','coupling_link','rq_robotiq_140_base_link'}
    for group in (hand,mount):
        for name in group:
            if name in ignored:
                ignored[name].update(group-{name})
    for name in ('adapter_link','coupling_link','rq_robotiq_140_base_link'):
        ignored[name].add('link5');ignored['link5'].add(name)
    # The carried carton intentionally contacts the distal gripping fingers.
    # It must still be checked against the palm, knuckles and robot arm.
    for name in ('rq_left_inner_finger','rq_right_inner_finger',
                 'rq_left_inner_finger_pad','rq_right_inner_finger_pad'):
        if name in ignored:
            ignored['graspgen_base'].add(name);ignored[name].add('graspgen_base')
    k['self_collision_ignore']={name:sorted(values) for name,values in ignored.items()}
    k['self_collision_buffer']={name:0. for name in spheres}
    k['collision_sphere_buffer']=policy.sphere_buffer_m
    config['robot']='Piper_Robotiq_2F140_GraspGen'
    target.write_text(yaml.safe_dump(config,sort_keys=False))
    sphere_path.write_text(yaml.safe_dump(dict(collision_spheres=spheres),sort_keys=False))
    report=dict(config=str(target),links=len(spheres),sphere_count=sum(len(x) for x in spheres.values()),
        cover_policy=('Conservative convex-hull/cell-intersection spheres for source meshes; primitives and arm unchanged'
            if cover_mode=='convex-clipped' else
            'Conservative AABB cell spheres for each actual gripper collision geometry; arm cover unchanged'),
        distal_finger_cell_m=.012,pad_cell_spacing_xyz_m=[.003,.0032,.008],
        locked_gripper_q=0.,gripper_pose_must_update_before_closed_hand_plans=True,
        extra_attached_object_spheres=128,physics_joint_dimensions_unchanged=True,
        cover_mode=cover_mode,mesh_cover_reports=mesh_reports,native_collision_buffer_m=policy.sphere_buffer_m,
        clearance_profile=policy.report())
    manifest.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return target


if __name__=='__main__':
    build()
