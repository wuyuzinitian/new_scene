"""Conservative source-hull refinement of pad/target broad-phase rejection."""
import hashlib
import os
from pathlib import Path
from urllib.parse import unquote,urlparse
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

from .grasp_asset import URDF,DRIVE_JOINT,PAD_LINKS,link_poses,origin_transform
from .geometry import quat_wxyz_to_matrix
from .grasp_sphere_depths import sphere_box_depths,warm_sphere_depths


class ConvexSeparationProbe:
    """Conservative convex/box SAT clearance, including edge cross-product axes."""
    def __init__(self,vertices):
        vertices=np.asarray(vertices,dtype=float)
        if vertices.ndim!=2 or vertices.shape[1]!=3 or not np.isfinite(vertices).all():
            raise ValueError('Finite source vertices required')
        hull=ConvexHull(vertices)
        self.vertices=vertices[hull.vertices]
        indices=np.full(len(vertices),-1,dtype=np.int64)
        indices[hull.vertices]=np.arange(len(hull.vertices))
        self.triangles=indices[hull.simplices].copy()
        faces=self.vertices[self.triangles]
        inward=np.einsum('ij,ij->i',np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0]),
            hull.equations[:,:3])<0.
        self.triangles[inward]=self.triangles[inward][:,[0,2,1]]
        self.axes=hull.equations[:,:3]
        self.offsets=hull.equations[:,3]
        self.box_signs=np.asarray([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
        projections=self.vertices@self.axes.T
        self.low=projections.min(axis=0);self.high=projections.max(axis=0)
        self.vertex_low=self.vertices.min(axis=0);self.vertex_high=self.vertices.max(axis=0)
        triangles=hull.simplices
        pairs=np.unique(np.sort(np.concatenate((triangles[:,[0,1]],triangles[:,[1,2]],
            triangles[:,[2,0]])),axis=1),axis=0)
        edges=vertices[pairs[:,1]]-vertices[pairs[:,0]]
        lengths=np.linalg.norm(edges,axis=1)
        edges=edges[lengths>1e-12]/lengths[lengths>1e-12,None]
        signs=np.sign(edges[np.arange(len(edges)),np.argmax(abs(edges),axis=1)])
        edges*=signs[:,None]
        _,unique=np.unique(np.round(edges,10),axis=0,return_index=True)
        self.edges=edges[unique]
        for value in (self.vertices,self.triangles,self.axes,self.offsets,self.box_signs,self.low,self.high,
                      self.vertex_low,self.vertex_high,self.edges):value.setflags(write=False)

    def sufficient_gap(self,center,rotation,dimensions,*,minimum_gap_m=0.):
        center=np.asarray(center,dtype=float);rotation=np.asarray(rotation,dtype=float)
        half=np.asarray(dimensions,dtype=float)*.5
        if (center.shape!=(3,) or rotation.shape!=(3,3) or half.shape!=(3,)
                or not all(np.isfinite(value).all() for value in (center,rotation,half))
                or not np.isfinite(minimum_gap_m) or minimum_gap_m<0.
                or np.any(half<=0.) or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
                or not np.isclose(np.linalg.det(rotation),1.,atol=1e-7)):
            raise ValueError('Expected a finite proper box pose and positive dimensions')
        mid=self.axes@center;radius=np.abs(self.axes@rotation)@half
        hull_axis_gap=np.maximum(self.low-mid-radius,mid-radius-self.high).max()
        projections=self.vertices@rotation
        mid=center@rotation
        box_axis_gap=np.maximum(projections.min(0)-mid-half,mid-half-projections.max(0)).max()
        gap=float(max(hull_axis_gap,box_axis_gap))
        if gap>=minimum_gap_m:return gap
        # An actual shared point proves overlap. Avoid testing thousands of
        # edge axes for an already intersecting pad; near-separated cases
        # still use the unchanged complete SAT below.
        if np.any(np.all(abs(projections-mid)<=half,axis=1)):
            return min(gap,0.)
        corners=center+(self.box_signs*half)@rotation.T
        if np.any(np.all(corners@self.axes.T+self.offsets<=0.,axis=1)):
            return min(gap,0.)
        from .grasp_convex_distance import NATIVE_DISTANCE_TOLERANCE_M,native_distance_and_support_gap
        native=native_distance_and_support_gap(self,box_probe(half*2.),center,rotation)
        if native is not None:
            distance,support=native
            if support>=minimum_gap_m:return max(gap,support)
            if distance+NATIVE_DISTANCE_TOLERANCE_M<minimum_gap_m:return max(gap,support)
        axes=np.cross(self.edges[:,None,:],rotation.T[None,:,:]).reshape(-1,3)
        lengths=np.linalg.norm(axes,axis=1)
        axes=axes[lengths>1e-10]/lengths[lengths>1e-10,None]
        if not len(axes):return gap
        # Extra triangulation diagonals are harmless: positive separation on
        # ANY projected axis proves a gap. Retain all real hull edges too.
        for start in range(0,len(axes),256):
            batch=axes[start:start+256]
            projected=self.vertices@batch.T
            mid=batch@center;radius=np.abs(batch@rotation)@half
            edge_gap=np.maximum(projected.min(0)-mid-radius,mid-radius-projected.max(0)).max()
            gap=max(gap,float(edge_gap))
            if gap>=minimum_gap_m:break
        return gap

    def sufficient_convex_gap(self,other,center,rotation,*,minimum_gap_m=0.):
        """A positive projected gap certifies separation of both source hulls."""
        center=np.asarray(center,dtype=float);rotation=np.asarray(rotation,dtype=float)
        if (not isinstance(other,ConvexSeparationProbe) or center.shape!=(3,) or rotation.shape!=(3,3)
                or not np.isfinite(center).all() or not np.isfinite(rotation).all()
                or not np.isfinite(minimum_gap_m) or minimum_gap_m<0.
                or not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-7)
                or not np.isclose(np.linalg.det(rotation),1.,atol=1e-7)):
            raise ValueError('Convex separation requires finite proper relative pose and nonnegative margin')
        vertices=other.vertices@rotation.T+center
        # Any projected positive gap is a separation certificate. Three
        # coordinate axes reject distant parcels before the full hull axes.
        coordinate_gap=float(np.maximum(self.vertices.min(0)-vertices.max(0),
            vertices.min(0)-self.vertices.max(0)).max())
        if coordinate_gap>=minimum_gap_m:return coordinate_gap
        from .grasp_convex_distance import native_support_gap
        native=native_support_gap(self,other,center,rotation)
        if native is not None and native>=minimum_gap_m:return native
        def projected_gap(axes):
            gap=-np.inf
            for start in range(0,len(axes),256):
                batch=axes[start:start+256]
                a=self.vertices@batch.T;b=vertices@batch.T
                gap=max(gap,float(np.maximum(a.min(0)-b.max(0),b.min(0)-a.max(0)).max()))
                if gap>=minimum_gap_m:break
            return gap

        # Face axes reuse each hull's cached projections onto its own normals.
        own=vertices@self.axes.T
        axes=other.axes@rotation.T;shift=axes@center
        mine=self.vertices@axes.T
        gap=float(max(np.maximum(self.low-own.max(0),own.min(0)-self.high).max(),
            np.maximum(mine.min(0)-other.high-shift,other.low+shift-mine.max(0)).max()))
        if gap>=minimum_gap_m:return gap
        if (np.any(np.all(own+self.offsets<=0.,axis=1)) or
                np.any(np.all(((self.vertices-center)@rotation)@other.axes.T+other.offsets<=0.,axis=1))):
            return min(gap,0.)
        if native is not None:return max(gap,native)
        axes=np.cross(self.edges[:,None,:],(other.edges@rotation.T)[None,:,:]).reshape(-1,3)
        lengths=np.linalg.norm(axes,axis=1)
        axes=axes[lengths>1e-10]/lengths[lengths>1e-10,None]
        return max(gap,projected_gap(axes)) if len(axes) else gap

    def sufficient_gaps(self,centers,rotations,dimensions,*,minimum_gap_m=0.,resolve=True):
        """Batch the common face-axis SAT; retain full scalar SAT near edges."""
        centers=np.asarray(centers,dtype=float);rotations=np.asarray(rotations,dtype=float)
        dimensions=np.asarray(dimensions,dtype=float)
        count=len(centers)
        if (centers.shape!=(count,3) or rotations.shape!=(count,3,3) or dimensions.shape!=(3,)
                or not all(np.isfinite(value).all() for value in (centers,rotations,dimensions))
                or np.any(dimensions<=0.) or not np.isfinite(minimum_gap_m) or minimum_gap_m<0.
                or not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-7)
                or not np.allclose(np.linalg.det(rotations),1.,atol=1e-7)):
            raise ValueError('Expected finite proper box poses and positive dimensions')
        gaps=np.empty(count)
        half=dimensions*.5
        if os.environ.get('GRASP_PAD_AABB_CERTIFICATE','0')=='1':
            extent=np.abs(rotations)@half
            lower=np.maximum(self.vertex_low-centers-extent,
                centers-extent-self.vertex_high).max(axis=1)
            # Both AABBs contain their complete source geometry. A separating
            # coordinate plane is a clearance certificate, not sparse sampling.
            # Ambiguous/near-margin batches retain the original full SAT.
            if np.all(lower>=minimum_gap_m+1e-12):return lower
        for first in range(0,count,128):
            last=min(first+128,count)
            center=centers[first:last];rotation=rotations[first:last]
            mid=center@self.axes.T
            radius=np.abs(np.matmul(self.axes,rotation))@half
            face=np.maximum(self.low-mid-radius,mid-radius-self.high).max(axis=1)
            projections=np.matmul(self.vertices,rotation)
            mid=np.matmul(center[:,None,:],rotation)[:,0]
            box=np.maximum(projections.min(1)-mid-half,mid-half-projections.max(1)).max(axis=1)
            gap=np.maximum(face,box)
            if not resolve:
                gaps[first:last]=gap
                continue
            pending=np.flatnonzero(gap<minimum_gap_m)
            if not len(pending):
                gaps[first:last]=gap
                continue
            # A shared vertex or corner proves overlap without edge SAT.
            shared_vertex=np.any(np.all(abs(projections[pending]-mid[pending,None])<=half,axis=2),axis=1)
            corners=center[pending,None]+(self.box_signs*half)@rotation[pending].transpose(0,2,1)
            shared_corner=np.any(np.all(corners@self.axes.T+self.offsets<=0.,axis=2),axis=1)
            unresolved=pending[~shared_vertex&~shared_corner]
            for local in unresolved:
                gap[local]=self.sufficient_gap(center[local],rotation[local],dimensions,
                    minimum_gap_m=minimum_gap_m)
            gaps[first:last]=gap
        return gaps

    def sufficient_convex_gaps(self,other,centers,rotations,*,minimum_gap_m=0.,resolve=True):
        """Batch only separating coordinate certificates; fully check the rest."""
        centers=np.asarray(centers,dtype=float);rotations=np.asarray(rotations,dtype=float)
        count=len(centers)
        if (not isinstance(other,ConvexSeparationProbe) or centers.shape!=(count,3)
                or rotations.shape!=(count,3,3) or not np.isfinite(centers).all()
                or not np.isfinite(rotations).all() or not np.isfinite(minimum_gap_m)
                or minimum_gap_m<0. or
                not np.allclose(rotations.transpose(0,2,1)@rotations,np.eye(3),atol=1e-7)
                or not np.allclose(np.linalg.det(rotations),1.,atol=1e-7)):
            raise ValueError('Convex separation requires finite proper poses and nonnegative margin')
        result=np.empty(count);low=self.vertices.min(0);high=self.vertices.max(0)
        for first in range(0,count,32):
            last=min(first+32,count)
            vertices=other.vertices@rotations[first:last].transpose(0,2,1)+centers[first:last,None]
            gaps=np.maximum(low-vertices.max(1),vertices.min(1)-high).max(axis=1)
            for index in (np.flatnonzero(gaps<minimum_gap_m) if resolve else []):
                gaps[index]=self.sufficient_convex_gap(other,centers[first+index],rotations[first+index],
                    minimum_gap_m=minimum_gap_m)
            result[first:last]=gaps
        return result


_BOX_PROBES={}


def box_probe(dimensions):
    key=tuple(float(value) for value in dimensions)
    probe=_BOX_PROBES.get(key)
    if probe is None:
        signs=np.asarray([[x,y,z] for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)])
        probe=_BOX_PROBES[key]=ConvexSeparationProbe(signs*np.asarray(key))
    return probe


class SourceHullPadRefiner:
    def __init__(self,planner,hand,assets,*,minimum_gap_m=None,refine_neighbors=False,clearance='strict'):
        from .grasp_clearance_profile import clearance_profile
        self.clearance_profile=clearance_profile(clearance)
        if minimum_gap_m is None:minimum_gap_m=self.clearance_profile.target_gap_m
        warm_sphere_depths()
        if not np.isfinite(minimum_gap_m) or minimum_gap_m<0.:
            raise ValueError('Nonnegative pad/target clearance required')
        provenance=planner.model_provenance
        path=Path(provenance['robot_urdf'])
        if path.resolve()!=URDF.resolve() or hashlib.sha256(path.read_bytes()).hexdigest()!=provenance['robot_urdf_sha256']:
            raise ValueError('Pad refinement requires the actual recorded grasp URDF')
        self.planner=planner;self.hand=hand;self.root=ET.parse(path).getroot()
        from .grasp_batch_fk import BatchLinkPoses
        self.batch_link_poses=BatchLinkPoses(self.root)
        self.minimum_gap_m=float(minimum_gap_m);self.target=None
        self.refine_neighbors=bool(refine_neighbors)
        self.scene_targets=[]
        self.neighbor_gap_m=self.minimum_gap_m
        if self.refine_neighbors:
            import yaml
            config_path=Path(provenance['robot_config'])
            if hashlib.sha256(config_path.read_bytes()).hexdigest()!=provenance['robot_config_sha256']:
                raise ValueError('Scene pad refinement requires the actual recorded collision config')
            buffer=yaml.safe_load(config_path.read_text())['robot_cfg']['kinematics']['collision_sphere_buffer']
            if not np.isscalar(buffer) or not np.isfinite(buffer) or buffer<0.:
                raise ValueError('Scene pad refinement requires a finite scalar native sphere buffer')
            self.neighbor_gap_m=max(self.minimum_gap_m,float(buffer))
        self.hulls={}
        for index,asset in enumerate(assets):
            vertices=np.asarray(trimesh.load_mesh(asset.obj_path).vertices,dtype=float)*.001*np.asarray(asset.dimension_scale)
            vertices-=np.asarray(asset.mesh_center_m)
            if not np.allclose(np.ptp(vertices,axis=0),asset.dimensions_m,atol=1e-6,rtol=0.):
                raise ValueError('Refinement mesh differs from physical parcel dimensions')
            self.hulls[index]=ConvexSeparationProbe(vertices)
        self.pad_boxes=[]
        for name in PAD_LINKS:
            collisions=self.root.findall(f'link[@name="{name}"]/collision')
            if len(collisions)!=1 or collisions[0].find('geometry/box') is None:
                raise ValueError('Refinement requires the actual source pad boxes')
            collision=collisions[0]
            self.pad_boxes.append((name,origin_transform(collision.find('origin')),
                np.fromstring(collision.find('geometry/box').get('size'),sep=' ')))
        self.stats=dict(queried_invalid_states=0,other_native_clear_states=0,refined_clear_states=0)
        self.rigid_link_refinement_policy='source_gripper_hull_native_buffer_v1'
        self.loaded_payload_refinement_policy='source_payload_hull_native_buffer_v1'
        self.loaded_hand_refinement_policy='source_loaded_hand_hull_endpoint_exit_v2'

    def clear(self):
        self.target=None

    def endpoint_link_separation(self,obstacle,joint_names,joints,link_index,extra_gap_m):
        """Positive source-hand clearance beyond the unchanged native margin."""
        if not self.refine_neighbors:return None
        config=self.planner.motion_gen.kinematics.kinematics_config
        matches=[name for name,index in config.link_name_to_idx_map.items() if int(index)==link_index]
        if len(matches)!=1 or not matches[0].startswith('rq_'):return None
        if not np.isfinite(extra_gap_m) or extra_gap_m<0.:
            raise ValueError('Finite nonnegative endpoint gap required')
        required=self.neighbor_gap_m+extra_gap_m
        locked=config.lock_jointstate
        angle=float(locked.position.reshape(-1)[locked.joint_names.index(DRIVE_JOINT)].detach().cpu())
        name=matches[0]
        if name not in PAD_LINKS:
            proof=self.opening_link_separation(obstacle,joint_names,joints,[angle],link_index,
                minimum_gap_m=required)
            if not proof or not proof['passed']:return None
            gap=min(row['separating_gap_m'] for row in proof['samples'])
        else:
            targets=[target for target in self.scene_targets if target['name']==obstacle['name']]
            if len(targets)!=1:return None
            target=targets[0]
            if (not np.array_equal(target['native_dimensions'],obstacle['dimensions']) or
                    not np.array_equal(target['native_inverse'],obstacle['inverse_pose'])):return None
            frame=link_poses(self.root,{**dict(zip(joint_names,joints)),DRIVE_JOINT:angle})[name]
            _,origin,size=next(row for row in self.pad_boxes if row[0]==name)
            pose=frame@origin
            gap=self.hulls[target['index']].sufficient_gap(target['rotation'].T@(pose[:3,3]-target['center']),
                target['rotation'].T@pose[:3,:3],size,minimum_gap_m=required)
            if gap<required:return None
        return dict(passed=True,link=name,obstacle=obstacle['name'],source_gap_lower_bound_m=float(gap),
            native_margin_m=self.neighbor_gap_m,certified_extra_gap_m=float(gap-self.neighbor_gap_m),
            required_extra_gap_m=float(extra_gap_m))

    def opening_link_separation(self,obstacle,joint_names,joints,angles,link_index,*,minimum_gap_m=None,frames=None):
        """Sampled noncontact gripper-link proof; never exempts a real collision."""
        if not self.refine_neighbors:return None
        config=self.planner.motion_gen.kinematics.kinematics_config
        matches=[name for name,index in config.link_name_to_idx_map.items() if int(index)==link_index]
        if len(matches)!=1 or not matches[0].startswith('rq_'):return None
        name=matches[0]
        if name in PAD_LINKS:return None
        targets=[target for target in self.scene_targets if target['name']==obstacle['name']]
        if len(targets)!=1:return None
        target=targets[0]
        if (not np.array_equal(target['native_dimensions'],obstacle['dimensions']) or
                not np.array_equal(target['native_inverse'],obstacle['inverse_pose'])):
            return None
        if not hasattr(self,'opening_link_hulls'):
            import yaml
            provenance=self.planner.model_provenance;path=Path(provenance['robot_config'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=provenance['robot_config_sha256']:
                raise ValueError('Opening refinement collision config changed')
            margin=yaml.safe_load(path.read_text())['robot_cfg']['kinematics']['collision_sphere_buffer']
            if not np.isscalar(margin) or not np.isfinite(margin) or margin<0.:
                raise ValueError('Opening refinement needs the unchanged native collision buffer')
            self.opening_link_gap_m=max(float(margin),self.minimum_gap_m)
            self.opening_link_hulls={}
        if name not in self.opening_link_hulls:
            geometries=[]
            for collision in self.root.findall(f'link[@name="{name}"]/collision'):
                mesh=collision.find('geometry/mesh')
                if mesh is None:return None
                uri=urlparse(mesh.get('filename'))
                if uri.scheme!='file':return None
                vertices=np.asarray(trimesh.load_mesh(Path(unquote(uri.path)),process=False).vertices,dtype=float)
                vertices*=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                geometries.append((origin_transform(collision.find('origin')),ConvexSeparationProbe(vertices)))
            if not geometries:return None
            self.opening_link_hulls[name]=geometries
        required=self.opening_link_gap_m
        if minimum_gap_m is not None:
            if not np.isfinite(minimum_gap_m) or minimum_gap_m<0.:
                raise ValueError('Finite nonnegative extra source-hull clearance required')
            required=max(required,float(minimum_gap_m))
        rows=[]
        for angle in angles:
            frame=(frames[name] if frames is not None and len(angles)==1 else
                link_poses(self.root,{**dict(zip(joint_names,joints)),DRIVE_JOINT:float(angle)})[name])
            for origin,hull in self.opening_link_hulls[name]:
                pose=frame@origin
                center=target['rotation'].T@(pose[:3,3]-target['center'])
                rotation=target['rotation'].T@pose[:3,:3]
                gap=self.hulls[target['index']].sufficient_convex_gap(hull,center,rotation,
                    minimum_gap_m=required)
                rows.append(dict(angle_rad=float(angle),separating_gap_m=gap))
                if gap<required:
                    return dict(passed=False,link=name,obstacle=obstacle['name'],samples=rows,
                        minimum_gap_m=required)
        return dict(passed=bool(rows),link=name,obstacle=obstacle['name'],samples=rows,
            minimum_gap_m=required,
            scope='Source convex hull clearance at supplied joint/hand samples; no physical contact exemption')

    def set_target(self,target):
        self.target=None
        self.target=self._bind(target)

    def _bind(self,target):
        index=int(target['index']);name=target['name']
        if index not in self.hulls:raise ValueError('Missing complete source hull')
        checker=self.planner.motion_gen.world_collision
        names=list(checker._env_obbs_names[0]);matches=[i for i,value in enumerate(names) if value==name]
        if len(matches)!=1:raise ValueError('Refinement requires one native target identity')
        location=matches[0]
        dimensions,inverse,enabled=[a[0].detach().cpu().numpy().copy() for a in checker._cube_tensor_list]
        if not enabled[location]:raise ValueError('Refinement target must be enabled')
        rotation=quat_wxyz_to_matrix(target['quaternion_wxyz']);center=np.asarray(target['center'],dtype=float)
        inv_rotation=Rotation.from_quat(inverse[location][[4,5,6,3]]).as_matrix()
        points=(self.hulls[index].vertices@rotation.T+center)@inv_rotation.T+inverse[location][:3]
        if np.any(abs(points)>dimensions[location][:3]/2+1e-5):
            raise ValueError('Source hull is outside the synchronized conservative native target')
        return dict(index=index,name=name,rotation=rotation,center=center.copy(),
            native_dimensions=dimensions[location].copy(),native_inverse=inverse[location].copy())

    def refresh(self,boxes):
        if getattr(self,'refine_neighbors',False):
            self.scene_targets=[]
            self.scene_targets=[self._bind(box) for box in boxes]
        if self.target is None:return
        matches=[box for box in boxes if box['index']==self.target['index']]
        if len(matches)!=1:raise ValueError('Active refinement target disappeared')
        self.set_target(matches[0])

    def __call__(self,joint_names,positions):
        rows=np.asarray(positions,dtype=float)
        if rows.ndim!=2 or rows.shape[1]!=len(joint_names) or not np.isfinite(rows).all():
            raise ValueError('Finite refinement states required')
        result=np.zeros(len(rows),dtype=bool)
        target=self.target
        if getattr(self.planner,'_attached_payload_box',None) is not None:
            from .grasp_loaded_hull import refine_native_states
            return refine_native_states(self,joint_names,rows)
        if target is None and not getattr(self,'refine_neighbors',False):return result
        targets=self.scene_targets if getattr(self,'refine_neighbors',False) else [target]
        result=self._refine_bound_targets(joint_names,rows,targets)
        self.last_refinement=dict(positions=rows.copy(),clear=result.copy(),
            rejections=getattr(self,'last_rejections',[]))
        return result

    def _refine_bound_targets(self,joint_names,rows,targets):
        """Refine hand/parcel pairs; preserve native arm/world/self constraints."""
        result=np.zeros(len(rows),dtype=bool)
        target_name=self.target['name'] if self.target is not None else None
        rejections=[];self.last_rejections=[]
        checker=self.planner.motion_gen.world_collision
        names=list(checker._env_obbs_names[0])
        dimensions,poses,enabled=[a[0].detach().cpu().numpy().copy() for a in checker._cube_tensor_list]
        active=[]
        for target in targets:
            matches=[i for i,name in enumerate(names) if name==target['name']]
            if len(matches)!=1:return result
            index=matches[0]
            if (not np.array_equal(dimensions[index],target['native_dimensions']) or
                    not np.array_equal(poses[index],target['native_inverse'])):
                return result
            if enabled[index]:active.append((index,target))
        # The recursive native call below has all these pairs disabled. No
        # active entries means no refinement, rather than recursively checking.
        if not active:return result
        self.stats['queried_invalid_states']+=len(rows)
        previous=[(target['name'],bool(enabled[index])) for index,target in active]
        self.planner.set_obstacle_states([(name,False) for name,_ in previous])
        try:
            other=np.asarray(self.planner.check_states(joint_names,rows),dtype=bool)
        finally:
            self.planner.set_obstacle_states(previous)
        candidates=np.flatnonzero(other)
        if not len(candidates):return result
        order=[joint_names.index(name) for name in self.planner.joint_names]
        state=self.planner.tensor_args.to_device(np.ascontiguousarray(rows[candidates][:,order]))
        config=self.planner.motion_gen.kinematics.kinematics_config
        spheres=self.planner.motion_gen.kinematics.get_state(state).get_link_spheres().detach().cpu().numpy()
        links=config.link_sphere_idx_map.detach().cpu().numpy()
        pads=np.isin(links,[int(config.link_name_to_idx_map[name]) for name in PAD_LINKS])
        rigid=np.isin(links,[int(index) for name,index in config.link_name_to_idx_map.items()
            if name.startswith('rq_') and name not in PAD_LINKS])
        valid=np.ones(len(candidates),dtype=bool);pad_overlaps=[];rigid_overlaps=[]
        for index,target in active:
            depths=sphere_box_depths(spheres,poses[index],dimensions[index])
            valid&=~np.any(depths[:,~pads&~rigid]>0.,axis=1)
            pad_overlaps.append(np.any(depths[:,pads]>0.,axis=1))
            rigid_overlaps.append(depths[:,rigid]>0.)
        self.stats['other_native_clear_states']+=int(valid.sum())
        locked=config.lock_jointstate
        angle=float(locked.position.reshape(-1)[locked.joint_names.index(DRIVE_JOINT)].detach().cpu())
        batch_fk=getattr(self,'batch_link_poses',None)
        batch_frames=(batch_fk(joint_names,rows[candidates],{DRIVE_JOINT:angle})
            if batch_fk is not None else None)
        pad_gaps={}
        if batch_frames is not None:
            for (_,target),overlaps,metal in zip(active,pad_overlaps,rigid_overlaps):
                indices=np.flatnonzero(valid & ((target['name']==target_name)|overlaps|metal.any(axis=1)))
                if not len(indices):continue
                gap=self.minimum_gap_m if target['name']==target_name else self.neighbor_gap_m
                for name,origin,size in self.pad_boxes:
                    poses=batch_frames[name][indices]@origin
                    centers=(poses[:,:3,3]-target['center'])@target['rotation']
                    rotations=target['rotation'].T@poses[:,:3,:3]
                    measured=self.hulls[target['index']].sufficient_gaps(centers,rotations,size,
                        minimum_gap_m=gap)
                    values=np.full(len(candidates),np.inf);values[indices]=measured
                    pad_gaps[target['name'],name]=values
        for local_index in np.flatnonzero(valid):
            row_index=candidates[local_index]
            frames=None;clear=True
            for (_,target),overlaps,metal in zip(active,pad_overlaps,rigid_overlaps):
                if target['name']!=target_name and not overlaps[local_index] and not metal[local_index].any():continue
                if frames is None:
                    frames=({name:values[local_index] for name,values in batch_frames.items()}
                        if batch_frames is not None else link_poses(self.root,
                            {**dict(zip(joint_names,rows[row_index])),DRIVE_JOINT:angle}))
                for link in np.unique(links[rigid][metal[local_index]]):
                    obstacle=dict(name=target['name'],dimensions=target['native_dimensions'],
                        inverse_pose=target['native_inverse'])
                    proof=self.opening_link_separation(obstacle,joint_names,rows[row_index],[angle],int(link),frames=frames)
                    if not proof or not proof['passed']:
                        if len(rejections)<8:
                            rejections.append(dict(state_index=int(row_index),obstacle=target['name'],
                                link_index=int(link),rigid_link_clearance=proof))
                        clear=False;break
                    self.stats['rigid_link_refined_clear_pairs']=self.stats.get('rigid_link_refined_clear_pairs',0)+1
                if not clear:break
                # Keep the target contact margin and the recorded native
                # gripper collision buffer for neighboring parcels.
                gap=self.minimum_gap_m if target['name']==target_name else self.neighbor_gap_m
                hull=self.hulls[target['index']]
                for name,origin,size in self.pad_boxes:
                    pose=frames[name]@origin
                    center=target['rotation'].T@(pose[:3,3]-target['center'])
                    rotation=target['rotation'].T@pose[:3,:3]
                    measured=(pad_gaps[target['name'],name][local_index] if batch_frames is not None
                        else hull.sufficient_gap(center,rotation,size,minimum_gap_m=gap))
                    if measured<gap:
                        if len(rejections)<8:
                            rejections.append(dict(state_index=int(row_index),obstacle=target['name'],
                                link=name,gap_m=measured,minimum_gap_m=gap))
                        clear=False;break
                if not clear:break
            result[row_index]=clear
        self.stats['refined_clear_states']+=int(result.sum())
        self.last_rejections=rejections
        return result
