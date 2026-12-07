"""Deployment-compatible robot self geometry from URDF and measured joints."""
import hashlib
from itertools import product
from pathlib import Path
from urllib.parse import unquote,urlparse
import xml.etree.ElementTree as ET
import numpy as np
import trimesh
from .geometry import matrix_to_quat_wxyz
from .grasp_asset import origin_transform,link_poses


def observed_payload_geometry(points_robot_m,tool_pose_robot_m,padding_m=.005):
    """Bind the visible RGB-D payload envelope to the measured tool frame."""
    points=np.asarray(points_robot_m,dtype=float);tool=np.asarray(tool_pose_robot_m,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=3 or len(points)<4 or tool.shape!=(4,4) or
            not np.isfinite(points).all() or not np.isfinite(tool).all() or
            not np.isfinite(padding_m) or padding_m<0.):
        raise ValueError('Invalid observed payload geometry')
    if not np.allclose(tool[:3,:3].T@tool[:3,:3],np.eye(3),atol=1e-6):
        raise ValueError('Payload tool rotation is not orthonormal')
    local=(points-tool[:3,3])@tool[:3,:3]
    low=local.min(0)-padding_m;high=local.max(0)+padding_m
    return dict(center_ee=((low+high)/2).tolist(),dimensions=(high-low).tolist(),
        corners_ee=np.asarray(list(product(*zip(low,high)))).tolist(),
        capture_start_tcp_m=tool[:3,3].tolist(),
        source='selected_instance_rgbd_points_and_measured_encoder_fk',
        scope='visible_envelope_only_not_full_hidden_object_geometry',padding_m=padding_m)


class RobotSelfGeometry:
    def __init__(self,urdf):
        self.path=Path(urdf);self.root=ET.parse(self.path).getroot()
        self.urdf_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.bounds={};meshes={};corners=np.asarray(list(product((-1.,1.),repeat=3)))
        for link in self.root.findall('link'):
            vertices=[]
            for shape in [*link.findall('visual'),*link.findall('collision')]:
                geometry=shape.find('geometry');mesh=geometry.find('mesh')
                if mesh is not None:
                    name=mesh.get('filename');parsed=urlparse(name)
                    path=Path(unquote(parsed.path)) if parsed.scheme=='file' else self.path.parent/name
                    key=str(path.resolve())
                    if key not in meshes:
                        meshes[key]=np.asarray(trimesh.load_mesh(path,process=False).vertices)
                    points=meshes[key]*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                elif geometry.find('box') is not None:
                    points=corners*np.fromstring(geometry.find('box').get('size'),sep=' ')/2
                elif geometry.find('cylinder') is not None:
                    node=geometry.find('cylinder');radius=float(node.get('radius'))
                    points=corners*[radius,radius,float(node.get('length'))/2]
                elif geometry.find('sphere') is not None:
                    points=corners*float(geometry.find('sphere').get('radius'))
                else:
                    raise ValueError(f'Unsupported robot self geometry: {link.get("name")}')
                transform=origin_transform(shape.find('origin'))
                vertices.append(points@transform[:3,:3].T+transform[:3,3])
            if vertices:
                points=np.concatenate(vertices)
                self.bounds[link.get('name')]=(points.min(0),points.max(0))

    def boxes(self,joint_positions):
        frames=link_poses(self.root,joint_positions);result=[]
        for name,(low,high) in self.bounds.items():
            transform=frames[name]
            result.append(dict(name='robot_self_'+name,
                center=(transform[:3,3]+transform[:3,:3]@((low+high)/2)).tolist(),
                dimensions=(high-low).tolist(),quaternion_wxyz=matrix_to_quat_wxyz(transform[:3,:3]).tolist()))
        return result
