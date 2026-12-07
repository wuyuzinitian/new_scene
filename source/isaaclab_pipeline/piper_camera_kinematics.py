"""URDF link origins for planning camera-clear Piper handoffs."""

from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab_pipeline.piper_asset import PIPER_SCENE2_URDF


@lru_cache(maxsize=1)
def _chain():
    root = ET.parse(PIPER_SCENE2_URDF).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    chain = []
    for name in ("piper_mount_joint", *(f"joint{i}" for i in range(1, 7)),
                 "piper_ee_fixed_joint", "piper_ee_suction_joint"):
        joint = joints[name]
        origin = joint.find("origin")
        transform = np.eye(4)
        transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        transform[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        axis = (np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                if joint.get("type") != "fixed" else None)
        chain.append((joint.find("child").get("link"), transform, axis))
    return chain


def link_transforms(joint_positions):
    """Calibrated model FK in robot base coordinates, from joint encoders."""
    values = np.asarray(joint_positions, dtype=float)
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        raise ValueError("Expected six finite Piper joints")
    values = iter(values)
    transform = np.eye(4)
    poses = {}
    for child, origin, axis in _chain():
        transform = transform @ origin
        if axis is not None:
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * next(values)).as_matrix()
            transform = transform @ rotation
        poses[child] = transform.copy()
    return poses


def camera_link_points(joint_positions):
    poses = link_transforms(joint_positions)
    return np.asarray([poses[n][:3, 3] for n in
                       ("link2", "link3", "link4", "link5", "link6",
                        "ee_link", "ee_suction_link")])


@lru_cache(maxsize=1)
def _collision_bounds():
    import trimesh

    result = {}
    for link in ET.parse(PIPER_SCENE2_URDF).getroot().findall('link'):
        corners = []
        for collision in link.findall('collision'):
            geometry = collision.find('geometry')
            mesh, box = geometry.find('mesh'), geometry.find('box')
            if mesh is not None:
                uri = urlparse(mesh.get('filename'))
                path = Path(unquote(uri.path)) if uri.scheme == 'file' else Path(mesh.get('filename'))
                if not path.is_absolute():
                    path = PIPER_SCENE2_URDF.parent / path
                model = trimesh.load(path, force='mesh', process=False)
                scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                low, high = (model.bounds * scale).min(axis=0), (model.bounds * scale).max(axis=0)
            elif box is not None:
                half = np.fromstring(box.get('size'), sep=' ') * .5
                low, high = -half, half
            else:
                raise ValueError(f"Unsupported robot collision geometry: {link.get('name')}")
            points = np.array(np.meshgrid(*zip(low, high), indexing='ij')).reshape(3, -1).T
            origin = collision.find('origin')
            if origin is not None:
                rotation = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                points = points @ rotation.T + np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            corners.append(points)
        if corners:
            vertices = np.vstack(corners)
            result[link.get('name')] = (vertices.min(axis=0), vertices.max(axis=0))
    return result


def robot_exclusion_boxes(joint_positions, margin_m=.008):
    """Conservative robot-only depth exclusion; no scene or object poses."""
    poses = link_transforms(joint_positions)
    boxes = []
    for name, (low, high) in _collision_bounds().items():
        if name not in poses:
            continue
        pose = poses[name]
        center = pose[:3, 3] + pose[:3, :3] @ ((low + high) * .5)
        boxes.append({'name': f'robot_fk_{name}', 'center': center.tolist(),
                      'dimensions': (high - low + 2.*margin_m).tolist(),
                      'quaternion_wxyz': Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]].tolist()})
    return boxes
