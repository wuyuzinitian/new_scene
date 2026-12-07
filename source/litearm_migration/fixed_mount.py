"""Static mount handling: exact fixed-body box against world, full self cover.

The mounting contact is not a moving-link collision. Keep the base's source
spheres in self collision, but use its source mesh AABB for static world tests.
"""
import xml.etree.ElementTree as ET
from functools import lru_cache
from itertools import chain
from pathlib import Path
from threading import local
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from .assets import OUTPUT
from .scene import world_from_base


def _stamp(path):
    stat = path.stat()
    return str(path.resolve()), stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns


@lru_cache(maxsize=4)
def _mesh_path(urdf_stamp):
    root = ET.parse(urdf_stamp[0]).getroot()
    mesh = root.find('link[@name="base_link"]/collision/geometry/mesh')
    return Path(mesh.get('filename'))


@lru_cache(maxsize=4)
def _mesh_bounds(mesh_stamp):
    vertices = np.asarray(trimesh.load_mesh(mesh_stamp[0], process=False).vertices)
    low, high = vertices.min(0), vertices.max(0)
    low.setflags(write=False)
    high.setflags(write=False)
    return low, high


def base_box():
    mesh = _mesh_path(_stamp(OUTPUT / 'litearm_robotiq.urdf'))
    low, high = _mesh_bounds(_stamp(mesh))
    rotation = world_from_base()[:3, :3]
    return rotation @ ((low+high)/2), rotation, (high-low)/2


def geometry_cache_info():
    return dict(urdf=_mesh_path.cache_info()._asdict(),
                mesh=_mesh_bounds.cache_info()._asdict(),
                collision_results_cached=False)


def validate_world(boxes):
    center, rotation, half = base_box()
    for box in boxes:
        q = np.asarray(box['quaternion_wxyz'])
        other = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        delta = np.asarray(box['center'])-center
        h = np.asarray(box['dimensions'])/2
        # Most pieces of the scene separate on a face axis. Generate the
        # edge-cross axes only when the six face axes fail to separate.
        axes = chain(rotation.T, other.T,
                     (np.cross(a, b) for a in rotation.T for b in other.T))
        separated = False
        for axis in axes:
            norm = np.linalg.norm(axis)
            if norm < 1e-10:
                continue
            axis = axis/norm
            overlap = abs(axis @ rotation) @ half + abs(axis @ other) @ h - abs(axis @ delta)
            if overlap <= 1e-7:
                separated = True
                break
        if not separated:
            raise ValueError('Fixed source base intersects world obstacle: '+box['name'])


def install_cpu_world_queries():
    """Use the same static-base representation in CPU contact-escape proofs."""
    import yaml
    from isaaclab_pipeline import contact_escape
    from .runtime_assets import CONFIG
    config = yaml.safe_load(CONFIG.read_text())['robot_cfg']['kinematics']
    with open(config['collision_spheres']) as stream:
        rows = yaml.safe_load(stream)['collision_spheres']['base_link']
    rotation = world_from_base()[:3, :3]
    centers = np.asarray([r['center'] for r in rows]) @ rotation.T
    contact_escape.obstacle_sphere_penetrations = cached_fixed_world_query(
        contact_escape.obstacle_sphere_penetrations, centers)


def cached_fixed_world_query(original, centers):
    cache = local()
    def query(spheres, *args, **kwargs):
        values = np.asarray(spheres).copy()
        points = values[..., :3]
        previous = getattr(cache, 'points', None)
        if previous is None or not np.array_equal(points, previous):
            cache.points = points.copy()
            cache.mask = fixed_center_mask(values, centers)
        fixed = cache.mask
        values[..., 3] = np.where(fixed, -1., values[..., 3])
        return original(values, *args, **kwargs)
    return query


def fixed_center_mask(spheres, centers):
    """Exact old center-match test, after a conservative static bounds prefilter."""
    points = np.asarray(spheres)[..., :3]
    flat = points.reshape(-1, 3)
    centers = np.asarray(centers)
    result = np.zeros(len(flat), dtype=bool)
    if len(centers):
        possible = np.flatnonzero(np.all((flat >= centers.min(0)-1e-7)
                                        & (flat <= centers.max(0)+1e-7), axis=1))
        for start in range(0, len(possible), 4096):
            indices = possible[start:start+4096]
            result[indices] = np.any(np.all(abs(flat[indices, None]-centers) < 1e-7, axis=-1), axis=-1)
    return result.reshape(points.shape[:-1])


def install(planner):
    import torch
    from curobo.types.state import JointState
    config = planner.motion_gen.kinematics.kinematics_config
    indices = config.get_sphere_index_from_link_name('base_link')
    state = planner.motion_gen.compute_kinematics(JointState.from_position(
        planner.tensor_args.to_device(np.zeros((1, 7))), joint_names=list(planner.joint_names)))
    centers = state.robot_spheres[0, indices, :3].detach().clone()
    checker = planner.motion_gen.world_collision
    for name in ('get_sphere_distance', 'get_sphere_collision',
                 'get_swept_sphere_distance', 'get_swept_sphere_collision'):
        original = getattr(checker, name)
        def checked(spheres, *args, _original=original, **kwargs):
            static = torch.any(torch.all(abs(spheres[..., None, :3]-centers) < 1e-7, dim=-1), dim=-1)
            values = spheres.clone()
            values[..., 3] = torch.where(static, -torch.ones_like(values[..., 3]), values[..., 3])
            return _original(values, *args, **kwargs)
        setattr(checker, name, checked)
    # Existing costs cache bound checker methods at construction.
    from curobo.rollout.cost.primitive_collision_cost import PrimitiveCollisionCost
    for rollout in planner.motion_gen.get_all_rollout_instances():
        for cost in vars(rollout).values():
            if isinstance(cost, PrimitiveCollisionCost):
                cost.coll_check_fn = checker.get_sphere_collision if cost.classify else checker.get_sphere_distance
                cost.sweep_check_fn = checker.get_swept_sphere_collision if cost.classify else checker.get_swept_sphere_distance
