"""Conservative source-hull payload cover within the existing sphere slots."""
import hashlib
import numpy as np


def fit_source_hull(vertices, count):
    import trimesh
    from isaaclab_pipeline.grasp_robot_collision_cover import convex_cell_spheres
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or count < 1:
        raise ValueError('Finite source hull and positive sphere budget required')
    to_box, _ = trimesh.bounds.oriented_bounds(points)
    local = points@to_box[:3, :3].T+to_box[:3, 3]
    widths = np.ptp(local, axis=0)
    if np.min(widths) <= 0:
        raise ValueError('Degenerate payload hull')
    candidates = [(np.linalg.norm(widths/np.array([a, b, count//(a*b)])), (a, b, count//(a*b)))
                  for a in range(1, count+1) for b in range(1, count//a+1)]
    _, divisions = min(candidates)
    cells, report = convex_cell_spheres(local, spacing=widths/np.array(divisions)*(1.+1e-9),
                                       padding_m=1e-6)
    if len(cells) > count:
        raise ValueError('Payload source cover exceeds reserved slots')
    center = np.asarray([c['center'] for c in cells])
    center = (center-to_box[:3, 3])@to_box[:3, :3]
    return center, np.asarray([c['radius'] for c in cells]), {**report,
        'fitting_source': 'physical_source_convex_hull', 'reserved_spheres': count,
        'coverage': 'All convex hull/cell intersections enclosed; no uncovered interior'}


def install_payload_cover(planner):
    refiner = getattr(planner, 'grasp_pad_refiner', None)
    if refiner is None:
        return False
    from isaaclab_pipeline.grasp_loaded_hull import payload_binding
    binding = payload_binding(refiner)
    if binding is None:
        return False
    vertices = np.ascontiguousarray(refiner.hulls[binding['index']].vertices, dtype=np.float64)
    count = planner.motion_gen.robot_cfg.kinematics.kinematics_config.get_number_of_spheres('graspgen_base')
    key = (hashlib.sha256(vertices.tobytes()).hexdigest(), count)
    cache = getattr(planner, '_source_payload_cover_cache', None)
    if cache is None:
        cache = planner._source_payload_cover_cache = {}
    if key not in cache:
        cache[key] = fit_source_hull(vertices, count)
    centers, radii, report = cache[key]
    local = binding['local']
    balls = np.zeros((count, 4)); balls[:, 3] = -10.
    balls[:len(centers), :3] = centers@local[:3, :3].T+local[:3, 3]
    balls[:len(centers), 3] = radii
    planner.motion_gen.attach_spheres_to_robot(sphere_tensor=planner.tensor_args.to_device(balls),
                                             link_name='graspgen_base')
    planner.last_payload_fit_profile = {**getattr(planner, 'last_payload_fit_profile', {}),
                                       'source_hull_cover': report}
    return True
