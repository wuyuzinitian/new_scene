"""Cuboid-only membership shortcut; retain cuRobo voxel and surface sampling."""
import numpy as np


def cuboid_inside_mask(points, radii, dimensions, signed_distance, surface_tolerance):
    """Classify clear box interiors; ask the original mesh query at boundaries."""
    points, radii, dimensions = [np.asarray(value, dtype=np.float64)
                                 for value in (points, radii, dimensions)]
    if (points.ndim != 2 or points.shape[1] != 3 or radii.shape != (len(points),)
            or dimensions.shape != (3,) or np.any(dimensions <= 0.)
            or not all(np.isfinite(value).all() for value in (points, radii, dimensions))
            or not np.isfinite(surface_tolerance) or surface_tolerance < 0.):
        raise ValueError('Invalid cuboid sphere membership input')
    clearance = (dimensions*.5 - np.abs(points)).min(axis=1) - radii
    guard = 8.*max(float(surface_tolerance),
                   np.finfo(np.float64).eps*max(1., float(dimensions.max())))
    # Trimesh gives a positive sign to points within its surface tolerance.
    # Small radii or near-threshold distances therefore keep its exact query.
    ambiguous = (np.abs(clearance) <= guard) | (radii <= guard)
    if dimensions.min() <= 2.*guard:
        ambiguous[:] = True
    result = clearance > 0.
    if np.any(ambiguous):
        result[ambiguous] = np.asarray(signed_distance(points[ambiguous]))-radii[ambiguous] > 0.
    return result


def fit_cuboid_spheres(mesh, dimensions, count, surface_radius):
    """Keep the library's generated points/radii/RNG, replacing only membership."""
    from curobo.geom.sphere_fit import SphereFitType, fit_spheres_to_mesh

    def original():
        return fit_spheres_to_mesh(mesh, count, surface_radius,
            SphereFitType.VOXEL_VOLUME_SAMPLE_SURFACE, voxelize_method='ray')

    dimensions = np.asarray(dimensions, dtype=np.float64)
    half = dimensions*.5
    if (dimensions.shape != (3,) or not np.isfinite(dimensions).all()
            or np.any(dimensions <= 0.) or count < 1
            or not np.array_equal(getattr(mesh, 'bounds', None), np.stack([-half, half]))):
        return original()
    from curobo.geom.sphere_fit import get_voxelgrid_from_mesh, sample_even_fit_mesh
    import trimesh
    points, radii = get_voxelgrid_from_mesh(mesh, 1.5*count, 'ray')
    if points is None:
        return original()
    query = trimesh.proximity.ProximityQuery(mesh)
    mask = cuboid_inside_mask(points, radii, dimensions, query.signed_distance,
                              trimesh.constants.tol.merge)
    inside, inside_radii = points[mask], radii[mask]
    if len(inside) > count:
        import torch
        # Preserve cuRobo 0.7.8's per-point mean and top-k ordering exactly.
        samples = torch.as_tensor(inside)
        distance = torch.linalg.norm(samples-torch.mean(samples, dim=-1).unsqueeze(1), dim=-1)
        indices = distance.topk(count, largest=True).indices
        return samples[indices].cpu().numpy(), inside_radii[indices.cpu().flatten().tolist()].tolist()
    if len(inside) == count:
        return inside, inside_radii.tolist()
    surface, surface_radii = sample_even_fit_mesh(mesh, count-len(inside), surface_radius)
    return np.concatenate([inside, surface]), np.concatenate([inside_radii, surface_radii])
