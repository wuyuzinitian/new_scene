"""Check contact separation without allowing deeper or renewed penetration."""
import numpy as np
from scipy.spatial.transform import Rotation


def _bounds_clear_on_box_axis(bounds, rotation, translation, dimensions, margin):
    """Prove clearance on an obstacle face axis before running narrow phase."""
    if bounds is None:
        return False
    low, high = bounds
    half = np.asarray(dimensions[:3]) * .5
    if np.any(half < 0):
        return False
    center = rotation @ ((low + high) * .5) + translation
    radius = np.abs(rotation) @ ((high - low) * .5)
    gap = np.abs(center) - radius - half
    # These axes are also in the OBB SAT. The margin therefore proves the
    # same exit-clearance condition, not merely absence of intersection.
    return bool(np.any(gap > max(0., margin) + 1.e-9))


def validate_box_escape(centers, rotations, dimensions, obstacles, tolerance_m=.0005,
                        minimum_exit_clearance_m=.005,require_exit_clearance=True):
    """Continuous-sample OBB separation including corners missed by sphere fits."""
    centers, rotations = np.asarray(centers), np.asarray(rotations)
    half = np.asarray(dimensions) * .5
    if (centers.ndim != 2 or centers.shape[1] != 3 or not len(centers)
            or rotations.shape != (len(centers), 3, 3)
            or half.shape != (3,) or np.any(half <= 0)
            or not all(np.isfinite(a).all() for a in (centers, rotations, half))):
        return {'passed': False, 'reason': 'invalid_payload_obb_sequence'}
    initial_contacts = []
    extents = np.abs(np.asarray(rotations, dtype=np.float64)) @ np.asarray(half, dtype=np.float64)
    bounds = ((np.asarray(centers, dtype=np.float64) - extents).min(axis=0),
              (np.asarray(centers, dtype=np.float64) + extents).max(axis=0))
    for box in obstacles:
        other = Rotation.from_quat(np.asarray(box['quaternion_wxyz'])[[1, 2, 3, 0]]).as_matrix()
        if _bounds_clear_on_box_axis(bounds, other.T, -other.T @ np.asarray(box['center']),
                                     box['dimensions'], max(tolerance_m, minimum_exit_clearance_m)):
            continue
        axes_a = rotations.transpose(0, 2, 1)
        axes_b = np.broadcast_to(other.T, axes_a.shape)
        cross = np.cross(axes_a[:, :, None], axes_b[:, None, :]).reshape(len(centers), 9, 3)
        axes = np.concatenate([axes_a, axes_b, cross], axis=1)
        norms = np.linalg.norm(axes, axis=2)
        axes = axes / np.maximum(norms, 1e-12)[..., None]
        offset = centers - np.asarray(box['center'])
        projected = np.einsum('nai,nij->naj', axes, rotations)
        radius_a = np.abs(projected) @ half
        radius_b = np.abs(axes @ other) @ (np.asarray(box['dimensions']) * .5)
        depths = radius_a + radius_b - np.abs(np.einsum('nai,ni->na', axes, offset))
        depths[norms < 1e-10] = np.inf
        penetration = depths.min(axis=1)
        initial = max(0., float(penetration[0]))
        separation = penetration.copy()
        if initial > 0:
            initial_contacts.append(box['name'])
            axis = axes[0, int(depths[0].argmin())]
            sign = 1. if np.dot(axis, offset[0]) >= 0 else -1.
            radius_a_face = np.abs(np.einsum('i,nij->nj', axis, rotations)) @ half
            radius_b_face = np.abs(axis @ other) @ (np.asarray(box['dimensions']) * .5)
            separation = radius_a_face + radius_b_face - sign * (offset @ axis)
            cleared = np.flatnonzero(penetration <= 0.)
            if len(cleared):
                separation[cleared[0]:] = penetration[cleared[0]:]
        allowance = np.minimum.accumulate(np.r_[initial, np.maximum(separation[:-1], 0.)])
        failed = np.flatnonzero(separation > allowance + tolerance_m)
        if len(failed):
            index = int(failed[0])
            return {'passed': False, 'reason': 'payload_obb_penetration_increased',
                    'obstacle': box['name'], 'frame': index,
                    'penetration_m': float(separation[index]), 'allowed_m': float(allowance[index])}
        if require_exit_clearance and penetration[-1] > -minimum_exit_clearance_m:
            return {'passed': False, 'reason': 'payload_obb_exit_clearance',
                    'obstacle': box['name'], 'clearance_m': float(-penetration[-1])}
    return {'passed': True, 'initial_contacts': initial_contacts, 'sample_count': len(centers)}


def obstacle_sphere_penetrations(spheres, inverse_pose, dimensions):
    spheres = np.asarray(spheres, dtype=np.float64)
    inverse = np.asarray(inverse_pose, dtype=np.float64)
    rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
    local = spheres[..., :3] @ rotation.T + inverse[:3]
    q = np.abs(local) - np.asarray(dimensions[:3]) / 2
    # This vector always has three components. Preserve float64 and the
    # norm's (x*x + y*y) + z*z order without generic short-axis reductions.
    squared = np.maximum(q, 0)**2
    outside = np.sqrt((squared[..., 0] + squared[..., 1]) + squared[..., 2])
    inside = np.minimum(np.maximum(np.maximum(q[..., 0], q[..., 1]), q[..., 2]), 0)
    distance = outside + inside
    return np.where(spheres[..., 3] > 0, spheres[..., 3] - distance, -np.inf)


def obstacle_link_penetrations(spheres, link_indices, inverse_pose, dimensions):
    depths = obstacle_sphere_penetrations(spheres, inverse_pose, dimensions)
    return {int(link): depths[:, np.asarray(link_indices) == link].max(axis=1)
            for link in np.unique(link_indices)}


def initial_contact_exit_depths(spheres, link_indices, link, inverse_pose, dimensions):
    """Track one separating face, not a nearest face that switches inside a thin box."""
    spheres = np.asarray(spheres, dtype=np.float64)
    active = (np.asarray(link_indices) == link) & (spheres[0, :, 3] > 0)
    values = spheres[:, active]
    inverse = np.asarray(inverse_pose, dtype=np.float64)
    rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
    local = values[..., :3] @ rotation.T + inverse[:3]
    half = np.asarray(dimensions[:3]) / 2
    # Each column is the translation needed to put the entire link beyond
    # one OBB face. Keep the least-distance initial face for the whole escape.
    initial_faces = np.concatenate([
        (half + values[0, :, 3, None] - local[0]).max(axis=0),
        (half + values[0, :, 3, None] + local[0]).max(axis=0),
    ])
    face = int(np.argmin(initial_faces))
    axis = face % 3
    # Only the initial sample chooses the face. Preserve the original local
    # transform and operation order, then evaluate that one face over time.
    depth = half[axis] + values[..., 3]
    depth = depth - local[..., axis] if face < 3 else depth + local[..., axis]
    return depth.max(axis=1), face


def monotonic_sphere_separation(depths, tolerance_m):
    """Check every sphere, so one separating sphere cannot hide another entering."""
    envelope = np.minimum.accumulate(np.maximum(depths, 0.), axis=0)
    previous = np.concatenate([envelope[:1], envelope[:-1]], axis=0)
    return bool(np.all(depths <= previous + tolerance_m))


def _sphere_path_candidates(bounds, rotation, translation, dimensions, margin):
    """Retain any sphere whose swept AABB cannot prove the required clearance."""
    low, high, active = bounds
    half = np.asarray(dimensions[:3], dtype=np.float64) * .5
    if not np.isfinite(half).all() or np.any(half < 0.):
        return np.flatnonzero(active)
    columns = np.flatnonzero(active)
    center = ((low[columns] + high[columns]) * .5) @ rotation.T + translation
    radius = ((high[columns] - low[columns]) * .5) @ np.abs(rotation).T
    gaps = np.abs(center) - radius - half
    return columns[~np.any(gaps > max(0., margin) + 1.e-9, axis=1)]


def _contact_sweep_bounds(spheres):
    """Keep exact swept bounds without per-frame expansion for fixed radii."""
    radii = spheres[0, :, 3]
    if np.all(spheres[..., 3] == radii):
        active_columns = radii > 0.
        # Adding/subtracting a constant commutes with min/max. Keep float64
        # and exact equality: changing radii retain the original dense path.
        low = spheres[..., :3].min(axis=0) - radii[:, None]
        high = spheres[..., :3].max(axis=0) + radii[:, None]
        low[~active_columns] = np.inf
        high[~active_columns] = -np.inf
        bounds = ((low[active_columns].min(axis=0), high[active_columns].max(axis=0))
                  if np.any(active_columns) else None)
        return bounds, (low, high, active_columns)
    active = spheres[..., 3] > 0
    bounds = None
    if np.any(active):
        values = spheres[active]
        bounds = ((values[:, :3] - values[:, 3, None]).min(axis=0),
                  (values[:, :3] + values[:, 3, None]).max(axis=0))
    # Per-sphere bounds retain every active sample, including changing radii.
    # Pruning changes only narrow-phase work, never the original exit-face test.
    sphere_bounds = (
        np.where(active[..., None], spheres[..., :3]-spheres[..., 3, None], np.inf).min(axis=0),
        np.where(active[..., None], spheres[..., :3]+spheres[..., 3, None], -np.inf).max(axis=0),
        active.any(axis=0))
    return bounds, sphere_bounds


def validate_contact_escape(spheres, link_indices, obstacles, contact_link, tolerance_m=0.0005,
                            minimum_exit_clearance_m=0.0):
    """Only the payload may separate from an initial contact; other links stay clear."""
    if len(spheres) < 1 or not np.isfinite(spheres).all():
        return {"passed": False, "reason": "invalid_sphere_sequence"}
    initial_contacts = []
    allowed_links = {int(contact_link)} if np.isscalar(contact_link) else set(contact_link)
    spheres = np.asarray(spheres, dtype=np.float64)
    indices = np.asarray(link_indices)
    groups = {int(link): np.flatnonzero(indices == link) for link in np.unique(indices)}
    bounds, sphere_bounds = _contact_sweep_bounds(spheres)
    for box in obstacles:
        inverse = np.asarray(box['inverse_pose'])
        rotation = Rotation.from_quat(inverse[[4, 5, 6, 3]]).as_matrix()
        if _bounds_clear_on_box_axis(bounds, rotation, inverse[:3], box['dimensions'],
                                     max(tolerance_m, minimum_exit_clearance_m)):
            continue
        columns = _sphere_path_candidates(sphere_bounds, rotation, inverse[:3],
            box['dimensions'], max(tolerance_m, minimum_exit_clearance_m))
        if not len(columns):
            continue
        sphere_penetrations = obstacle_sphere_penetrations(
            spheres[:, columns], box["inverse_pose"], box["dimensions"])
        candidate_links = indices[columns]
        # Pruned columns were all -inf in the dense reduction. Keep only the
        # remaining columns; fixed-face fallback still sees the complete link.
        for link in groups:
            group = np.flatnonzero(candidate_links == link)
            if not len(group):
                continue
            sphere_depths = sphere_penetrations[:, group]
            penetration = sphere_depths.max(axis=1)
            initial = max(0.0, float(penetration[0]))
            separation = penetration
            metric = "sphere_obb_depth"
            if initial > 0 and link in allowed_links:
                initial_contacts.append(box["name"])
                radii = spheres[0, columns[group], 3]
                # A center inside a thin support can reduce nearest-face SDF
                # by moving through the wrong side. Keep its fixed exit face.
                centers_outside = np.all((radii <= 0.) | (sphere_depths[0] <= radii))
                if not (centers_outside and monotonic_sphere_separation(sphere_depths, tolerance_m)):
                    separation, _ = initial_contact_exit_depths(
                        spheres, link_indices, link, box["inverse_pose"], box["dimensions"])
                    metric = "fixed_face_exit_distance"
                    # Once actually clear, the initial-contact exemption ends.
                    # Continuing to require the original face would reject
                    # travel around the box even without any renewed contact.
                    cleared = np.flatnonzero(penetration <= 0.)
                    if len(cleared):
                        separation = separation.copy()
                        separation[cleared[0]:] = penetration[cleared[0]:]
                initial = max(0.0, float(separation[0]))
            # Compare each sample with the preceding decreasing envelope.
            allowance = np.minimum.accumulate(np.r_[
                initial if link in allowed_links else 0.0,
                np.maximum(separation[:-1], 0.)])
            violations = np.flatnonzero(separation > allowance + tolerance_m)
            if len(violations):
                frame = int(violations[0])
                return {"passed": False, "reason": "contact_penetration_increased",
                        "obstacle": box["name"], "link_index": link, "frame": frame,
                        "penetration_m": float(separation[frame]), "allowed_m": float(allowance[frame]),
                        "check_metric": metric,
                        "sphere_obb_depth_m": float(penetration[frame]),
                        "initial_contacts": sorted(set(initial_contacts))}
            if (link in allowed_links and minimum_exit_clearance_m > 0
                    and penetration[-1] > -minimum_exit_clearance_m):
                return {"passed": False, "reason": "insufficient_payload_exit_clearance",
                        "obstacle": box["name"], "link_index": link,
                        "clearance_m": float(-penetration[-1]),
                        "required_clearance_m": minimum_exit_clearance_m,
                        "initial_contacts": sorted(set(initial_contacts))}
    return {"passed": True, "initial_contacts": sorted(set(initial_contacts)),
            "sample_count": len(spheres), "tolerance_m": tolerance_m}
