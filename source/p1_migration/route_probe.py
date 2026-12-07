"""Screen P1 reference routes with source collision geometry, without executing them."""

import argparse
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from isaaclab_pipeline.grasp_pad_narrowphase import ConvexSeparationProbe, box_probe
from litearm_migration.assets import transform
from .planner_probe import source_shapes
from .preview import ARM_JOINTS

FIXED_MOUNT = ('base_link', '/World/dizuo')
FIXED_PARCEL_LOAD_GAP_M = .001
RETURN_PAD_PARCEL_OVERLAP_M = .005
FINGER_PADS = frozenset(('rq_left_inner_finger_pad', 'rq_right_inner_finger_pad'))


def aabb_gap(a, b):
    return float(np.maximum(a[0] - b[1], b[0] - a[1]).max())


def posed_hull(shape, pose):
    vertices = shape.vertices @ pose[:3, :3].T + pose[:3, 3]
    return shape, pose, (vertices.min(axis=0), vertices.max(axis=0))


class ArmHullBounds:
    def __init__(self, shapes):
        entries = [(link, shape, origin) for link, hulls in shapes.items() for shape, origin, _ in hulls]
        self.links = [link for link, _, _ in entries]
        self.hulls = [shape for _, shape, _ in entries]
        self.origins = np.asarray([origin for _, _, origin in entries])
        groups = {}
        for index, hull in enumerate(self.hulls):
            groups.setdefault(len(hull.vertices), []).append(index)
        self.groups = [(np.asarray(indices), np.stack([self.hulls[i].vertices for i in indices]))
                       for indices in groups.values()]

    def evaluate(self, poses):
        transforms = np.asarray([poses[name] for name in self.links]) @ self.origins
        bounds = np.empty((len(self.links), 2, 3))
        for indices, vertices in self.groups:
            batch = transforms[indices]
            world = vertices @ batch[:, :3, :3].transpose(0, 2, 1) + batch[:, None, :3, 3]
            bounds[indices, 0] = world.min(axis=1)
            bounds[indices, 1] = world.max(axis=1)
        return list(zip(self.links, self.hulls, transforms, bounds)), bounds

    def evaluate_batch(self, poses):
        """Same entries and bounds over a batch of FK pose dicts."""
        count = len(next(iter(poses.values())))
        stack = np.stack([poses[name] for name in self.links])
        transforms = stack @ self.origins[:, None]
        bounds = np.empty((len(self.links), count, 2, 3))
        for indices, vertices in self.groups:
            batch = transforms[indices]
            world = (np.einsum('kvj,knij->knvi', vertices, batch[:, :, :3, :3])
                     + batch[:, :, None, :3, 3])
            bounds[indices] = np.stack((world.min(axis=2), world.max(axis=2)), axis=2)
        entries = [(self.links[i], self.hulls[i], transforms[i], bounds[i])
                   for i in range(len(self.links))]
        return entries, bounds


def rigid_relative(source, target):
    rotation_t = source[:3, :3].T
    relative = np.empty((4, 4), dtype=float)
    relative[:3, :3] = rotation_t @ target[:3, :3]
    relative[:3, 3] = rotation_t @ (target[:3, 3] - source[:3, 3])
    relative[3] = (0., 0., 0., 1.)
    return relative


def convex_pair_gap(first, second, relative, minimum_gap_m):
    center, rotation = relative[:3, 3], relative[:3, :3]
    # Both poses come from rigid FK or fixed scene transforms. Certify only
    # clear separation; keep the original SAT for every near-margin result.
    vertices = second.vertices @ rotation.T + center
    gap = float(np.maximum(first.vertex_low - vertices.max(0),
                           vertices.min(0) - first.vertex_high).max())
    if np.isfinite(gap) and gap > minimum_gap_m + 1e-10:
        return gap
    return first.sufficient_convex_gap(second, center, rotation, minimum_gap_m=minimum_gap_m)


def rigid_relative_batch(source, target):
    """Batched :func:`rigid_relative` over (N, 4, 4) pose stacks."""
    rotation_t = np.swapaxes(source[:, :3, :3], 1, 2)
    relative = np.empty((len(source), 4, 4), dtype=float)
    relative[:, :3, :3] = rotation_t @ target[:, :3, :3]
    relative[:, :3, 3] = np.einsum('nij,nj->ni', rotation_t,
                                   target[:, :3, 3] - source[:, :3, 3])
    relative[:, 3] = (0., 0., 0., 1.)
    return relative


def convex_pair_gaps_batch(first, second, relative, minimum_gap_m):
    """Batched :func:`convex_pair_gap`; near-margin rows keep the scalar SAT."""
    center, rotation = relative[:, :3, 3], relative[:, :3, :3]
    vertices = np.einsum('vj,nij->nvi', second.vertices, rotation) + center[:, None, :]
    gap = np.maximum(first.vertex_low - vertices.max(1),
                     vertices.min(1) - first.vertex_high).max(1)
    pending = np.flatnonzero(~(np.isfinite(gap) & (gap > minimum_gap_m + 1e-10)))
    if len(pending):
        gap[pending] = first.sufficient_convex_gaps(
            second, center[pending], rotation[pending], minimum_gap_m=minimum_gap_m)
    return gap


def screen_margin_escape(samples, base_screen, padded_screen):
    """Admit a prefix that clears an optional margin without deeper entry or re-entry."""
    previous = {}
    last = None
    for step, q in enumerate(samples):
        screened = padded_screen(q)
        if screened['self_unresolved']:
            return screened
        overlaps = {tuple(issue['pair']): issue['witness_m'] for issue in screened['world_unresolved']}
        if overlaps:
            baseline = base_screen(q)
            if baseline['self_unresolved'] or baseline['world_unresolved']:
                return baseline
            if step and any(pair not in previous or depth < previous[pair] - 1e-6
                            for pair, depth in overlaps.items()):
                return screened
        previous = overlaps
        last = screened
    return last if previous else None


class JointFrames:
    def __init__(self, root):
        children = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
        bases = {link.get('name') for link in root.findall('link')} - children.keys()
        if len(bases) != 1:
            raise ValueError('Expected a single URDF root link')
        self.base, = bases
        self.rows = []
        known = set(bases)
        while children:
            ready = [(child, joint) for child, joint in children.items()
                     if joint.find('parent').get('link') in known]
            if not ready:
                raise ValueError('Disconnected URDF kinematic tree')
            for child, joint in ready:
                mimic = joint.find('mimic')
                input_name = joint.get('name') if mimic is None else mimic.get('joint')
                multiplier = 1. if mimic is None else float(mimic.get('multiplier', '1'))
                offset = 0. if mimic is None else float(mimic.get('offset', '0'))
                kind = joint.get('type')
                if kind not in ('fixed', 'revolute', 'continuous'):
                    raise ValueError(f'Unsupported joint type: {kind}')
                axis = None if kind == 'fixed' else np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                self.rows.append((child, joint.find('parent').get('link'), transform(joint.find('origin')),
                                  axis, input_name, multiplier, offset))
                known.add(child)
                del children[child]
        active = [row[3:] for row in self.rows if row[3] is not None]
        self.active_axes = np.asarray([axis for axis, _, _, _ in active]).reshape(-1, 3)
        self.active_names = tuple(name for _, name, _, _ in active)
        self.active_scales = np.asarray([scale for _, _, scale, _ in active])
        self.active_offsets = np.asarray([offset for _, _, _, offset in active])

    def evaluate(self, q, aperture=0.):
        values = dict(zip(ARM_JOINTS, q))
        values['rq_finger_joint'] = aperture
        inputs = np.asarray([values.get(name, 0.) for name in self.active_names])
        angles = inputs * self.active_scales + self.active_offsets
        rotations = iter(Rotation.from_rotvec(self.active_axes * angles[:, None]).as_matrix()) if len(angles) else iter(())
        poses = {self.base: np.eye(4)}
        motion = np.eye(4)
        for child, parent, origin, axis, *_ in self.rows:
            local = origin
            if axis is not None:
                motion[:3, :3] = next(rotations)
                local = origin @ motion
            poses[child] = poses[parent] @ local
        return poses

    def evaluate_batch(self, qs, aperture=0.):
        """Batched :meth:`evaluate`: every pose is an (N, 4, 4) stack."""
        qs = np.atleast_2d(np.asarray(qs, dtype=float))
        count = len(qs)
        if np.ndim(aperture) == 0:
            aperture = np.full(count, float(aperture))
        aperture = np.broadcast_to(np.asarray(aperture, dtype=float).reshape(-1), (count,))
        values = {name: qs[:, index] for index, name in enumerate(ARM_JOINTS)}
        values['rq_finger_joint'] = aperture
        if self.active_names:
            inputs = np.stack([values.get(name, 0.) for name in self.active_names], axis=1)
            angles = inputs * self.active_scales + self.active_offsets
            rotations = Rotation.from_rotvec(
                (self.active_axes[None] * angles[:, :, None]).reshape(-1, 3)
            ).as_matrix().reshape(count, len(self.active_names), 3, 3)
        else:
            rotations = np.zeros((count, 0, 3, 3))
        poses = {self.base: np.broadcast_to(np.eye(4), (count, 4, 4))}
        active = 0
        for child, parent, origin, axis, *_ in self.rows:
            local = origin
            if axis is not None:
                rotation = rotations[:, active]
                active += 1
                local = np.empty((count, 4, 4), dtype=float)
                local[:, :3, :3] = origin[:3, :3] @ rotation
                local[:, :3, 3] = origin[:3, 3]
                local[:, 3] = (0., 0., 0., 1.)
            poses[child] = poses[parent] @ local
        return poses


@lru_cache(maxsize=4)
def arm_collision_model(urdf, config_path, _file_signatures):
    root = ET.parse(urdf).getroot()
    loader = getattr(yaml, 'CSafeLoader', yaml.SafeLoader)
    config = yaml.load(config_path.read_text(), Loader=loader)['robot_cfg']['kinematics']
    shapes = {name: tuple(source_shapes(root.find(f'link[@name="{name}"]')))
              for name in config['collision_link_names']}
    return root, JointFrames(root), {name: entries for name, entries in shapes.items() if entries}, config


@lru_cache(maxsize=4)
def arm_hull_bounds(urdf, config_path, _file_signatures):
    _, _, shapes, _ = arm_collision_model(urdf, config_path, _file_signatures)
    return ArmHullBounds(shapes)


def _world_entries(rows, outlet_margin_m, roller_margin_m):
    entries = []
    for row in rows:
        wxyz = row['quaternion_wxyz']
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(wxyz[1:] + wxyz[:1]).as_matrix()
        pose[:3, 3] = row['center']
        dims = np.asarray(row['dimensions'])
        if outlet_margin_m and row['name'].startswith('/World/conveyor_module/outlet_plate/'):
            dims = dims + 2. * outlet_margin_m
        if roller_margin_m and row['name'].startswith('/World/conveyor_module/roller_head/'):
            dims = dims + 2. * roller_margin_m
        half = np.abs(pose[:3, :3]) @ (dims * .5)
        bounds = (pose[:3, 3] - half, pose[:3, 3] + half)
        hull = None
        if (axis := row.get('cylinder_axis')) is not None:
            radial = [i for i in range(3) if i != axis]
            sides = 32
            unit = trimesh.creation.cylinder(
                radius=.5 / np.cos(np.pi / sides), height=1., sections=sides).vertices
            vertices = np.empty_like(unit)
            vertices[:, radial] = unit[:, :2] * dims[radial]
            vertices[:, axis] = unit[:, 2] * dims[axis]
            hull = ConvexSeparationProbe(vertices)
        entries.append((row['name'], pose, dims, bounds, hull))
    return tuple(entries)


@lru_cache(maxsize=8)
def static_world_entries(directory, signature, outlet_margin_m, roller_margin_m):
    rows = json.loads((directory / 'planning_world.json').read_text())
    return _world_entries(rows, outlet_margin_m, roller_margin_m)


class SourceClearance:
    def __init__(self, directory, extra_obstacles=(), *, outlet_margin_m=0., roller_margin_m=0.):
        files = directory / 'er7_910_robotiq_sim.urdf', directory / 'er7_curobo.yml'
        signatures = tuple(path.stat().st_mtime_ns for path in files)
        self.root, self.frames, self.shapes, config = arm_collision_model(*files, signatures)
        self.hull_bounds = arm_hull_bounds(*files, signatures)
        ignored = config['self_collision_ignore']
        self.pairs = [(a, b) for a, b in combinations(self.shapes, 2)
                      if b not in ignored.get(a, ()) and a not in ignored.get(b, ())]
        by_link = {}
        offset = 0
        for name, entries in self.shapes.items():
            by_link[name] = range(offset, offset + len(entries))
            offset += len(entries)
        self.hand_payload_pairs = self.pairs + [(name, 'payload') for name in self.shapes
            if name.startswith(('base_link', 'link_', 'adapter_link', 'coupling_link', 'rq_robotiq_140_base_link'))]
        by_link['payload'] = (offset,)
        self.pair_indices = np.asarray([(pair, i, j)
            for pair, (a, b) in enumerate(self.hand_payload_pairs)
            for i in by_link[a] for j in by_link[b]], dtype=np.int64).reshape(-1, 3)
        self.arm_pair_count = sum(len(by_link[a]) * len(by_link[b]) for a, b in self.pairs)
        world_signature = (directory / 'planning_world.json').stat().st_mtime_ns
        self.world = list(static_world_entries(
            directory, world_signature, outlet_margin_m, roller_margin_m))
        self.world.extend(_world_entries(
            extra_obstacles, outlet_margin_m, roller_margin_m))
        self.world_bounds = np.asarray([row[3] for row in self.world], dtype=float).reshape(-1, 2, 3)
        self.fixed_parcels = np.asarray(['/conveyor_module/parcel_' in row[0] for row in self.world], dtype=bool)
        self.open_tool_hulls = None

    @staticmethod
    def clears_box(hulls, object_pose, object_dimensions):
        radius = np.abs(object_pose[:3, :3]) @ (object_dimensions * .5)
        center = object_pose[:3, 3]
        bounds = (center - radius, center + radius)
        for shape, body in hulls:
            _, _, hull_bounds = posed_hull(shape, body)
            if aabb_gap(bounds, hull_bounds) >= 1e-6:
                continue
            rel = rigid_relative(body, object_pose)
            if shape.sufficient_gap(rel[:3, 3], rel[:3, :3], object_dimensions,
                                    minimum_gap_m=1e-6) < 1e-6:
                return False
        return True

    def clears_open_release(self, q, object_pose, object_dimensions):
        poses = self.frames.evaluate(q)
        hulls = ((shape, poses[name] @ local) for name, entries in self.shapes.items()
                 for shape, local, _ in entries)
        return self.clears_box(hulls, object_pose, object_dimensions)

    def clears_fixed_release_tool(self, tool_from_settled, object_dimensions):
        if self.open_tool_hulls is None:
            poses = self.frames.evaluate(np.zeros(len(ARM_JOINTS)))
            tool_from_base = np.linalg.inv(poses['graspgen_base'])
            self.open_tool_hulls = [(shape, tool_from_base @ poses[name] @ local)
                                    for name, entries in self.shapes.items() if name.startswith('rq_')
                                    for shape, local, _ in entries]
        return self.clears_box(self.open_tool_hulls, tool_from_settled, object_dimensions)

    def payload_knuckle_conflict(self, q, aperture, object_pose, object_dimensions):
        poses = self.frames.evaluate(q, aperture)
        for name in ('rq_left_inner_knuckle', 'rq_right_inner_knuckle'):
            for shape, local, _ in self.shapes.get(name, ()):
                rel = rigid_relative(poses[name] @ local, object_pose)
                gap = shape.sufficient_gap(rel[:3, 3], rel[:3, :3], object_dimensions,
                                           minimum_gap_m=0.)
                if gap < 0.:
                    return name
        return None

    def wholly_beyond_plane(self, q, aperture, payload, normal, threshold):
        poses = self.frames.evaluate(q, aperture)
        tool_from_payload, dimensions = payload
        load_pose = poses['graspgen_base'] @ tool_from_payload
        lower = normal @ load_pose[:3, 3] - np.abs(normal @ load_pose[:3, :3]) @ (dimensions * .5)
        if lower <= threshold + .030:
            return False
        for name, entries in self.shapes.items():
            for shape, local, _ in entries:
                pose = poses[name] @ local
                if (shape.vertices @ (normal @ pose[:3, :3])).min() + normal @ pose[:3, 3] <= threshold:
                    return False
        return True

    def screen(self, q, *, aperture=0., payload=None, target_core=None, self_only=False,
               first_conflict=False, placement_gap_m=0., allow_lift_pad_contact=False,
               allow_return_pad_overlap=False):
        if not np.isfinite(q).all() or not np.isfinite(aperture):
            raise ValueError('Collision screening requires finite joints and aperture')
        poses = self.frames.evaluate(q, aperture)
        hull_bounds = getattr(self, 'hull_bounds', None)
        if hull_bounds is None:
            hull_bounds = self.hull_bounds = ArmHullBounds(self.shapes)
        entries_all, robot_bounds = hull_bounds.evaluate(poses)
        pairs = self.pairs
        indices = self.pair_indices[:self.arm_pair_count]
        if payload is not None:
            tool_from_load, dimensions = payload
            payload_entry = posed_hull(box_probe(dimensions), poses['graspgen_base'] @ tool_from_load)
            entries_all.append(('payload', *payload_entry))
            robot_bounds = np.concatenate((robot_bounds, np.asarray(payload_entry[2])[None]))
            # Finger contact is intentional; the payload must still clear the arm and palm.
            pairs = self.hand_payload_pairs
            indices = self.pair_indices
        result = {'self_unresolved': [], 'world_unresolved': [], 'fixed_mount_contact': []}
        if target_core is not None:
            target, size = target_core
            half = np.abs(target[:3, :3]) @ (size * .5)
            center = target[:3, 3]
            target_bounds = center - half, center + half
            for name, hull, pose, bounds in entries_all:
                if not name.startswith('rq_') or aabb_gap(bounds, target_bounds) > 0.:
                    continue
                relative = rigid_relative(pose, target)
                gap = hull.sufficient_gap(relative[:3, 3], relative[:3, :3], size)
                if gap < -.002:
                    result['world_unresolved'].append(dict(pair=[name, 'observed_target_core'], witness_m=gap))
                    return result
        _, idx_a, idx_b = indices.T
        first, second = robot_bounds[idx_a], robot_bounds[idx_b]
        bounds_gap = np.maximum(first[:, 0] - second[:, 1], second[:, 0] - first[:, 1]).max(-1)
        self_gaps = {}
        for pair, i, j in indices[bounds_gap < 1e-6]:
            _, hull_a, pose_a, _ = entries_all[i]
            _, hull_b, pose_b, _ = entries_all[j]
            rel = rigid_relative(pose_a, pose_b)
            gap = convex_pair_gap(hull_a, hull_b, rel, 1e-6)
            if gap < 1e-6:
                if first_conflict:
                    result['self_unresolved'].append(dict(pair=list(pairs[pair]), witness_m=gap))
                    return result
                self_gaps[pair] = min(gap, self_gaps.get(pair, np.inf))
        result['self_unresolved'] = [dict(pair=list(pairs[pair]), witness_m=gap)
                                     for pair, gap in self_gaps.items()]
        if self_only:
            return result
        links = list(self.shapes) + (['payload'] if payload is not None else [])
        world_low, world_high = self.world_bounds[:, 0], self.world_bounds[:, 1]
        gaps_world = np.maximum(robot_bounds[:, 0, None] - world_high[None],
                                world_low[None] - robot_bounds[:, 1, None]).max(-1)
        if payload is not None and placement_gap_m:
            gaps_world[-1, self.fixed_parcels] -= placement_gap_m
        suspects = {}
        for i, j in zip(*np.where(gaps_world < 1e-6)):
            suspects.setdefault((entries_all[i][0], j), []).append(entries_all[i])
        order = {link: index for index, link in enumerate(links)}
        for (link, j), entries in sorted(suspects.items(), key=lambda entry: (order[entry[0][0]], entry[0][1])):
            name, pose, dims, _, world_hull = self.world[j]
            if (allow_lift_pad_contact and name.startswith('p1_observed_instance_')
                    and link in FINGER_PADS):
                continue
            required = max(1e-6, placement_gap_m if link == 'payload' and self.fixed_parcels[j] else 0.)
            limit = (-RETURN_PAD_PARCEL_OVERLAP_M if allow_return_pad_overlap and link in FINGER_PADS
                     and self.fixed_parcels[j] else required)
            gaps = []
            for _, hull, ref, _ in entries:
                rel = rigid_relative(ref, pose)
                if world_hull is None:
                    gap = hull.sufficient_gap(rel[:3, 3], rel[:3, :3], dims, minimum_gap_m=required)
                else:
                    gap = convex_pair_gap(hull, world_hull, rel, required)
                if first_conflict and gap < limit and (link, name) != FIXED_MOUNT:
                    result['world_unresolved'].append(dict(pair=[link, name], witness_m=gap))
                    return result
                gaps.append(gap)
            gap = min(gaps)
            if gap < limit:
                category = 'fixed_mount_contact' if (link, name) == FIXED_MOUNT else 'world_unresolved'
                result[category].append(dict(pair=[link, name], witness_m=gap))
        return result

    def screen_batch(self, qs, *, aperture=0., payload=None, target_core=None,
                     placement_gap_m=0., allow_lift_pad_contact=False,
                     allow_return_pad_overlap=False):
        """Batched :meth:`screen` with ``first_conflict=True`` semantics.

        Returns ``(results, feasible)`` where every result has the same keys
        as :meth:`screen` and reports the first conflict in source order.
        """
        qs = np.atleast_2d(np.asarray(qs, dtype=float))
        if not np.isfinite(qs).all() or not np.isfinite(aperture).all():
            raise ValueError('Collision screening requires finite joints and aperture')
        count = len(qs)
        poses = self.frames.evaluate_batch(qs, aperture)
        hull_bounds = getattr(self, 'hull_bounds', None)
        if hull_bounds is None:
            hull_bounds = self.hull_bounds = ArmHullBounds(self.shapes)
        entries_all, robot_bounds = hull_bounds.evaluate_batch(poses)
        pairs = self.pairs
        indices = self.pair_indices[:self.arm_pair_count]
        if payload is not None:
            tool_from_load, dimensions = payload
            dimensions = np.asarray(dimensions, dtype=float)
            transforms = poses['graspgen_base'] @ np.asarray(tool_from_load, dtype=float)
            half = np.abs(transforms[:, :3, :3]) @ (dimensions * .5)
            bounds = np.stack((transforms[:, :3, 3] - half,
                               transforms[:, :3, 3] + half), axis=1)
            entries_all.append(('payload', box_probe(dimensions), transforms, bounds))
            robot_bounds = np.concatenate((robot_bounds, bounds[None]))
            pairs = self.hand_payload_pairs
            indices = self.pair_indices
        results = [dict(self_unresolved=[], world_unresolved=[],
                        fixed_mount_contact=[]) for _ in range(count)]
        resolved = np.zeros(count, dtype=bool)
        if target_core is not None:
            target, size = target_core
            target = np.asarray(target, dtype=float)
            half = np.abs(target[:3, :3]) @ (np.asarray(size, dtype=float) * .5)
            center = target[:3, 3]
            target_bounds = (center - half, center + half)
            for name, hull, transforms, bounds in entries_all:
                if not name.startswith('rq_'):
                    continue
                suspects = np.flatnonzero(
                    np.maximum(bounds[:, 0] - target_bounds[1],
                               target_bounds[0] - bounds[:, 1]).max(1) <= 0.)
                if not len(suspects):
                    continue
                relative = rigid_relative_batch(
                    transforms[suspects],
                    np.broadcast_to(target, (len(suspects), 4, 4)))
                gap = hull.sufficient_gaps(relative[:, :3, 3], relative[:, :3, :3],
                                           np.asarray(size, dtype=float),
                                           minimum_gap_m=0.)
                for local in np.flatnonzero(gap < -.002):
                    index = suspects[local]
                    if resolved[index]:
                        continue
                    results[index]['world_unresolved'].append(dict(
                        pair=[name, 'observed_target_core'], witness_m=float(gap[local])))
                    resolved[index] = True
        _, idx_a, idx_b = indices.T
        bounds_gap = np.maximum(robot_bounds[idx_a][:, :, 0] - robot_bounds[idx_b][:, :, 1],
                                robot_bounds[idx_b][:, :, 0] - robot_bounds[idx_a][:, :, 1]).max(-1)
        for row in range(len(indices)):
            suspects = np.flatnonzero((bounds_gap[row] < 1e-6) & ~resolved)
            if not len(suspects):
                continue
            entry_a, entry_b = entries_all[idx_a[row]], entries_all[idx_b[row]]
            relative = rigid_relative_batch(entry_a[2][suspects], entry_b[2][suspects])
            gap = convex_pair_gaps_batch(entry_a[1], entry_b[1], relative, 1e-6)
            for local in np.flatnonzero(gap < 1e-6):
                index = suspects[local]
                if resolved[index]:
                    continue
                results[index]['self_unresolved'].append(dict(
                    pair=list(pairs[int(indices[row, 0])]),
                    witness_m=float(gap[local])))
                resolved[index] = True
        links = list(self.shapes) + (['payload'] if payload is not None else [])
        if not len(self.world_bounds):
            feasible = np.asarray([not result['self_unresolved']
                                   and not result['world_unresolved'] for result in results])
            return results, feasible
        world_low, world_high = self.world_bounds[:, 0], self.world_bounds[:, 1]
        gaps_world = np.maximum(robot_bounds[:, :, None, 0] - world_high[None, None],
                                world_low[None, None] - robot_bounds[:, :, None, 1]).max(-1)
        if payload is not None and placement_gap_m:
            gaps_world[-1][:, self.fixed_parcels] -= placement_gap_m
        by_link = {}
        for entry in entries_all:
            by_link.setdefault(entry[0], []).append(entry)
        order = {link: index for index, link in enumerate(links)}
        groups = {}
        for row, sample, world_index in zip(*np.where(gaps_world < 1e-6)):
            groups.setdefault((entries_all[row][0], int(world_index)), []).append(int(sample))
        for (link, world_index), samples in sorted(
                groups.items(), key=lambda entry: (order[entry[0][0]], entry[0][1])):
            samples = np.asarray([sample for sample in np.unique(samples)
                                  if not resolved[sample]])
            if not len(samples):
                continue
            name, pose, dims, _, world_hull = self.world[world_index]
            if (allow_lift_pad_contact and name.startswith('p1_observed_instance_')
                    and link in FINGER_PADS):
                continue
            required = max(1e-6, placement_gap_m if link == 'payload'
                           and self.fixed_parcels[world_index] else 0.)
            limit = (-RETURN_PAD_PARCEL_OVERLAP_M if allow_return_pad_overlap
                     and link in FINGER_PADS and self.fixed_parcels[world_index]
                     else required)
            gaps = np.empty((len(by_link[link]), len(samples)))
            for entry_index, (_, hull, transforms, _) in enumerate(by_link[link]):
                relative = rigid_relative_batch(
                    transforms[samples], np.broadcast_to(pose, (len(samples), 4, 4)))
                if world_hull is None:
                    gaps[entry_index] = hull.sufficient_gaps(
                        relative[:, :3, 3], relative[:, :3, :3], dims,
                        minimum_gap_m=required)
                else:
                    gaps[entry_index] = convex_pair_gaps_batch(hull, world_hull,
                                                               relative, required)
            violating = gaps < limit
            if (link, name) == FIXED_MOUNT:
                for column, index in enumerate(samples):
                    if violating[:, column].any():
                        results[index]['fixed_mount_contact'].append(dict(
                            pair=[link, name], witness_m=float(gaps[:, column].min())))
                continue
            for column, index in enumerate(samples):
                rows = np.flatnonzero(violating[:, column])
                if not len(rows):
                    continue
                results[index]['world_unresolved'].append(dict(
                    pair=[link, name], witness_m=float(gaps[rows[0], column])))
                resolved[index] = True
        feasible = np.asarray([not result['self_unresolved']
                               and not result['world_unresolved'] for result in results])
        return results, feasible


def run(directory, step):
    model = SourceClearance(directory)
    reach = json.loads((directory / 'reachability.json').read_text())['results']
    samples = [('home', np.zeros(len(ARM_JOINTS)), np.zeros(len(ARM_JOINTS)))]
    for i, row in enumerate(reach):
        if row['reachable']:
            samples.append((f'{row["zone"]}_{i}_pre_to_contact', np.asarray(row['pregrasp_joints_rad']),
                            np.asarray(row['contact_joints_rad'])))
    reports = []
    for label, start, end in samples:
        ticks = max(1, int(np.ceil(np.max(np.abs(end - start)) / step)))
        total = time.perf_counter()
        states = [model.screen(q) for q in np.linspace(start, end, ticks + 1)]
        elapsed = time.perf_counter() - total
        reports.append(dict(route=label, samples=len(states), check_wall_s=elapsed, states=states,
                            all_motion_samples_clear=not any(
                                state['self_unresolved'] or state['world_unresolved'] for state in states)))
    return dict(scope='Diagnostic joint interpolation only. Sampled source hulls against source hulls '
                      'and authored world OBBs. Not continuous motion certification or a grasp trial.',
                max_joint_step_rad=step, routes=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight_dir', type=Path)
    parser.add_argument('--max-joint-step-rad', type=float, default=.025)
    args = parser.parse_args()
    if not np.isfinite(args.max_joint_step_rad) or args.max_joint_step_rad <= 0.:
        parser.error('Joint sample step must be finite and strictly positive.')
    report = run(args.preflight_dir, args.max_joint_step_rad)
    (args.preflight_dir / 'source_route_probe.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps([{k: v for k, v in row.items() if k != 'states'} for row in report['routes']]))


if __name__ == '__main__':
    main()
