"""Opt-in observations of rejected loaded states; never changes feasibility."""
import json
import os
from pathlib import Path

import numpy as np


def record(planner, names, positions, valid):
    destination = os.environ.get('LITEARM_COLLISION_DIAGNOSTICS')
    if not destination or getattr(planner, '_attached_payload_box', None) is None:
        return
    rejected = np.flatnonzero(~np.asarray(valid, dtype=bool))
    if not len(rejected):
        return
    from curobo.types.state import JointState
    from isaaclab_pipeline.contact_escape import obstacle_sphere_penetrations
    limit = int(os.environ.get('LITEARM_COLLISION_SAMPLE_LIMIT', '3'))
    if limit < 0:
        raise ValueError('Collision diagnostic sample limit must be nonnegative')
    count = len(rejected) if limit == 0 else min(limit, len(rejected))
    indices = rejected[np.unique(np.linspace(0, len(rejected)-1, count).astype(int))]
    rows = np.atleast_2d(np.asarray(positions))[indices]
    ordered = rows[:, [names.index(n) for n in planner.joint_names]]
    state = JointState.from_position(planner.tensor_args.to_device(np.ascontiguousarray(ordered)),
                                    joint_names=list(planner.joint_names))
    spheres = planner.motion_gen.compute_kinematics(state).robot_spheres.detach().cpu().numpy()
    model = planner.motion_gen.kinematics
    config = model.kinematics_config
    inverse_names = {int(v): k for k, v in config.link_name_to_idx_map.items()}
    links = [inverse_names[int(i)] for i in config.link_sphere_idx_map.cpu().numpy()]
    matrix = model.self_collision_config.collision_matrix.cpu().numpy()
    checker = planner.motion_gen.world_collision
    sizes, poses, enabled = [t[0].detach().cpu().numpy() for t in checker._cube_tensor_list]
    records = []
    for index, joints, balls in zip(indices, rows, spheres):
        world = []
        for i, name in enumerate(checker._env_obbs_names[0]):
            if not name or not enabled[i]:
                continue
            depth = obstacle_sphere_penetrations(balls, poses[i], sizes[i])
            for link in sorted(set(links)):
                values = depth[np.asarray(links) == link]
                maximum = float(np.max(values))
                if maximum > 0:
                    world.append(dict(link=link, obstacle=name, sphere_overlap_m=maximum))
        overlap = balls[:, 3, None]+balls[None, :, 3]-np.linalg.norm(
            balls[:, None, :3]-balls[None, :, :3], axis=-1)
        active = (balls[:, 3] > 0)
        pairs = {}
        for a, b in zip(*np.where(np.triu((overlap > 0) & (matrix > 0)
                                         & active[:, None] & active[None, :], 1))):
            key = tuple(sorted((links[a], links[b])))
            pairs[key] = max(pairs.get(key, 0.), float(overlap[a, b]))
        records.append(dict(sample_index=int(index), joint_names=list(names), joints=joints.tolist(),
            world_overlaps=sorted(world, key=lambda v: -v['sphere_overlap_m']),
            self_overlaps=[dict(links=list(k), sphere_overlap_m=v) for k, v in pairs.items()]))
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        stream.write(json.dumps(dict(batch_size=len(valid), rejected_count=len(rejected),
            target=planner._attached_payload_box['name'], samples=records,
            note='Broad-phase evidence only; final refiner already rejected these states.'))+'\n')
