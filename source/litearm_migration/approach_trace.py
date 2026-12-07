"""Opt-in snapshots for paired replay of the pre-grasp joint TrajOpt call."""
from itertools import count
import json
import os
from pathlib import Path

import numpy as np


_sequence = count()


def capture(planner, names, start, ordered_goals):
    destination = os.environ.get('LITEARM_APPROACH_TRACE_DIR')
    if not destination:
        return
    raw = planner.motion_gen
    checker = raw.world_collision
    enabled = checker._cube_tensor_list[2][0].detach().cpu().numpy()
    flags = {name: bool(enabled[i]) for i, name in enumerate(checker._env_obbs_names[0]) if name}
    boxes = [box for name, box in planner._collision_cuboids.items() if flags.get(name, False)]
    state = raw.kinematics.kinematics_config.fixed_transforms.detach().cpu().numpy()
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f'trajopt_{os.getpid()}_{next(_sequence):04d}.npz',
             joint_names=planner.joint_names,
             start=np.asarray(start)[[names.index(name) for name in planner.joint_names]],
             goals=ordered_goals, fixed_transforms=state,
             enabled_boxes=json.dumps(boxes, default=lambda value: np.asarray(value).tolist()))
