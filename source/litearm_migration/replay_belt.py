"""Isolated replay of an archived belt-local release, without robot motion."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from .conveyor import LiteArmConveyor, BeltObjects, contact_force


def run(scene, assets, step, dt, source, out):
    release = json.loads(Path(source).read_text())
    index = release['index']
    objects = scene['parcels']
    ids = torch.tensor([index], dtype=torch.long)
    adapter = BeltObjects(objects)
    held_trace = os.environ.get('LITEARM_BELT_HOLD_TRACE')
    if held_trace:
        from .assets import JOINT_NAMES
        robot = scene['robot']
        ids_arm = robot.find_joints(list(JOINT_NAMES), preserve_order=True)[0]
        samples = np.load(held_trace)['samples']
        selected = samples[np.argmin(abs(samples[:, 0]-float(os.environ['LITEARM_BELT_HOLD_TIME'])))]
        q = torch.tensor(selected[1:8][None], dtype=torch.float32)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=ids_arm)
        robot.set_joint_position_target(q, joint_ids=ids_arm)
        robot.set_joint_velocity_target(torch.zeros_like(q), joint_ids=ids_arm)
        drive_ids = robot.find_joints('rq_finger_joint')[0]
        event = json.loads((Path(source).parent/'release_event.json').read_text())
        angle = event['trace'][-1]['angle_rad']
        robot.write_joint_state_to_sim(torch.tensor([[angle]]), torch.zeros((1, 1)), joint_ids=drive_ids)
        robot.set_joint_position_target(torch.zeros((1, 1)), joint_ids=drive_ids)
        robot._grasp_motor_mode_override = 'position'
    adapter.write_object_pose_to_sim(torch.tensor([[release['position_world_m']+
        release['quaternion_wxyz']]], dtype=torch.float32), object_ids=ids)
    adapter.write_object_velocity_to_sim(torch.tensor([[release['velocity_world']]],
        dtype=torch.float32), object_ids=ids)
    belt = LiteArmConveyor(objects, assets, dt, support_force=lambda i: contact_force(scene, i))
    belt.queue(index, out, 0)
    trace = []
    def after():
        belt.after_step()
        p, q, v = belt.state(index)
        trace.append([*p, *q, *v])
    step(650, before=belt.before_step, after=after)
    np.savez_compressed(out/'belt_trace.npz', samples=trace, dt=dt)
    (out/'belt_replay.json').write_text(json.dumps(dict(records=belt.records,
        failures=belt.failures, source=str(source), robot_motion=False,
        held_release_trace=held_trace), indent=2)+'\n')
