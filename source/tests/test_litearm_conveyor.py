import json
from types import SimpleNamespace

import numpy as np
import torch

from litearm_migration import conveyor as module


def test_final_drain_includes_discharge_without_editing_v2():
    from litearm_migration.runtime_overlay import SUBSTITUTIONS
    old, new = SUBSTITUTIONS['grasp_piper_runtime.py'][0]
    assert old == 'while self.task.conveyor.tasks:'
    assert 'or self.task.conveyor.discharge_tasks' in new


def test_delivered_parcel_continues_then_gravity_takes_over(tmp_path, monkeypatch):
    monkeypatch.setattr(module.source.GraspConveyor, 'before_step', lambda self: None)
    monkeypatch.setattr(module, 'belt_geometry', lambda name: (np.eye(4), np.array([1.2, .3, .05])))
    conveyor = object.__new__(module.LiteArmConveyor)
    conveyor.dt = .02
    conveyor.tasks = []
    conveyor.failures = []
    conveyor.assets = [SimpleNamespace(dimensions_m=[.1, .1, .1])]*3
    writes, velocities = [], []
    conveyor.parcels = SimpleNamespace(
        write_object_pose_to_sim=lambda pose, **kw: writes.append(pose),
        write_object_velocity_to_sim=lambda v, **kw: velocities.append(v))
    task = dict(index=2, y=0., z=.7, quaternion=[1., 0., 0., 0.],
                object_ids=torch.tensor([2]), cycle_dir=tmp_path)
    conveyor.discharge_tasks = [task]
    position = np.array([1.05, 0., .7])
    conveyor.state = lambda index: (position, np.array([1., 0., 0., 0.]), np.zeros(6))
    conveyor.before_step()
    assert len(conveyor.discharge_tasks) == 1
    assert not writes and not velocities
    position[0] = 1.2
    conveyor.before_step()
    assert not conveyor.discharge_tasks
    assert not writes and not velocities
    assert json.loads((tmp_path/'conveyor_discharge.json').read_text())['mode'] == 'physx_contact_and_gravity_after_belt_end'
    conveyor.before_step()
    assert not writes and not velocities


def test_blocked_discharge_exits_with_explicit_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(module.source.GraspConveyor, 'before_step', lambda self: None)
    monkeypatch.setattr(module, 'belt_geometry', lambda name: (np.eye(4), np.array([1.2, .3, .05])))
    conveyor = object.__new__(module.LiteArmConveyor)
    conveyor.dt, conveyor.failures = .02, []
    conveyor.tasks = []
    conveyor.assets = [SimpleNamespace(dimensions_m=[.1, .1, .1])]*3
    conveyor.state = lambda index: (np.array([1.05, 0., .7]), np.array([1., 0., 0., 0.]), np.zeros(6))
    conveyor.discharge_tasks = [dict(index=2, cycle_dir=tmp_path,
        discharge_deadline_s=.01, discharge_elapsed_s=0.)]
    conveyor.before_step()
    assert not conveyor.discharge_tasks
    assert conveyor.failures[0]['reason'] == 'Physical end-of-belt discharge stalled'
    assert (tmp_path/'conveyor_discharge_failure.json').exists()


def test_delivery_handoff_and_failed_contact_evidence(tmp_path, monkeypatch):
    conveyor = object.__new__(module.LiteArmConveyor)
    task = dict(index=2, cycle_dir=tmp_path, support_history=[[.1, 0., 0., 0.]])
    conveyor.tasks, conveyor.records, conveyor.failures = [task], [], []
    conveyor.discharge_tasks = []
    def delivered(self):
        self.records.append(dict(index=2))
        self.tasks = []
    monkeypatch.setattr(module.source.GraspConveyor, 'after_step', delivered)
    conveyor.after_step()
    assert conveyor.discharge_tasks == [task]
    conveyor.tasks = [task]
    def failed(self):
        self.failures.append(dict(index=2, reason='Physical belt landing not verified'))
        self.tasks = []
    monkeypatch.setattr(module.source.GraspConveyor, 'after_step', failed)
    conveyor.after_step()
    report = json.loads((tmp_path/'litearm_landing_diagnostics.json').read_text())
    assert report['coordinate_frame'] == 'placement_belt'
    assert report['force_samples_time_xyz'] == task['support_history']


def test_physical_belt_never_invokes_pose_driven_source_control(monkeypatch):
    conveyor = object.__new__(module.LiteArmConveyor)
    conveyor.dt = .002
    conveyor.discharge_tasks = []
    landing = dict(index=0, phase='landing')
    drive = dict(index=1, phase='drive')
    conveyor.tasks = [landing, drive]
    seen = []
    monkeypatch.setattr(module.source.GraspConveyor, 'before_step',
                        lambda self: seen.append(list(self.tasks)))
    monkeypatch.setattr(module, 'belt_geometry', lambda name: (None, [1.2, .3, .05]))
    conveyor.before_step()
    assert not seen
    assert conveyor.tasks == [landing, drive]
