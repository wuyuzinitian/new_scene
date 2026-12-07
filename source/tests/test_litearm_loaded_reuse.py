import hashlib
import json
import threading
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from litearm_migration.lift_paths import LiftPathChecks
from litearm_migration.runtime_overlay import SUBSTITUTIONS
from litearm_migration.loaded_reuse import (
    can_revalidate_prefix, consume_prefix, rebind_with_rejection_trace,
    record_release_rejection, retain_prefix,
)


@pytest.fixture(autouse=True)
def enable_experiment(monkeypatch):
    monkeypatch.setenv('LITEARM_LOADED_PROOF_CACHE', '1')
    monkeypatch.setenv('LITEARM_REUSE_REJECTED_PREFIX', '1')


class Planner(LiftPathChecks):
    _motion_gen_lock = threading.RLock()
    reuse_loaded_collision_proofs = True

    def __init__(self):
        self._attached_payload_box = dict(name='parcel', offset=0)
        self.world = 0
        self.calls = 0
        self.fail = False

    def _collision_proof_key(self, names, rows, policy):
        value = [names, np.asarray(rows).tolist(), policy, self.world, self._attached_payload_box]
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    def _loaded_states_without_exit(self, names, rows):
        self.calls += 1
        return np.full(len(rows), not self.fail, dtype=bool)


def test_loaded_proof_reused_and_isolated_from_report_mutation():
    planner = Planner()
    path = np.zeros((10, 1))
    first = planner.check_attached_transfer(['q'], path, 'parcel')
    first['passed'] = False
    second = planner.check_attached_transfer(['q'], path, 'parcel')
    assert second['passed'] and second['loaded_curve_proof_reused']
    assert planner.calls == 1
    key = planner._loaded_collision_key(['q'], path)
    assert planner._loaded_collision_proof[0] == key
    assert planner._loaded_collision_proof[1]['passed']


def test_world_payload_path_and_enable_switch_invalidate():
    planner = Planner()
    path = np.zeros((10, 1))
    planner.check_attached_transfer(['q'], path, 'parcel')
    planner.world = 1
    planner.check_attached_transfer(['q'], path, 'parcel')
    planner._attached_payload_box['offset'] = 1
    planner.check_attached_transfer(['q'], path, 'parcel')
    path[-1] = 1
    planner.check_attached_transfer(['q'], path, 'parcel')
    planner.reuse_loaded_collision_proofs = False
    planner.check_attached_transfer(['q'], path, 'parcel')
    assert planner.calls == 5


def test_rejections_are_not_cached_or_relabelled_as_payload_collisions():
    planner = Planner()
    planner.fail = True
    path = np.zeros((10, 1))
    for _ in range(2):
        report = planner.check_attached_transfer(['q'], path, 'parcel')
        assert not report['passed']
        assert report['litearm_prefix_revalidation_required']
        assert 'payload_obb' not in report
    assert planner.calls == 2


def test_derived_prefix_repair_keeps_original_validation_call():
    from litearm_migration.assets import ROOT
    source = (ROOT / 'isaaclab_pipeline/piper_selection_runtime.py').read_text()
    for old, new in SUBSTITUTIONS['piper_selection_runtime.py']:
        assert old in source
        source = source.replace(old, new)
    assert 'can_revalidate_prefix(cached_block, cached_validation)' in source
    assert 'revalidate_cached_lift_prefix(self.planner, cached_validation' in source
    compile(source, '<litearm-derived>', 'exec')


def test_original_prefix_revalidation_still_rejects_collision(monkeypatch):
    from isaaclab_pipeline import extraction_routes as routes
    module = ModuleType('isaaclab_pipeline.curobo_planner')
    module.PlannedTrajectory = lambda *a, **kw: SimpleNamespace(args=a, **kw)
    monkeypatch.setitem(sys.modules, 'isaaclab_pipeline.curobo_planner', module)
    monkeypatch.setattr(routes, 'planned_lift_gains', lambda *a: (.12, .12))
    planner = SimpleNamespace(
        check_source_joint_limits=lambda *a: dict(passed=True),
        check_attached_transfer=lambda *a: dict(passed=False),
        check_state=lambda *a: (True, 'clear'))
    report = dict(lift_prefix_proposal=dict(target='parcel', joint_names=['q'],
        positions_rad=[[0.], [.1]], interpolation_dt=.02))
    args = (planner, report, ['q'], [0.], 'parcel', .1, lambda q: q)
    route, proof = routes.revalidate_cached_lift_prefix(*args)
    assert route is None and proof['reason'] == 'lift_prefix_collision'
    planner.check_attached_transfer = lambda *a: dict(passed=True)
    route, proof = routes.revalidate_cached_lift_prefix(*args)
    assert route is not None and proof['passed']
    assert proof['scope'] == 'lift_prefix_only_complete_delivery_still_required'


def test_rejected_prefix_survives_private_snapshot_without_executable_route():
    import copy
    task = SimpleNamespace()
    report = dict(actual_loaded_reuse=dict(
        collision_check=dict(passed=False, litearm_prefix_revalidation_required=True),
        lift_prefix_proposal=dict(target='parcel', positions_rad=[[0.], [.1]])))
    retain_prefix(task, report)
    snapshot = copy.copy(task)
    report['actual_loaded_reuse']['lift_prefix_proposal']['target'] = 'changed'
    runner = SimpleNamespace(task=snapshot, actual_load_parameters={})
    result = consume_prefix(runner, 'parcel')
    assert result['lift_prefix_proposal']['target'] == 'parcel'
    assert not result['collision_check']['passed']
    assert consume_prefix(runner, 'parcel') is None
    assert consume_prefix(SimpleNamespace(task=task, actual_load_parameters={}), 'other') is None


def test_background_cannot_consume_measured_prefix():
    task = SimpleNamespace(_litearm_rejected_prefix={'lift_prefix_proposal': {'target': 'parcel'}})
    assert consume_prefix(SimpleNamespace(task=task), 'parcel') is None
    assert task._litearm_rejected_prefix is not None


def test_outside_release_reuses_only_an_unchecked_prefix():
    chain = SimpleNamespace(joint_names=['q'], positions=np.arange(5.)[:, None],
                            interpolation_dt=.02)
    proof = dict(accepted=True, collision_check=dict(passed=True))
    report = dict(reason='actual_payload_outside_release_region', actual_loaded_reuse=proof)
    record_release_rejection(report, 'parcel', chain, 2)
    task = SimpleNamespace()
    retain_prefix(task, report)
    retained = consume_prefix(SimpleNamespace(task=task, actual_load_parameters={}), 'parcel')
    assert can_revalidate_prefix(retained['collision_check'], retained)
    assert retained['lift_prefix_proposal']['positions_rad'] == [[0.], [1.], [2.]]
    assert retained['lift_prefix_proposal']['checked'] is False
    assert 'positions_rad' not in retained


def test_rejection_recording_preserves_result_and_restores_planner_flag(monkeypatch):
    planner = SimpleNamespace(record_loaded_reuse_failure=False)
    adapter = SimpleNamespace(planner=planner)
    original = (None, {'reason': 'actual_loaded_world_rejected'})

    def bind(_adapter):
        assert planner.record_loaded_reuse_failure
        return original

    monkeypatch.setenv('LITEARM_CAPTURE_LOADED_REJECTIONS', '1')
    assert rebind_with_rejection_trace(bind, adapter) is original
    assert planner.record_loaded_reuse_failure is False


def test_experiments_remain_off_when_unset(monkeypatch):
    monkeypatch.delenv('LITEARM_LOADED_PROOF_CACHE')
    monkeypatch.delenv('LITEARM_REUSE_REJECTED_PREFIX')
    planner = Planner()
    rows = np.zeros((10, 1))
    planner.check_attached_transfer(['q'], rows, 'parcel')
    planner.check_attached_transfer(['q'], rows, 'parcel')
    assert planner.calls == 2
    task = SimpleNamespace(_litearm_rejected_prefix={'lift_prefix_proposal': {'target': 'parcel'}})
    assert consume_prefix(SimpleNamespace(task=task, actual_load_parameters={}), 'parcel') is None
