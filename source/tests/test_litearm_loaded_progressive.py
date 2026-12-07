from threading import RLock

import numpy as np

from litearm_migration.lift_paths import LiftPathChecks


class Probe(LiftPathChecks):
    def __init__(self, bad=()):
        self.bad = set(bad)
        self.queries = []
        self._motion_gen_lock = RLock()
        self._attached_payload_box = {'name': 'parcel'}

    def _loaded_states_without_exit(self, names, rows):
        self.queries.append(rows.copy())
        self.last_initial_contact_exemptions = [{'anchor': float(rows[0, 0])}]
        return np.asarray([float(r[0]) not in self.bad for r in rows])


def test_success_checks_every_state():
    p = Probe()
    path = np.arange(101, dtype=float)[:, None]
    proof = p._loaded_path_proofs(['q'], [path])[0]
    assert proof['passed'] and proof['checked_sample_count'] == 101
    assert set(np.vstack(p.queries)[:, 0]) == set(path[:, 0])
    assert all(q[0, 0] == 0 for q in p.queries)


def test_bad_midpoint_rejects_without_remaining_work():
    p = Probe([50])
    proof = p._loaded_path_proofs(['q'], [np.arange(101)[:, None]])[0]
    assert not proof['passed'] and proof['early_rejected']
    assert proof['invalid_sample_indices'] == [50]
    assert proof['checked_sample_count'] == 5 and len(p.queries) == 1


def test_unprobed_collision_is_not_skipped():
    p = Probe([13])
    proof = p._loaded_path_proofs(['q'], [np.arange(101)[:, None]])[0]
    assert not proof['passed'] and not proof['early_rejected']
    assert proof['invalid_sample_indices'] == [13]
    assert proof['checked_sample_count'] == 101


def test_mixed_paths_preserve_decisions_and_each_start(monkeypatch):
    paths = [np.arange(101)[:, None], np.linspace(0, 200, 101)[:, None], np.arange(300, 401)[:, None]]
    fast = Probe([13, 100])
    quick = fast._loaded_path_proofs(['q'], paths)
    monkeypatch.setenv('LITEARM_PROGRESSIVE_LOADED_CHECKS', '0')
    full = Probe([13, 100])._loaded_path_proofs(['q'], paths)
    assert [p['passed'] for p in quick] == [p['passed'] for p in full] == [False, False, True]
    assert [p['initial_contact_pair_exemptions'] for p in quick] == [p['initial_contact_pair_exemptions'] for p in full]


def test_identical_paths_share_work_not_reports():
    good = np.arange(101.)[:, None]
    bad = np.arange(200., 301.)[:, None]
    planner = Probe([250])
    reports = planner._loaded_path_proofs(['q'], [good, bad, good.copy(), bad.copy()])
    reference = Probe([250])
    expected = reference._loaded_path_proofs(['q'], [good, bad])
    assert reports == expected * 2
    assert sum(map(len, planner.queries)) == sum(map(len, reference.queries))
    assert reports[0] is not reports[2]
    assert reports[1]['collision_failures'] is not reports[3]['collision_failures']


def test_shared_samples_preserve_anchor_and_failure_indices(monkeypatch):
    monkeypatch.setenv('LITEARM_PROGRESSIVE_LOADED_CHECKS', '0')
    a = np.array([[10.], [5.], [3.], [2.]])
    b = np.array([[10.], [6.], [5.], [1.]])
    planner = Probe([5])
    proofs = planner._loaded_path_proofs(['q'], [a, b])
    assert [p['invalid_sample_indices'] for p in proofs] == [[1], [2]]
    assert planner.queries[0][:, 0].tolist() == [10., 5., 3., 2., 6., 1.]
    assert all(p['initial_contact_pair_exemptions'] == [{'anchor': 10.}] for p in proofs)


def test_first_valid_only_does_not_check_later_batches(monkeypatch):
    monkeypatch.setenv('LITEARM_LAZY_LOADED_CHECKS', '1')
    paths = [np.arange(i * 100., i * 100. + 20.)[:, None] for i in range(9)]
    probe = Probe()
    result = probe.check_attached_transfer_batch(['q'], paths, 'parcel', first_valid_only=True)
    assert len(result) == 1 and result[0]['passed']
    assert {v for q in probe.queries for v in q[:, 0]} == set(paths[0][:, 0])

    probe = Probe([0., 100.])
    result = probe.check_attached_transfer_batch(['q'], paths, 'parcel', first_valid_only=True)
    expected = Probe([0., 100.]).check_attached_transfer_batch(['q'], paths, 'parcel')
    assert result == expected[:3]
    assert max(v for q in probe.queries for v in q[:, 0]) < 500


def test_first_valid_only_reports_every_path_if_none_pass():
    paths = [np.arange(i * 100., i * 100. + 20.)[:, None] for i in range(6)]
    bad = [p[0, 0] for p in paths]
    result = Probe(bad).check_attached_transfer_batch(['q'], paths, 'parcel', first_valid_only=True)
    assert result == Probe(bad).check_attached_transfer_batch(['q'], paths, 'parcel')
