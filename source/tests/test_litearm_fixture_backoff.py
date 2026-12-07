from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from litearm_migration.fixture_backoff import batched_fixture_clearance, prepare_rejected


def test_batched_clearance_matches_reference_on_rotated_boxes():
    rng = np.random.default_rng(42)
    rotation = lambda q: Rotation.from_quat(q).as_matrix()
    boxes = [dict(name=str(i), center=rng.normal(size=3), dimensions=rng.uniform(.1, 2., 3),
                  quaternion_wxyz=Rotation.random(random_state=rng).as_quat()) for i in range(20)]
    query = batched_fixture_clearance(boxes, rotation)
    for _ in range(20):
        points = rng.normal(size=(250, 3))
        ref = {}
        for box in boxes:
            excess = abs((points - box['center']) @ rotation(box['quaternion_wxyz'])) - box['dimensions'] / 2
            ref[box['name']] = (np.linalg.norm(np.maximum(excess, 0.), axis=1)
                                + np.minimum(excess.max(axis=1), 0.)).min()
        distance, name = query(points)
        assert name == min(ref, key=ref.get)
        np.testing.assert_allclose(distance, ref[name], rtol=0., atol=1e-14)


def test_only_rejected_original_contacts_compute_backoff():
    runner = SimpleNamespace(task=object(), lazy_fixture_supports=(
        [{'name': 'slope'}], [{'name': 'parcel'}, {'name': 'neighbor'}], .06),
        lazy_fixture_results={}, target_contexts={'parcel': {'points': 'points'}})
    candidates = [SimpleNamespace(source_index=i, insertion_backoff_m=offset,
                                  target_name='parcel', pose=i)
                  for i, offset in enumerate((0., 0., .02))]
    calls = []

    def compute(task, pose, points, supports, *, maximum_backoff_m):
        calls.append((pose, points, [box['name'] for box in supports], maximum_backoff_m))
        return ('backoff', pose), {}

    pairs = {(0, 0): {'success': True}}
    for _ in range(2):
        prepare_rejected(runner, candidates, pairs, compute)
    assert calls == [(1, 'points', ['slope', 'neighbor'], .06)]
    assert candidates[1].fixture_backoff == ('backoff', 1)
    assert not hasattr(candidates[0], 'fixture_backoff')
