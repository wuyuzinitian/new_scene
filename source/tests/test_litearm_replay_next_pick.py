import json
from types import SimpleNamespace

import pytest

from litearm_migration.replay_next_pick import load_inputs, restore_retry_state


@pytest.mark.parametrize('bad', ['rank', 'gt', None])
def test_load_only_matching_rgbd_prediction(tmp_path, bad):
    filename = tmp_path/'grasp_predictions.npz'
    (tmp_path/'planning_world_rank_0.json').write_text(json.dumps(dict(
        perception_predictions=str(filename), selected_instance_rank=0,
        source_retry_state=dict(schema_version=1))))
    (tmp_path/'grasp_metadata.json').write_text(json.dumps(dict(
        selected_instance_rank=int(bad == 'rank'), gt_used=bad == 'gt', h5_used=False)))
    if bad:
        with pytest.raises(ValueError):
            load_inputs(tmp_path)
    else:
        _, response = load_inputs(tmp_path)
        assert response['predictions'] == str(filename)


def test_replay_restores_released_obstacle_and_failed_extraction_state():
    snapshot = SimpleNamespace()
    restore_retry_state(snapshot, dict(finished_indices=[0], deferred_indices=[1],
        failed_poses_robot_m=[], released_departure_obstacle='parcel_00',
        extraction_registry=dict(maximum_attempts=2, tolerance_m=.04,
            records=[dict(center=[.1, 0., 0.], size=[.05, .1, .15], attempts=2)])))
    assert snapshot.finished == {0}
    assert snapshot.deferred == {1}
    assert snapshot.released_departure_target == 'parcel_00'
    assert snapshot.source_failed_extractions.blocked(dict(center=[.1, 0., 0.],
                                                            dimensions=[.05, .1, .15]))
