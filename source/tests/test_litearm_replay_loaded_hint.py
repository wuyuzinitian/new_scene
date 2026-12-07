import json

import numpy as np
import pytest

from litearm_migration.replay_loaded_hint import archived_inputs


def fixture(tmp_path, target_index=1):
    directory = tmp_path/'cycle_0002'
    directory.mkdir()
    grasp = dict(target=dict(name='parcel_01', index=1, center=[0., 0., 0.]),
                 candidate=82, score=.8, pose=np.eye(4).tolist(), observed_target_box={},
                 predicted_pad_contact={}, planned_lift_delta_m=[0., 0., .12])
    boxes = [dict(name='parcel_00', index=0), dict(name='parcel_01', index=target_index,
                                                    center=[.02, 0., 0.])]
    picks = [dict(target='parcel_00', cycle=1), dict(target='parcel_01', cycle=2)]
    (directory/'selected_grasp.json').write_text(json.dumps(grasp))
    (directory/'loaded_hint_wait_model.json').write_text(json.dumps(dict(boxes=boxes)))
    (tmp_path/'run_summary.json').write_text(json.dumps(dict(picks=picks)))
    np.savez(directory/'trajectory_04_approach_contact.npz',
             positions=np.array([[0., 0.], [.1, .2]]), joint_names=['j1', 'j2'])
    return directory


def test_replay_binds_to_measured_world_and_uses_recorded_contact(tmp_path):
    _, choice, names, contact, finished = archived_inputs(fixture(tmp_path))
    assert names == ('j1', 'j2')
    assert choice['target']['center'] == [.02, 0., 0.]
    assert choice['candidate'] == 82
    assert finished == {0}
    np.testing.assert_array_equal(contact, [.1, .2])
    np.testing.assert_array_equal(choice['contact'].positions, [[.1, .2]])


def test_replay_rejects_wrong_target_identity(tmp_path):
    with pytest.raises(ValueError, match='target identity'):
        archived_inputs(fixture(tmp_path, target_index=3))
