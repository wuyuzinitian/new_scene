import json

import numpy as np

from p1_migration import online_probe


def test_later_instance_is_searched_without_repeating_the_first_plans(tmp_path, monkeypatch):
    monkeypatch.setattr(online_probe, 'ArmIK', lambda _: None)
    monkeypatch.setattr(online_probe, 'aperture_model', lambda _: None)
    monkeypatch.setattr(online_probe.transport_probe, 'estimate_payload',
                        lambda *args, **kwargs: (np.eye(4), np.full(3, .1)))
    (tmp_path / 'asset_preflight.json').write_text(json.dumps(dict(
        robot_axes_world=np.eye(3).tolist(), feed_axes_world=np.eye(3).tolist(),
        feed_center_m=[0, 0, 0], robot_base_m=[0, 0, 0])))
    (tmp_path / 'perception_request.json').write_text('{}')
    searched = []

    def plan(*args, **kwargs):
        rank = args[8]
        searched.append(rank)
        assert len(args[5]) == 2  # All other observed parcels remain collision obstacles.
        if rank == 2:
            return tmp_path, dict(rank=15, contact_center_shift_m=0.), tmp_path, {}

    monkeypatch.setattr(online_probe, 'plan_instance', plan)

    class Worker:
        def request(self, request, *, retry):
            first = request['first_instance_batch_only']
            assert request['reuse_frame_observation']
            np.savez(tmp_path / 'observed_instances.npz',
                     predicted_mask_indices=[0, 1] if first else [0, 1, 2])
            return dict(predictions=str(tmp_path / 'predictions.npz'),
                        metadata=dict(timings={}, distinct_sam_indices=[0, 1, 2],
                                      observation_cache=dict(hit=not first)))

    result = online_probe.prepare(tmp_path, tmp_path, .008, Worker(), 0., 0., extended_release=True)
    assert result[1] == 15
    assert searched == [0, 1, 2]
