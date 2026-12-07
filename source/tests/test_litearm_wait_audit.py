import json

from litearm_migration.wait_audit import summarize


def test_multiple_searches_in_one_cycle_are_not_lost(tmp_path):
    (tmp_path/'run_summary.json').write_text(json.dumps(dict(
        successful_picks=0, stop_reason='test', task_wall_duration_s=10.)))
    cycle = tmp_path/'cycle_0000'
    cycle.mkdir()
    (cycle/'foreground_planning.json').write_text(json.dumps(dict(wait_s=2.)))
    (tmp_path/'timing_summary.json').write_text(json.dumps(dict(stages=[
        dict(stage='foreground_grasp_planning', wall_duration_s=3.),
        dict(stage='foreground_grasp_planning', wall_duration_s=2.)])))
    metric = summarize(tmp_path)['metrics']['foreground_planning_wait']
    assert metric['count'] == 2
    assert metric['total_s'] == 5.
    assert metric['source'] == 'timing_summary_events'
    (tmp_path/'timing_summary.json').unlink()
    metric = summarize(tmp_path)['metrics']['foreground_planning_wait']
    assert metric['total_s'] == 2.
    assert metric['source'] == 'cycle_artifacts'
def test_wait_budget_counts_only_blocking_stages():
    from litearm_migration.wait_audit import wait_budget

    samples = [
        {'stage': 'lookahead_endpoint_wait', 'wall_duration_s': 1.25},
        {'stage': 'loaded_hint_wait', 'wall_duration_s': .75},
        {'stage': 'actual_loaded_planning', 'wall_duration_s': 1.},
        {'stage': 'foreground_grasp_planning', 'wall_duration_s': 20.},
    ]
    assert wait_budget(samples)['total_s'] == 3.
    assert not wait_budget(samples)['below_3s']
    assert wait_budget(samples[:2])['below_3s']
    assert wait_budget(None) is None

def test_lookahead_breakdown_clips_to_wait_window(tmp_path):
    import json

    from litearm_migration.wait_audit import lookahead_breakdown

    for cycle, done in enumerate((1., 2.25, 4.)):
        directory = tmp_path / f'cycle_{cycle:04d}'
        directory.mkdir()
        (directory / 'existing_planning_wait.json').write_text(json.dumps({
            'cycle': cycle, 'wall_s': 1., 'outcome': 'existing_result_ready',
            'timeline_from_perception_submit_s': {'endpoint_wait_began': 2., 'perception_done': done},
        }))
    report = lookahead_breakdown(tmp_path)
    assert report['perception_tail_s'] == 1.25
    assert report['post_perception_tail_s'] == 1.75

