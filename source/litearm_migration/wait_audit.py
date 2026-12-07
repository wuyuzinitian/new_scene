"""Summarize observed task waits; overlapping measurements are not additive."""
import argparse
import json
from pathlib import Path

import numpy as np

WAIT_BUDGET_STAGES = ('lookahead_endpoint_wait', 'loaded_hint_wait', 'actual_loaded_planning')


def wait_budget(stages):
    if stages is None:
        return None
    totals = {name: 0. for name in WAIT_BUDGET_STAGES}
    for event in stages:
        name = event.get('stage')
        if name in totals:
            value = float(event['wall_duration_s'])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid wait duration for {name}: {value}')
            totals[name] += value
    total = sum(totals.values())
    return dict(stage_wall_s=totals, total_s=total, below_3s=total < 3.)


def lookahead_breakdown(directory):
    samples = []
    for path in sorted(directory.glob('cycle_????/existing_planning_wait.json')):
        row = json.loads(path.read_text())
        timeline = row.get('timeline_from_perception_submit_s', {})
        began = timeline.get('endpoint_wait_began')
        done = timeline.get('perception_done')
        wall = row.get('wall_s')
        if (row.get('outcome') != 'existing_result_ready' or began is None
                or done is None or wall is None):
            continue
        perception = min(wall, max(0., done - began))
        samples.append(dict(cycle=row['cycle'], wall_s=wall,
                            perception_tail_s=perception, post_perception_tail_s=wall - perception))
    return dict(samples=samples,
                perception_tail_s=sum(row['perception_tail_s'] for row in samples),
                post_perception_tail_s=sum(row['post_perception_tail_s'] for row in samples))


def summarize(directory):
    directory = Path(directory)
    summary = json.loads((directory / 'run_summary.json').read_text())
    timing_file = directory / 'timing_summary.json'
    recorded_stages = json.loads(timing_file.read_text()).get('stages') if timing_file.exists() else None
    stages = recorded_stages or []
    event_names = {'foreground_planning_wait': 'foreground_grasp_planning',
                   'held_loaded_fallback_wait': 'actual_loaded_planning'}
    metrics = {}
    definitions = {
        'foreground_planning_wait': ('foreground_planning.json', 'wait_s'),
        'held_loaded_fallback_wait': ('actual_loaded_fallback.json', 'wait_s'),
        'release_to_next_motion': ('release_to_next_motion.json', 'wall_s'),
    }
    for name, (filename, key) in definitions.items():
        samples = []
        for file in sorted(directory.glob('cycle_????/' + filename)):
            value = json.loads(file.read_text()).get(key)
            if value is not None:
                samples.append({'cycle': file.parent.name, 'seconds': float(value)})
        event_samples = [dict(event_index=i, seconds=float(event['wall_duration_s']))
                         for i, event in enumerate(stages)
                         if event.get('stage') == event_names.get(name)
                         and event.get('wall_duration_s') is not None]
        source = 'cycle_artifacts'
        if event_samples:
            samples = event_samples
            source = 'timing_summary_events'
        values = [v['seconds'] for v in samples]
        metrics[name] = dict(samples=samples, count=len(values),
            source=source,
            total_s=sum(values), mean_s=float(np.mean(values)) if values else None,
            max_s=max(values) if values else None)
    return dict(run=str(directory), successful_picks=summary['successful_picks'],
        completed_belt_deliveries=len(list(directory.glob('cycle_????/conveyor_delivery.json'))),
        conveyor_failures=len(summary.get('conveyor_failures', [])),
        stop_reason=summary['stop_reason'], task_wall_s=summary['task_wall_duration_s'],
        scope='Observed wall waits, not simulation motion time. Release intervals include '
              'foreground planning and failed cycles; do not sum overlapping metrics. '
              'Missing fallback artifacts are not inferred to be zero total held wait.',
        wait_budget=wait_budget(recorded_stages), lookahead_breakdown=lookahead_breakdown(directory),
        metrics=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    result = json.dumps(summarize(args.directory), indent=2)
    if args.out:
        args.out.write_text(result + '\n')
    print(result)


if __name__ == '__main__':
    main()
