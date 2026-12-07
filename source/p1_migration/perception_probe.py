"""Measure the unmodified grasp worker on a captured P1 scene observation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from isaaclab_pipeline.grasp_worker_client import GraspWorker


def run(directory, repeats):
    request = json.loads((directory / 'perception_request.json').read_text())
    request.update(preserve_original_grasps=True, predict_all_instances=True,
                   reuse_frame_observation=False)
    begin = time.perf_counter()
    worker = GraspWorker(directory)
    startup = time.perf_counter() - begin
    rows = []
    try:
        for i in range(repeats):
            out = directory / 'perception' / f'request_{i:02d}'
            begin = time.perf_counter()
            try:
                response = worker.request(dict(request, id=f'p1_camera_probe_{i}', out_dir=str(out)),
                                          retry=False)
            except RuntimeError as exc:
                response = dict(ok=False, error=str(exc))
            rows.append(dict(request_wall_s=time.perf_counter() - begin, response=response))
    finally:
        worker.close()
    steady_ok = [row['request_wall_s'] for row in rows[1:] if row['response']['ok']]
    return dict(worker_startup_s=startup, requests=rows,
                warm_success_median_s=float(np.median(steady_ok)) if steady_ok else None,
                scope='Same captured frame, observation cache disabled; not independent closed-loop picks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_dir', type=Path)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    directory = args.capture_dir.resolve()
    report = run(directory, args.repeats)
    (directory / 'worker_probe.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(worker_startup_s=report['worker_startup_s'],
                          warm_success_median_s=report['warm_success_median_s'],
                          requests=[dict(wall_s=row['request_wall_s'], ok=row['response']['ok'],
                                         error=row['response'].get('error')) for row in report['requests']])))


if __name__ == '__main__':
    main()
