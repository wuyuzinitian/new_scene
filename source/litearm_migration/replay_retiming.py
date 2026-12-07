"""Reproduce a saved LiteArm timing rejection without moving the robot."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rejection', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--adapted', action='store_true')
    args = parser.parse_args()
    if args.adapted:
        from .runtime_overlay import install
        install()
    from isaaclab_pipeline import dynamic_retiming as source
    from .runtime_assets import DYNAMICS_URDF
    request = json.loads(args.rejection.read_text())
    request = request.get('request', request)
    positions = (np.asarray(request['positions'], dtype=float) if 'positions' in request
                 else np.load(request['source_plan'])['source'])
    model = source.RobotDynamics(DYNAMICS_URDF, request['parameters'])
    original = source.validate_nested_path_intervals
    records = []
    def inspect(path, grid, speeds, dynamics):
        report, bad = original(path, grid, speeds, dynamics)
        records.append(dict(**report, grid_count=len(grid), bad_count=len(bad),
                            min_interval=float(np.diff(grid).min()),
                            max_path_speed=float(np.max(speeds))))
        return report, bad
    source.validate_nested_path_intervals = inspect
    try:
        values, report = source.retime(positions, model, export_trajectory_samples=True)
        _, _, original_curve = source.source_cubic_path(positions, model.parameters['path_interpolation'])
        result = dict(passed=True, report=report,
            source_geometry_coefficient_error=float(np.max(abs(original_curve.c-values['path_spline_coefficients']))),
            sampled_max_speed=np.max(abs(values['velocities']), axis=0).tolist(),
            sampled_max_acceleration=np.max(abs(values['accelerations']), axis=0).tolist(),
            sampled_max_torque=np.max(abs(values['torques']), axis=0).tolist())
        np.savez(args.out.with_suffix('.npz'), **values)
    except Exception as error:
        result = dict(passed=False, error=str(error))
    result['iterations'] = records
    args.out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
