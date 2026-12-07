"""Offline native collision replay of an archived failed loaded query."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-hulls', action='store_true')
    parser.add_argument('--original-payload', action='store_true')
    parser.add_argument('--compare-progressive', action='store_true')
    parser.add_argument('--compare-ordered', action='store_true')
    parser.add_argument('--release-endpoints', action='store_true')
    parser.add_argument('--transport-probe', action='store_true')
    parser.add_argument('--integrated-transport-probe', action='store_true')
    parser.add_argument('--diagnostic-exclude', help='Offline attribution only; never executes a path')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from .bootstrap import install
    install()
    from .planner import LiteArmPlanner
    from .assets import JOINT_NAMES
    from isaaclab_pipeline.grasp_kinematics import GraspHandKinematics
    from isaaclab_pipeline.geometry import matrix_to_quat_wxyz
    world = json.loads((args.directory/'source_loaded_failure_world.json').read_text())
    details = json.loads((args.directory/'source_loaded_failure_details.json').read_text())
    targets = [r['position_m'] for r in details.get('extraction_attempts', []) if r.get('position_m')]
    planner = LiteArmPlanner(warmup=False)
    hand = GraspHandKinematics(planner)
    hand.set_angle(world['hand_joints_rad'][0])
    boxes = world['static_boxes']+world['parcel_collision_boxes']
    planner.update_world(boxes)
    if args.source_hulls:
        from types import SimpleNamespace
        import trimesh
        from isaaclab_pipeline.grasp_pad_narrowphase import SourceHullPadRefiner
        covers = json.loads((args.directory.parents[1]/'parcel_collision_covers.json').read_text())['covers']
        assets = []
        for box in sorted(world['boxes'], key=lambda b: b['index']):
            path = Path(covers[str(box['index'])]['source_obj'])
            vertices = np.asarray(trimesh.load_mesh(path).vertices)*.001
            scale = np.asarray(box['dimensions'])/np.ptp(vertices, axis=0)
            center = (vertices.min(0)+vertices.max(0))*.5*scale
            assets.append(SimpleNamespace(obj_path=path, dimension_scale=scale,
                mesh_center_m=center, dimensions_m=box['dimensions']))
        refiner = SourceHullPadRefiner(planner, hand, assets, refine_neighbors=True,
                                     clearance='simulation-zero-gap')
        refiner.refresh(world['boxes'])
        refiner.set_target(world['target'])
        planner.grasp_pad_refiner = refiner
    start = world['arm_q']
    target = world['target']['name']
    assert planner.attach_object(list(JOINT_NAMES), start, target)
    if args.source_hulls and not args.original_payload:
        from .payload_cover import install_payload_cover
        assert install_payload_cover(planner)
    pose = np.asarray(world['lift_choice']['pose'])
    if args.transport_probe or args.integrated_transport_probe:
        from isaaclab_pipeline.dynamics_client import source_cubic_collision_samples
        os.environ['LITEARM_COLLISION_DIAGNOSTICS'] = str(args.out/'native_rejections.jsonl')
        lift = planner.plan_contact_escape_interpolated(list(JOINT_NAMES), start, targets[0],
            matrix_to_quat_wxyz(pose[:3, :3]), target_name=target, sample_spacing_m=.005)
        if not lift.success:
            raise RuntimeError('Archived first lift replay failed: '+lift.status)
        attempts = details['extraction_attempts'][0]['delivery_attempts']
        options = [row for row in attempts if row.get('release_position')][:8]
        if args.integrated_transport_probe:
            from isaaclab_pipeline.extraction_routes import plan_direct_loaded_release
            from .release_batch import actual_scope
            def complete(drop):
                joined = np.vstack([lift.positions, drop['direct_release_trajectory'].positions[1:]])
                limits = planner.check_source_joint_limits(list(JOINT_NAMES), joined, 'natural')
                if not limits['passed']:
                    return limits
                return planner.check_attached_transfer(list(JOINT_NAMES),
                    source_cubic_collision_samples(joined, interpolation='natural'), target)
            began = time.perf_counter()
            result = actual_scope(plan_direct_loaded_release)(planner, list(JOINT_NAMES),
                lift.positions[-1], options, target, 5., 2.25, loaded_prefix=lift.positions,
                complete_check=complete, complete_execution_only=True,
                collision_positions=lambda q: source_cubic_collision_samples(q, interpolation='natural'))
            if result is None:
                raise RuntimeError('Integrated loaded-release compiler found no route')
            joined = np.vstack([lift.positions, result['direct_release_trajectory'].positions[1:]])
            from .dynamics_service import LiteArmDynamicsClient
            dynamics = LiteArmDynamicsClient()
            try:
                _, timing = dynamics.compute(joined, list(JOINT_NAMES), world['dynamics_parameters'])
            finally:
                dynamics.close()
            report = dict(passed=True, planning_wall_s=time.perf_counter()-began,
                diagnostics=result['direct_release_diagnostics'],
                complete_curve=complete(result), dynamics=timing,
                frozen_world=str(args.directory), execution_authorized=False)
            (args.out/'integrated_transport.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report))
            return
        groups = planner.analytic_batch_goal_candidates(list(JOINT_NAMES), lift.positions[-1],
            [row['release_position'] for row in options],
            [row['drop_quaternion_wxyz'] for row in options])
        candidates = [(row, q) for row, group in zip(options, groups) for q in group]
        candidates.sort(key=lambda item: np.linalg.norm(
            np.asarray(item[1]['joint_positions'])-lift.positions[-1]))
        records = []
        for index, (option, candidate) in enumerate(candidates[:8]):
            began = time.perf_counter()
            path = planner.plan_joint_positions(list(JOINT_NAMES), lift.positions[-1],
                candidate['joint_positions'], max_attempts=2, timeout=2.)
            row = dict(index=index, success=path.success, status=path.status,
                       wall_s=time.perf_counter()-began)
            if path.success:
                joined = np.vstack([lift.positions, path.positions[1:]])
                limit = planner.check_source_joint_limits(list(JOINT_NAMES), joined, 'natural')
                proof = planner.check_attached_transfer(list(JOINT_NAMES),
                    source_cubic_collision_samples(joined, interpolation='natural'), target)
                row.update(limits=limit, complete_curve=proof)
                if limit['passed'] and proof['passed']:
                    np.savez(args.out/'transport_solution.npz', lift=lift.positions,
                             transport=path.positions, release_position=option['release_position'])
                    records.append(row)
                    break
            records.append(row)
        report = dict(lift_status=lift.status, records=records, execution_authorized=False)
        (args.out/'transport_probe.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report))
        return
    if args.release_endpoints:
        from types import SimpleNamespace
        from isaaclab_pipeline.grasp_source_planning import JawPiperSelection
        from .kinematics import LiteArmKinematics
        from isaaclab_pipeline.geometry import pose_matrix
        from .ik_compat import inverse_suction_batch
        tool = LiteArmKinematics(planner.model_provenance['robot_urdf']).fk(start)
        runner = object.__new__(JawPiperSelection)
        runner.current_candidate = SimpleNamespace(pose=tool)
        runner.target = world['target']
        runner.payload_local = np.linalg.inv(tool)@pose_matrix(
            world['target']['center'], world['target']['quaternion_wxyz'])
        frame = np.asarray(world['robot_frame_world_m'], dtype=float)
        if frame.shape != (4, 4):
            raise ValueError('Archived robot frame must be a 4x4 transform')
        runner.task = SimpleNamespace(frame=lambda: frame)
        runner.args = SimpleNamespace(jaw_release_center_world_xy=(1.063649, -.26))
        records = []
        os.environ['LITEARM_COLLISION_DIAGNOSTICS'] = str(args.out/'native_rejections.jsonl')
        for mode in ('fixed', 'grid'):
            options = runner._jaw_release_placement_options(mode)
            began = time.perf_counter()
            groups = inverse_suction_batch([o['release_position'] for o in options],
                [o['drop_quaternion_wxyz'] for o in options], start)
            ik_s = time.perf_counter()-began
            flat = [q for group in groups for q in group]
            began = time.perf_counter()
            valid = planner.check_states(list(JOINT_NAMES), flat) if flat else []
            collision_s = time.perf_counter()-began
            isolated = None
            if args.diagnostic_exclude:
                planner.enable_obstacle(args.diagnostic_exclude, False)
                try:
                    isolated = int(np.sum(planner.check_states(list(JOINT_NAMES), flat))) if flat else 0
                finally:
                    planner.enable_obstacle(args.diagnostic_exclude, True)
            np.savez(args.out/f'{mode}_endpoints.npz', positions=np.asarray(flat), valid=valid)
            records.append(dict(mode=mode, goals=len(options), ik_goals=sum(bool(g) for g in groups),
                ik_branches=len(flat), collision_clear=sum(valid), ik_s=ik_s, collision_s=collision_s,
                diagnostic_excluded_obstacle=args.diagnostic_exclude,
                diagnostic_clear_without_obstacle=isolated, execution_authorized=False))
        report = dict(records=records, scope='Archived actual-grip endpoint replay; original source hulls')
        (args.out/'release_endpoints.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report))
        return
    if args.compare_progressive or args.compare_ordered:
        # Compare collision work, not hits from the complete-proof cache.
        planner.reuse_loaded_collision_proofs = False
        from isaaclab_pipeline.cartesian_batch import piper_line_proposals
        origin, attitude = planner.tcp_pose(list(JOINT_NAMES), start)
        proposals = piper_line_proposals(start, origin, attitude, targets,
            matrix_to_quat_wxyz(pose[:3, :3]), list(JOINT_NAMES), planner.joint_limits,
            1., 1.5, .02, .005)
        paths = [p['positions'] for p in proposals if p is not None]
        if args.compare_ordered:
            from .ordered_path_check import check
            paths = [p[np.unique(np.linspace(0, len(p)-1, min(64, len(p)), dtype=int))]
                     for p in paths]
            if not paths:
                raise RuntimeError('No frozen paths for ordered collision comparison')
            records = []
            expected = None
            original_check = planner.check_states
            checked = []
            def counted(names, rows):
                checked.append(len(rows))
                return original_check(names, rows)
            planner.check_states = counted
            for mode in ('0', '1', '1', '0'):
                os.environ['LITEARM_ORDERED_PATH_CHECK'] = mode
                if args.source_hulls:
                    for name in ('_loaded_source_gap_cache', '_loaded_source_fk_cache'):
                        cache = getattr(refiner, name, None)
                        if cache is not None:
                            cache.clear()
                checked.clear()
                began = time.perf_counter()
                masks = [np.asarray(check(planner, list(JOINT_NAMES), p), dtype=bool) for p in paths]
                elapsed = time.perf_counter()-began
                decisions = [(bool(m.all()), int(np.flatnonzero(~m)[0]) if not m.all() else None)
                             for m in masks]
                if expected is not None and decisions != expected:
                    raise AssertionError('Ordered/full acceptance or first collision differs')
                expected = decisions
                records.append(dict(ordered=mode == '1', seconds=elapsed,
                    paths=len(paths), accepted=sum(bool(m.all()) for m in masks),
                    checked_states=sum(checked), check_calls=len(checked)))
            report = dict(decisions_equal=True, measurements=records,
                          scope='Frozen paths and world; not task throughput')
            (args.out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report))
            return
        timings = []
        expected = None
        for repeat in range(4):
            for mode in ('0', '1'):
                os.environ['LITEARM_PROGRESSIVE_LOADED_CHECKS'] = mode
                began = time.perf_counter()
                proofs = planner._loaded_path_proofs(list(JOINT_NAMES), paths)
                elapsed = time.perf_counter()-began
                passed = [p['passed'] for p in proofs]
                expected = passed if expected is None else expected
                if passed != expected:
                    raise AssertionError('Progressive/full collision decisions differ on frozen paths')
                timings.append(dict(repeat=repeat, warmup=repeat == 0, progressive=mode == '1',
                    seconds=elapsed, passed=sum(passed), paths=len(paths),
                    checked_states=sum(p['checked_sample_count'] for p in proofs),
                    total_states=sum(len(p) for p in paths)))
        report = dict(decisions_equal=True, source_hulls=args.source_hulls, measurements=timings)
        (args.out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report))
        return
    os.environ['LITEARM_COLLISION_DIAGNOSTICS'] = str(args.out/'native_rejections.jsonl')
    results = planner.plan_contact_escape_batch(list(JOINT_NAMES), start, targets,
        matrix_to_quat_wxyz(pose[:3, :3]), target_name=target)
    mapping = {str(int(v)): k for k, v in planner.motion_gen.kinematics.kinematics_config.link_name_to_idx_map.items()}
    report = dict(target=target, link_indices=mapping, payload_fit=planner.last_payload_fit_profile,
        source_hull_refinement=args.source_hulls, original_payload_fit=args.original_payload,
        scope='Re-solved archived targets; see source_hull_refinement flag. Not bitwise replay of unsaved original trajectories.',
        results=[dict(target=p, status=r.status, passed=bool(r.success), contact=proof)
                 for p, (r, proof) in zip(targets, results)])
    (args.out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(target=target, paths=len(results), passed=sum(r.success for r, _ in results))))


if __name__ == '__main__':
    main()
