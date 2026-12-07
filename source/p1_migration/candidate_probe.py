"""Run ER7 analytical IK and static scene screening on unmodified GraspGen poses."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .analytic_ik import AnalyticER7
from .route_probe import SourceClearance


def distinct_from_failed_pose(poses, failed):
    failed = np.asarray(failed).reshape(-1, 4, 4)
    nearby = np.linalg.norm(poses[:, None, :3, 3] - failed[None, :, :3, 3], axis=2) < .025
    same_approach = poses[:, :3, 2] @ failed[:, :3, 2].T > .96
    same_closing_axis = np.abs(poses[:, :3, 0] @ failed[:, :3, 0].T) > .96
    return ~np.any(nearby & same_approach & same_closing_axis, axis=1)


class CandidateSweep:
    def __init__(self, directory, extra_obstacles, target_core):
        self.analytic = AnalyticER7(directory / 'er7_910_robotiq_sim.urdf')
        self.scene = SourceClearance(directory, extra_obstacles)
        self.target_core = target_core
        self.states = {}
        self.hits = 0

    def screen(self, q, *, first_conflict):
        key = (first_conflict, q.tobytes())
        if key in self.states:
            self.hits += 1
            return self.states[key]
        checked = self.scene.screen(q, target_core=self.target_core, first_conflict=first_conflict)
        self.states[key] = checked
        return checked


def run(directory, prediction_file, extra_obstacles=(), contact_center=None, *, instance_rank=0,
        approach_m=.070, source='graspgen', target_core=None, setback_m=0., failed_pose=None, sweep=None,
        check_cancelled=None):
    if check_cancelled is not None:
        check_cancelled()
    if sweep is None:
        sweep = CandidateSweep(directory, extra_obstacles, target_core)
    hits_before = sweep.hits
    with np.load(prediction_file, allow_pickle=False) as data:
        poses = data['poses_robot_m']
        scores = data['scores']
        ranks = data['candidate_instance_ranks']
    closing_shift = np.zeros(len(poses))
    if contact_center is not None:
        axis = poses[:, :3, 0]
        measured = np.einsum('ni,ni->n', np.asarray(contact_center) - poses[:, :3, 3], axis)
        closing_shift = np.where((ranks == instance_rank) & (np.abs(measured) <= .025), measured, 0.)
        poses[:, :3, 3] += axis * closing_shift[:, None]
    selected = np.arange(len(poses)) if instance_rank is None else np.flatnonzero(ranks == instance_rank)
    poses = poses[selected]
    poses[:, :3, 3] -= setback_m * poses[:, :3, 2]
    if failed_pose is not None:
        keep = distinct_from_failed_pose(poses, np.asarray(failed_pose))
        selected, poses = selected[keep], poses[keep]
    pre = poses.copy()
    pre[:, :3, 3] -= approach_m * pre[:, :3, 2]
    start = time.perf_counter()
    branches, valid = sweep.analytic.solve(np.concatenate((pre, poses)))
    ik_wall = time.perf_counter() - start
    pre_q, contact_q = np.split(branches, 2)
    pre_ok, contact_ok = np.split(valid, 2)
    pairs_tested = 0
    static_states_checked = 0
    endpoint_first = source == 'rgbd_opposed_top'
    witnesses = []
    rejected_pairs = {}
    start = time.perf_counter()
    for i, raw_id in enumerate(selected):
        if check_cancelled is not None:
            check_cancelled()
        score = scores[raw_id]
        for q_pre in pre_q[i, pre_ok[i]]:
            for q_contact in contact_q[i, contact_ok[i]]:
                delta = np.max(np.abs(q_contact - q_pre))
                if delta > .45:
                    continue
                pairs_tested += 1
                count = max(2, 1 + int(np.ceil(delta / .025)))
                samples = np.linspace(q_pre, q_contact, count)
                order = dict.fromkeys((count - 1, 0, *range(1, count - 1))) if endpoint_first else range(count)
                for j in order:
                    static_states_checked += 1
                    check = sweep.screen(samples[j], first_conflict=endpoint_first)
                    if check['self_unresolved'] or check['world_unresolved']:
                        issue = (check['self_unresolved'] + check['world_unresolved'])[0]
                        pair = ' vs '.join(issue['pair'])
                        rejected_pairs[pair] = rejected_pairs.get(pair, 0) + 1
                        break
                else:
                    witnesses.append(dict(rank=int(raw_id + 1), score=float(score),
                                          source=source,
                                          approach_setback_m=setback_m,
                                          contact_center_shift_m=float(closing_shift[raw_id]),
                                          pregrasp_joints_rad=q_pre.tolist(),
                                          contact_joints_rad=q_contact.tolist()))
                    break
            if witnesses and witnesses[-1]['rank'] == raw_id + 1:
                break
    return dict(candidate_count=len(poses), endpoint_ik_wall_s=ik_wall, approach_m=approach_m,
                candidates_with_contact_ik=int(np.count_nonzero(contact_ok.any(1))),
                candidates_with_both_endpoints=int(np.count_nonzero(pre_ok.any(1) & contact_ok.any(1))),
                pairs_tested=pairs_tested, static_states_checked=static_states_checked,
                static_cache_hits=sweep.hits - hits_before,
                static_screen_wall_s=time.perf_counter() - start,
                rejected_pairs=rejected_pairs, passed=witnesses,
                scope='Sampled interpolation against source collisions and the optional visual target core. '
                'No trajectory was executed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preflight_dir', type=Path)
    parser.add_argument('prediction_file', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.preflight_dir, args.prediction_file, instance_rank=None)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({**result, 'passed': [row['rank'] for row in result['passed']]}))


if __name__ == '__main__':
    main()
