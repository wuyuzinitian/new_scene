import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.replay_source_grasp_selection import (recorded_task_arguments,restore_capture_context,restore_retry_state,
    recorded_failure_poses)


class FrozenArgumentTest(unittest.TestCase):
    def test_legacy_failure_override_requires_matching_frame_and_unchanged_model_pose(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);prediction=root/'predictions.npz';failure=root/'selected_grasp.json'
            pose=np.eye(4);np.savez(prediction,poses_robot_m=pose[None])
            row=dict(pose=pose.tolist(),candidate=0,perception_predictions=str(prediction))
            failure.write_text(json.dumps(row))
            world=dict(robot_frame_world_m=pose.tolist());world_path=root/'planning_world.json'
            world_path.write_text(json.dumps(world))
            np.testing.assert_array_equal(recorded_failure_poses([failure],pose)[0],pose)
            other=pose.copy();other[0,3]=.1
            with self.assertRaisesRegex(ValueError,'different robot frame'):recorded_failure_poses([failure],other)
            row['pose'][0][3]=.01;failure.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'unchanged recorded model'):recorded_failure_poses([failure],pose)

    def test_recorded_retry_state_preserves_failures_finished_and_extraction_counts(self):
        import copy
        import numpy as np
        state=dict(schema_version=1,finished_indices=[0,6],deferred_indices=[4],
            failed_poses_robot_m=[np.eye(4).tolist()],released_departure_obstacle='parcel_06',
            extraction_registry=dict(maximum_attempts=2,tolerance_m=.04,
                records=[dict(center=[0.,0.,0.],size=[.1,.2,.3],attempts=2)]))
        before=copy.deepcopy(state);task=SimpleNamespace(planner=SimpleNamespace())
        report=restore_retry_state(task,dict(source_retry_state=state))
        self.assertTrue(report['native_retry_state_replayed'])
        self.assertEqual(task.finished,{0,6});self.assertEqual(task.deferred,{4})
        self.assertEqual(task.planner.release_departure_obstacle,'parcel_06')
        self.assertTrue(task.source_failed_extractions.blocked(dict(center=[0.,0.,0.],dimensions=[.1,.2,.3])))
        task.failed_poses[0][0,3]=1.
        self.assertEqual(state,before)

    def test_legacy_retry_history_is_explicitly_not_native_state_parity(self):
        task=SimpleNamespace(planner=SimpleNamespace())
        report=restore_retry_state(task,{})
        self.assertFalse(report['native_retry_state_replayed'])
        self.assertIn('not native-state parity',report['warning'])
        self.assertEqual(task.failed_poses,[])

    def test_malformed_retry_pose_or_indices_are_rejected(self):
        import numpy as np
        for change in (dict(failed_poses_robot_m=[np.full((4,4),np.nan).tolist()]),
                dict(finished_indices=[-1]),dict(schema_version=2)):
            state=dict(schema_version=1,finished_indices=[],deferred_indices=[],failed_poses_robot_m=[])
            state.update(change)
            with self.assertRaises(ValueError):restore_retry_state(SimpleNamespace(planner=SimpleNamespace()),
                dict(source_retry_state=state))

    def test_replays_release_and_source_scheduler_flags_without_defaults(self):
        values=dict(jaw_release_center_world_xy=[.30,-.08],defer_pregrasp_trajopt=True,
            piper_loaded_route_hints=True,disable_next_pick_planning=False)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'run_configuration.json').write_text(json.dumps(dict(arguments=values)))
            args,report=recorded_task_arguments(path)
        self.assertEqual(vars(args),dict(values,check_empty_closing_sweep=True,
            strict_predicted_grip_preflight=True,grasp_surface_mode='any'))
        self.assertTrue(report['recorded_arguments_replayed'])
        self.assertTrue(report['historical_empty_closing_sweep_inferred'])

    def test_legacy_is_explicitly_not_an_exact_argument_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            args,report=recorded_task_arguments(Path(directory))
        self.assertEqual(args.grasp_insertion_mode,'original')
        self.assertFalse(report['recorded_arguments_replayed'])

    def test_capture_context_uses_bound_request_not_an_unrelated_local_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);cycle=root/'cycle';cycle.mkdir();perception=cycle/'perception';perception.mkdir()
            (perception/'grasp_metadata.json').write_text(json.dumps(dict(observation_cache=dict(source_request_id='bound'))))
            (cycle/'request.json').write_text(json.dumps(dict(id='wrong')))
            workspace=dict(min=[0,0,0],max=[1,1,1])
            (root/'request_bound.json').write_text(json.dumps(dict(id='bound',workspace_bounds_robot_m=workspace)))
            task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True),replay_argument_provenance={})
            restore_capture_context(task,dict(perception_predictions=str(perception/'grasp_predictions.npz')),
                cycle/'world.json',root)
            self.assertEqual(task.reposition_capture_id,'bound')
            self.assertEqual(task.reposition_workspace,workspace)
            self.assertEqual(task.reposition_observations,{})

    def test_missing_bound_capture_fails_instead_of_inventing_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);perception=root/'perception';perception.mkdir()
            (perception/'grasp_metadata.json').write_text(json.dumps(dict(observation_cache=dict(source_request_id='missing'))))
            task=SimpleNamespace(args=SimpleNamespace(parcel_reposition=True),replay_argument_provenance={})
            with self.assertRaisesRegex(ValueError,'frame-bound'):
                restore_capture_context(task,dict(perception_predictions=str(perception/'grasp_predictions.npz')),
                    root/'world.json',root)


if __name__=='__main__':unittest.main()
