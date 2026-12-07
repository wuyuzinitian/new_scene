import io
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from isaaclab_pipeline.dynamics_client import DynamicsClient,DynamicsRetimingError
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_piper_runtime import GraspPiperRuntime


class DynamicsFailureContract(unittest.TestCase):
    def test_interrupted_worker_broken_pipe_does_not_mask_original_failure(self):
        client=DynamicsClient.__new__(DynamicsClient)
        stdin=Mock(closed=False);stdin.close.side_effect=BrokenPipeError('worker interrupted')
        stdout=Mock(closed=False)
        process=Mock(stdin=stdin,stdout=stdout)
        process.poll.return_value=None
        client.process=process
        client.close()
        stdin.close.assert_called_once()
        process.wait.assert_called_once_with(timeout=5.)
        stdout.close.assert_called_once()
        self.assertIsNone(client.process)

    def test_already_closed_worker_streams_are_not_closed_twice(self):
        client=DynamicsClient.__new__(DynamicsClient)
        process=Mock(stdin=Mock(closed=True),stdout=Mock(closed=True))
        process.poll.return_value=0
        client.process=process
        client.close()
        process.stdin.close.assert_not_called()
        process.stdout.close.assert_not_called()
        process.wait.assert_not_called()
        self.assertIsNone(client.process)

    def test_timing_rejection_never_returns_an_executable_prepared_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            def reject(*args):
                raise DynamicsRetimingError('no certified timing')
            task=SimpleNamespace(cycle_dir=Path(directory),timing_parameters=lambda:dict(payload=None),
                dynamics=SimpleNamespace(compute=reject,model_signature='unchanged'))
            plan=SimpleNamespace(positions=np.asarray([np.zeros(6),np.ones(6)*.01]),
                joint_names=list('abcdef'),prepared_dynamics=None)
            self.assertFalse(GraspSortingTask.prepare_plan_timing(task,plan,'option'))
            self.assertIsNone(plan.prepared_dynamics)
            report=json.loads((Path(directory)/'option_timing_rejection.json').read_text())
            self.assertFalse(report['source_curve_executed'])
            self.assertFalse(report['limits_relaxed'])
            self.assertTrue(Path(report['source_plan']).is_file())

    def test_loaded_route_retries_next_geometry_when_first_timing_is_infeasible(self):
        with tempfile.TemporaryDirectory() as directory:
            plans=[SimpleNamespace(success=True,positions=np.asarray([np.zeros(6),np.ones(6)*end]))
                for end in (.01,.02)]
            checked=[];timed=[]
            def proof(*args,**kwargs):
                checked.append(len(args[1]));return [dict(passed=True)]
            def prepare(plan,label):
                timed.append(plan);return plan is plans[1]
            task=SimpleNamespace(release_goals=lambda **kwargs:[dict(joint_positions=np.zeros(6))]*2,
                q=lambda:np.zeros(6),cycle_dir=Path(directory),prepare_plan_timing=prepare,
                planner=SimpleNamespace(plan_fixed_goal_options_interpolated=lambda *args,**kwargs:plans,
                    check_attached_transfer_batch=proof))
            selected=GraspSortingTask.transport_path(task,dict(name='parcel'))
            self.assertIs(selected,plans[1]);self.assertEqual(checked,[2,1])
            self.assertEqual(len(timed),2)

    def test_static_filter_respects_sixteen_nm_without_lowering_or_raising_limits(self):
        client=DynamicsClient.__new__(DynamicsClient)
        values=np.asarray([[16.,0,0,0,0,0],[0,17.22,0,0,0,0],[-15.9,0,0,0,0,0]])
        client._request=lambda *args:dict(static_torques_nm=values)
        reports=client.static_reports(np.zeros((3,6)),list('abcdef'),dict(effort_limits_nm=[16.]*6))
        self.assertEqual([row['passed'] for row in reports],[True,False,True])
        self.assertAlmostEqual(reports[1]['maximum_torque_utilization'],17.22/16)

    def check_response(self,response,error_type):
        client=DynamicsClient.__new__(DynamicsClient);client.model_signature='same'
        output=io.StringIO(json.dumps(response)+'\n')
        client.process=SimpleNamespace(stdin=io.StringIO(),stdout=output)
        with patch('isaaclab_pipeline.dynamics_client.dynamics_model_signature',return_value='same'),\
                patch('isaaclab_pipeline.dynamics_client.select.select',return_value=([output],[],[])):
            with self.assertRaises(error_type) as caught:
                client.compute(np.zeros((2,6)),list('abcdef'),{})
        self.assertIs(type(caught.exception),error_type)
        self.assertEqual(client.last_failed_request['response'], response)
        self.assertEqual(client.last_failed_request['request']['operation'], 'retime')
        self.assertEqual(client.last_failed_request['request']['positions'], np.zeros((2,6)).tolist())

    def test_structured_retiming_failure_is_recoverable_without_execution(self):
        self.check_response(dict(ok=False,error='no certified timing',error_kind='retiming_failed'),DynamicsRetimingError)

    def test_worker_or_schema_failure_is_not_misclassified_as_a_bad_grasp(self):
        self.check_response(dict(ok=False,error='bad model',error_kind='invalid_request_or_worker_error'),RuntimeError)

    def test_legacy_error_is_not_classified_by_string_matching(self):
        self.check_response(dict(ok=False,error='No torque-feasible trajectory'),RuntimeError)

    def test_task_recovers_from_unexecuted_timing_failure_and_tries_another_target(self):
        with tempfile.TemporaryDirectory() as directory:
            choices=iter([dict(pose=np.eye(4),target=dict(index=0,name='first')),
                dict(pose=np.eye(4),target=dict(index=1,name='second'))])
            attempts=[];retreats=[]
            def pick(choice):
                attempts.append(choice['target']['index'])
                if attempts==[0]:
                    raise DynamicsRetimingError('solver returned no trajectory')
                return dict(success=True,status='released_on_conveyor',target='second')
            task=SimpleNamespace(args=SimpleNamespace(max_picks=1),assets=[None,None],
                out=Path(directory),finished=set(),failed_poses=[],deferred=set(),local_probe_retries={},
                acquire_choice=lambda *args:next(choices),pick=pick,stop_arm=lambda:None,
                planner=SimpleNamespace(detach_object=lambda:None),command_hand=lambda *args:None,
                step=lambda *args:None,recover_failed_contact=lambda index:retreats.append(True),
                conveyor=SimpleNamespace(tasks=[],records=[dict(index=1)],failures=[]),frame=lambda:np.eye(4))
            task.q=lambda:np.zeros(6);task.boxes=lambda:[]
            task.hand_ids=list(range(6));task.drive_ids=[0]
            task.robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,6)),
                joint_vel=torch.zeros((1,6)),joint_pos_target=torch.zeros((1,6))))
            task.cycle_dir=Path(directory)/'cycle_000';task.cycle_dir.mkdir()
            task.pending_perception=None
            runtime=SimpleNamespace(task=task,_choice_future=None,failures=[],pick_rows=[])
            # The Piper loop recaptures between contact failures; exercise the
            # tool adapter independently of image/Isaac initialization here.
            first=GraspPiperRuntime.attempt_one_pick(runtime,0,task.cycle_dir,None,None)
            second=GraspPiperRuntime.attempt_one_pick(runtime,1,task.cycle_dir,None,None)
            self.assertEqual(attempts,[0,1]);self.assertEqual(retreats,[True])
            self.assertFalse(first[0]);self.assertTrue(second[0])
            self.assertEqual(runtime.failures[0]['failure_type'],'DynamicsRetimingError')
            self.assertEqual(runtime.pick_rows[0]['target'],'second')
            state=json.loads((Path(directory)/'cycle_000/physical_failure_state.json').read_text())
            self.assertEqual(state['measured_hand_joints_rad'],[0.]*6)
            self.assertFalse(state['runtime_actor_override'])


if __name__=='__main__':
    unittest.main()
