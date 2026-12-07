from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
import torch
from isaaclab_pipeline.grasp_execution import GraspSortingTask


class PerceptionWaitContract(unittest.TestCase):
    def test_transport_ready_capture_requires_real_attachment_and_a_checked_release_context(self):
        task=SimpleNamespace(args=SimpleNamespace(grasp_capture_policy='source-speculative'),attached=0,payload_adsorbed=False,
            next_release_context=dict(joints=np.zeros(6)),maybe_prefetch_perception=Mock())
        with patch.dict('os.environ',{'GRASP_CONTACT_LOOKAHEAD':'1'}):
            GraspSortingTask.prefetch_transport_ready_frame(task)
            task.maybe_prefetch_perception.assert_not_called()
            task.payload_adsorbed=True
            def capture():self.assertTrue(task._transport_ready_capture)
            task.maybe_prefetch_perception.side_effect=capture
            GraspSortingTask.prefetch_transport_ready_frame(task)
            task.maybe_prefetch_perception.assert_called_once()
            self.assertFalse(task._transport_ready_capture)

    def test_contact_capture_flag_is_cleared_on_camera_error(self):
        task=SimpleNamespace(args=SimpleNamespace(grasp_capture_policy='source-speculative'),attached=0,payload_adsorbed=True,
            next_release_context={},maybe_prefetch_perception=Mock(side_effect=RuntimeError('camera failed')))
        with patch.dict('os.environ',{'GRASP_CONTACT_LOOKAHEAD':'1'}):
            with self.assertRaisesRegex(RuntimeError,'camera failed'):
                GraspSortingTask.prefetch_transport_ready_frame(task)
        self.assertFalse(task._transport_ready_capture)

    def test_checked_transport_capture_does_not_wait_for_positive_encoder_rise(self):
        with tempfile.TemporaryDirectory() as out:
            future=Future();future.set_result(dict(ok=True))
            request=dict(id='before_lift',out_dir=str(Path(out)/'perception'))
            task=SimpleNamespace(active_cycle=0,finished=set(),attached=0,worker=Mock(),
                args=SimpleNamespace(max_picks=8,grasp_capture_policy='source-speculative'),assets=[None]*8,pending_perception=None,
                _transport_ready_capture=True,
                observed_held_geometry=dict(corners_ee=np.zeros((8,3)),capture_start_tcp_m=[0.,0.,.3]),
                planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,.2998],[1.,0.,0.,0.])),
                q=lambda:np.zeros(6),boxes=Mock(return_value=[]),
                capture=Mock(return_value=request),prefetch_revision=10,
                executor=SimpleNamespace(submit=Mock(return_value=future)),sim=SimpleNamespace(current_time=2.))
            GraspSortingTask.maybe_prefetch_perception(task)
            task.capture.assert_called_once_with(1,revision=10)
            self.assertTrue(task.pending_perception['valid'])
            import json
            record=json.loads((Path(out)/'early_perception.json').read_text())
            self.assertTrue(record['speculative_contact_latched'])
            self.assertFalse(record['speculative_measured_lift'])

    def test_early_capture_runs_while_carrying_only_after_camera_clear(self):
        with tempfile.TemporaryDirectory() as out:
            response=Future();response.set_result(dict(ok=True))
            request=dict(id='next_capture_10',out_dir=str(Path(out)/'perception_capture_10'))
            box=dict(index=0,name='robot_self_rq_finger',center=[1.,1.,1.],dimensions=[.1]*3,quaternion_wxyz=[1.,0.,0.,0.])
            task=SimpleNamespace(active_cycle=0,finished=set(),attached=0,worker=SimpleNamespace(request=Mock()),
                args=SimpleNamespace(max_picks=8,grasp_capture_policy='camera-clear'),assets=[None]*8,pending_perception=None,
                frame=lambda:np.eye(4),
                scene={'rgbd_camera':SimpleNamespace(data=SimpleNamespace(pos_w=torch.zeros((1,3))))},
                observed_held_geometry=dict(corners_ee=np.zeros((8,3))),
                planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,.04],[1.,0.,0.,0.])),
                boxes=lambda:[box],q=lambda:np.zeros(6),hand_ids=[0],
                robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros((1,1)))),
                self_geometry=SimpleNamespace(boxes=lambda joints:[box],root=None),prefetch_revision=10,
                capture=Mock(return_value=request),executor=SimpleNamespace(submit=Mock(return_value=response)),
                sim=SimpleNamespace(current_time=2.))
            with patch('isaaclab_pipeline.grasp_capture_visibility.clear_of_pickup_view',return_value=False):
                GraspSortingTask.maybe_prefetch_perception(task)
            task.capture.assert_not_called()
            with patch('isaaclab_pipeline.grasp_capture_visibility.clear_of_pickup_view',return_value=True):
                GraspSortingTask.maybe_prefetch_perception(task)
                GraspSortingTask.maybe_prefetch_perception(task)
            task.capture.assert_called_once_with(1,revision=10)
            self.assertIs(task.pending_perception['future'],response)
            self.assertEqual(task.attached,0)
            self.assertTrue(task.pending_perception['valid'])

    def test_speculative_capture_uses_piper_lift_gate_not_simulator_box(self):
        with tempfile.TemporaryDirectory() as out:
            order=[]
            response=Future();response.set_result(dict(ok=True))
            request=dict(id='early',out_dir=str(Path(out)/'perception_capture_10'))
            task=SimpleNamespace(active_cycle=0,finished=set(),attached=0,worker=SimpleNamespace(request=Mock()),
                args=SimpleNamespace(max_picks=8,grasp_capture_policy='source-speculative'),assets=[None]*8,pending_perception=None,
                observed_held_geometry=dict(corners_ee=np.zeros((8,3)),capture_start_tcp_m=[0.,0.,0.]),
                planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,.04],[1.,0.,0.,0.])),
                q=lambda:np.zeros(6),boxes=Mock(side_effect=lambda:order.append('collision_snapshot') or []),
                capture=Mock(side_effect=lambda *a,**k:order.append('capture') or request),prefetch_revision=10,
                executor=SimpleNamespace(submit=Mock(return_value=response)),sim=SimpleNamespace(current_time=2.))
            GraspSortingTask.maybe_prefetch_perception(task)
            task.capture.assert_called_once_with(1,revision=10)
            # The source planner needs a frozen collision snapshot, but it
            # must not decide the image-capture gate or alter model inputs.
            self.assertEqual(order,['capture','collision_snapshot'])
            self.assertNotIn('capture_collision_snapshot',request)

    def test_no_early_request_after_final_pick_or_without_payload(self):
        task=SimpleNamespace(active_cycle=7,finished=set(range(7)),attached=0,worker=Mock(),
            args=SimpleNamespace(max_picks=8),assets=[None]*8,capture=Mock())
        GraspSortingTask.maybe_prefetch_perception(task)
        task.active_cycle=0;task.attached=None
        GraspSortingTask.maybe_prefetch_perception(task)
        task.capture.assert_not_called()

    def test_camera_clear_ablation_does_not_accept_a_lifted_but_occluding_payload(self):
        import torch
        task=SimpleNamespace(active_cycle=0,finished=set(),attached=0,worker=Mock(),
            args=SimpleNamespace(max_picks=8,grasp_capture_policy='camera-clear'),assets=[None]*8,
            pending_perception=None,observed_held_geometry=dict(corners_ee=np.zeros((8,3)),
                capture_start_tcp_m=[0.,0.,0.]),
            planner=SimpleNamespace(tcp_pose=lambda *args:([0.,0.,.04],[1.,0.,0.,0.])),
            q=lambda:np.zeros(6),frame=lambda:np.eye(4),
            scene={'rgbd_camera':SimpleNamespace(data=SimpleNamespace(pos_w=torch.zeros((1,3))))},
            capture=Mock(),boxes=Mock(side_effect=AssertionError('No GT capture gate')))
        with patch('isaaclab_pipeline.grasp_capture_visibility.clear_of_pickup_view',return_value=False):
            GraspSortingTask.maybe_prefetch_perception(task)
        task.capture.assert_not_called();task.boxes.assert_not_called()

    def test_default_does_not_capture_immediately_after_contact(self):
        task=SimpleNamespace(args=SimpleNamespace(),attached=0,payload_adsorbed=True,
            next_release_context={},maybe_prefetch_perception=Mock())
        with patch.dict('os.environ',{'GRASP_CONTACT_LOOKAHEAD':'1'}):
            GraspSortingTask.prefetch_transport_ready_frame(task)
        task.maybe_prefetch_perception.assert_not_called()

    def test_idle_wait_preserves_position_setpoint_instead_of_accumulating_gravity_bias(self):
        commands=[]
        def forbidden(*args,**kwargs):
            self.fail('Idle wait must not reset desired position to measured position')
        robot=SimpleNamespace(set_joint_position_target=forbidden,
            set_joint_velocity_target=lambda values,**kwargs:commands.append(values.numpy()))
        task=SimpleNamespace(robot=robot,arm_ids=list(range(6)),q=forbidden)
        GraspSortingTask.hold_arm_target(task)
        self.assertEqual(len(commands),1)
        self.assertFalse(commands[0].any())

    def test_pending_result_keeps_physics_running(self):
        with tempfile.TemporaryDirectory() as out:
            future=Future();steps=[];holds=[]
            def step(count):
                steps.append(count)
                if len(steps)==3:
                    future.set_result(dict(ok=True))
            task=SimpleNamespace(attached=None,hold_arm_target=lambda:holds.append(True),step=step,
                args=SimpleNamespace(physics_dt=.002),perception_waits=[],out=Path(out))
            result=GraspSortingTask.receive_perception(task,dict(id='frame',out_dir=out),future)
            self.assertTrue(result['ok'])
            self.assertEqual(steps,[1,1,1]);self.assertEqual(holds,[True])
            self.assertAlmostEqual(task.perception_waits[0]['simulation_s'],.03)

    def test_ready_result_does_not_add_a_hold_or_wait(self):
        with tempfile.TemporaryDirectory() as out:
            future=Future();future.set_result(dict(ok=True))
            def forbidden(*args):
                self.fail('No extra simulation hold is needed for a ready response')
            task=SimpleNamespace(attached=None,hold_arm_target=forbidden,step=forbidden,
                args=SimpleNamespace(physics_dt=.002),perception_waits=[],out=Path(out))
            GraspSortingTask.receive_perception(task,dict(id='ready',out_dir=out),future)
            self.assertEqual(task.perception_waits[0]['steps'],0)

    def test_held_object_must_not_enter_blocking_perception_wait(self):
        task=SimpleNamespace(attached=0)
        with self.assertRaisesRegex(RuntimeError,'physical release'):
            GraspSortingTask.receive_perception(task,{},Future())

    def test_stale_capture_does_not_consume_a_physical_grasp_attempt(self):
        with tempfile.TemporaryDirectory() as out:
            captures=[];freshness=iter([False,True])
            def capture(index,attempt,revision):
                captures.append((index,attempt,revision))
                return dict(id='frame',out_dir=out)
            task=SimpleNamespace(out=Path(out),cycle_dir=Path(out),capture=capture,
                receive_perception=lambda request,future=None:dict(metadata=dict(distinct_instance_count=1)),
                observation_current=lambda *args:next(freshness),select=lambda response:dict(candidate=7),
                prepare_pick_start=lambda:True,
                perception_refreshes=[])
            result=GraspSortingTask.acquire_choice(task,4,2)
            self.assertEqual(result['candidate'],7)
            self.assertEqual(captures,[(4,2,0),(4,2,1)])
            self.assertEqual(task.perception_refreshes[0]['physical_attempt'],2)

    def test_moving_highest_instance_does_not_block_stable_fallback(self):
        with tempfile.TemporaryDirectory() as out:
            task=SimpleNamespace(out=Path(out),cycle_dir=Path(out),
                capture=Mock(return_value=dict(id='frame',out_dir=out)),
                receive_perception=Mock(return_value=dict(metadata=dict(distinct_instance_count=2))),
                observation_current=Mock(side_effect=[False,True]),
                prepare_pick_start=Mock(return_value=True),select=Mock(return_value=dict(candidate=7)),
                perception_refreshes=[])
            result=GraspSortingTask.acquire_choice(task,0,0)
            self.assertEqual(result['candidate'],7)
            task.capture.assert_called_once()
            task.select.assert_called_once()
            self.assertEqual(task.receive_perception.call_args.args[0]['instance_rank'],1)
            self.assertEqual(task.perception_refreshes,[])

    def test_persistently_moving_scene_stops_after_three_new_captures(self):
        with tempfile.TemporaryDirectory() as out:
            captures=[]
            def capture(index,attempt,revision):
                captures.append(revision);return dict(id='moving',out_dir=out)
            task=SimpleNamespace(out=Path(out),cycle_dir=Path(out),capture=capture,
                receive_perception=lambda *args:dict(metadata=dict(distinct_instance_count=1)),
                observation_current=lambda *args:False,perception_refreshes=[])
            with self.assertRaisesRegex(RuntimeError,'three fresh RGB-D captures'):
                GraspSortingTask.acquire_choice(task,0,0)
            self.assertEqual(captures,[0,1,2])


if __name__=='__main__':
    unittest.main()
