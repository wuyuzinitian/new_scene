import ast
from concurrent.futures import Future,ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np

from isaaclab_pipeline.grasp_loaded_hint import start_loaded_hint,reuse_loaded_hint
from isaaclab_pipeline.grasp_source_planning import JawPiperSelection
from isaaclab_pipeline.lookahead import ProgressiveLoadedHint


class SourceLoadedHintContract(unittest.TestCase):
    def test_belt_forecast_moves_only_finished_boxes_without_mutating_inputs(self):
        import copy
        from isaaclab_pipeline.grasp_loaded_hint import forecast_loaded_release_boxes
        boxes=[dict(index=0,name='released',center=[1.,2.,3.],dimensions=[.1,.2,.3]),
            dict(index=1,name='pickup',center=[4.,5.,6.],dimensions=[.2,.3,.4])]
        original=copy.deepcopy(boxes)
        frame=np.eye(4);frame[:3,:3]=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        projected,report=forecast_loaded_release_boxes(boxes,{0},frame,np.zeros(6),np.ones(6))
        self.assertEqual(boxes,original)
        self.assertEqual(projected[1],original[1])
        shift=np.asarray(projected[0]['center'])-original[0]['center']
        np.testing.assert_allclose(shift,np.asarray(report['velocity_m_s'])*report['horizon_s'])
        self.assertLess(shift[1],0.)
        self.assertEqual(projected[0]['dimensions'],original[0]['dimensions'])
        self.assertFalse(report['uses_future_measurements'])
        self.assertFalse(report['collision_checks_disabled'])

    def test_private_prediction_binds_selected_source_hull_before_query(self):
        from contextlib import nullcontext
        from isaaclab_pipeline.grasp_loaded_hint import prepare_hint
        with tempfile.TemporaryDirectory() as directory:
            target=dict(name='parcel_00',index=0)
            resources=Future();resources.set_result(SimpleNamespace(planner=SimpleNamespace(model_provenance={})))
            refiner=SimpleNamespace(set_target=Mock())
            snapshot=SimpleNamespace(expected_model_provenance={},sync_world=Mock(),
                pad_refiner=refiner,cycle_dir=Path(directory))
            choice=dict(target=target,contact=SimpleNamespace(positions=np.zeros((2,6))),
                candidate=1,score=.9,pose=np.eye(4),observed_target_box={},
                predicted_pad_contact={},planned_lift_delta_m=np.array([0.,0.,.12]))
            runner=Mock();runner.loaded_query_scope.return_value=nullcontext()
            runner.closed_tool.return_value=nullcontext()
            runner.prepare_scene2_loaded_route_hint.return_value=dict(ok=False)
            def build(*args):
                refiner.set_target.assert_called_once_with(target)
                snapshot.sync_world.assert_called_once()
                return runner
            with patch('isaaclab_pipeline.grasp_loaded_hint.bind_planning_resources'),patch(
                    'isaaclab_pipeline.grasp_source_planning.JawPiperSelection',side_effect=build):
                prepare_hint(resources,snapshot,choice,Future(),threading.Event())

    def test_defaults_match_piper_opt_in_precommit_and_support_contact_scope(self):
        task=SimpleNamespace(args=SimpleNamespace(),planner=SimpleNamespace(robot_family='piper'),
            contact_links=(),boxes=lambda:[],finished=set(),q=lambda:np.zeros(6))
        runner=JawPiperSelection(task,[],dict(name='parcel'),np.empty((0,3)),{})
        self.assertFalse(runner.args.piper_precommit_delivery)
        self.assertTrue(runner.args.piper_loaded_route_hints)
        self.assertEqual(runner.args.lift_min_duration,.58)
        self.assertEqual(runner.contact_approach_obstacle_names(),[])
        self.assertEqual(runner.lift_contact_obstacle_names(),
            ['feed_slope','conveyor_section_a','conveyor_section_b'])
        self.assertEqual(runner.transport_contact_obstacle_names(),[])

    def test_submit_before_approach_does_not_wait_and_freezes_the_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'loaded_hint').mkdir()
            future=Future();executor=SimpleNamespace(submit=Mock(return_value=future))
            task=SimpleNamespace(args=SimpleNamespace(),planning_executor=executor,
                planning_resources_future=object(),loaded_hint_requests=[],cycle_dir=Path(directory),
                boxes=lambda:[],frame=lambda:np.eye(4))
            choice=dict(planning_implementation='PiperSelectionRuntime',target=dict(name='parcel'),
                contact=SimpleNamespace(positions=np.zeros((2,6))),pose=np.eye(4))
            with patch('isaaclab_pipeline.grasp_loaded_hint.detached_snapshot',return_value=SimpleNamespace(finished=set())):
                hint=start_loaded_hint(task,choice)
            self.assertFalse(hint.done());self.assertIs(task.source_loaded_hint,hint)
            self.assertEqual(len(task.loaded_hint_requests),1)
            choice['pose'][0,3]=1.
            self.assertEqual(executor.submit.call_args.args[3]['pose'][0,3],0.)

    def test_explicit_precommit_does_not_start_a_duplicate_loaded_hint(self):
        task=SimpleNamespace(args=SimpleNamespace(piper_precommit_delivery=True))
        self.assertIsNone(start_loaded_hint(task,dict(planning_implementation='PiperSelectionRuntime')))

    def test_busy_loaded_queue_does_not_block_next_pick_queue(self):
        release=threading.Event();entered=threading.Event()
        with tempfile.TemporaryDirectory() as directory,ThreadPoolExecutor(max_workers=1) as next_queue,ThreadPoolExecutor(max_workers=1) as loaded_queue:
            (Path(directory)/'loaded_hint').mkdir()
            def blocking_refinement():
                entered.set();release.wait(2.)
            loaded_queue.submit(blocking_refinement)
            self.assertTrue(entered.wait(1.))
            task=SimpleNamespace(args=SimpleNamespace(),planning_executor=next_queue,
                planning_resources_future=object(),loaded_hint_executor=loaded_queue,
                loaded_hint_resources_future=object(),loaded_hint_requests=[],cycle_dir=Path(directory),
                boxes=lambda:[],frame=lambda:np.eye(4))
            choice=dict(planning_implementation='PiperSelectionRuntime',target=dict(name='parcel'),
                contact=SimpleNamespace(positions=np.zeros((2,6))),pose=np.eye(4))
            try:
                with patch('isaaclab_pipeline.grasp_loaded_hint.detached_snapshot',return_value=SimpleNamespace(finished=set())),patch('isaaclab_pipeline.grasp_loaded_hint.loaded_hint_query',return_value={}):
                    hint=start_loaded_hint(task,choice)
                    self.assertFalse(hint.done())
                    self.assertEqual(next_queue.submit(lambda:'next_ready').result(timeout=.5),'next_ready')
            finally:
                release.set()

    def test_unready_hint_never_blocks_or_starts_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            hint=ProgressiveLoadedHint(Future(),Future())
            task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=Path(directory))
            with patch('isaaclab_pipeline.grasp_piper_planning.bind_actual_loaded_preparation') as bind:
                self.assertIsNone(reuse_loaded_hint(task,dict(name='parcel')))
            bind.assert_not_called();self.assertFalse(hint.consumed.is_set())

    def test_initial_hint_reuses_the_actual_state_binding_then_stops_refinement(self):
        with tempfile.TemporaryDirectory() as directory:
            initial=Future();cached=dict(target='parcel',preparation={})
            initial.set_result(dict(ok=True,target='parcel',prepared_route=cached,hint_stage='initial'))
            hint=ProgressiveLoadedHint(Future(),initial)
            task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=Path(directory))
            target=dict(name='parcel')
            with patch('isaaclab_pipeline.grasp_piper_planning.bind_actual_loaded_preparation',
                    return_value=('curve',7)) as bind:
                self.assertEqual(reuse_loaded_hint(task,target),('curve',7))
            self.assertEqual(bind.call_args.args[:3],(task,cached,target))
            self.assertTrue(hint.consumed.is_set());self.assertFalse(hint.final_future.done())

    def test_actual_binding_failure_does_not_report_a_hint_as_consumed_or_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            initial=Future();initial.set_result(dict(ok=True,target='parcel',
                prepared_route=dict(target='parcel',preparation={})))
            hint=ProgressiveLoadedHint(Future(),initial)
            hint.planning_cancel=threading.Event()
            task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=Path(directory))
            with patch('isaaclab_pipeline.grasp_piper_planning.bind_actual_loaded_preparation',return_value=None):
                self.assertIsNone(reuse_loaded_hint(task,dict(name='parcel')))
            self.assertFalse(hint.consumed.is_set())
            self.assertIsNone(task.source_loaded_hint)
            self.assertFalse(hint.final_future.done())
            self.assertTrue(hint.planning_cancel.is_set())

    def test_live_pick_submits_the_hint_before_any_approach_playback(self):
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'isaaclab_pipeline/grasp_execution.py').read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='pick')
        calls=[node for node in ast.walk(method) if isinstance(node,ast.Call)]
        submit=next(node for node in calls if isinstance(node.func,ast.Name) and node.func.id=='start_loaded_hint')
        approach=next(node for node in calls if isinstance(node.func,ast.Attribute) and node.func.attr=='playback')
        self.assertLess(submit.lineno,approach.lineno)


if __name__=='__main__':unittest.main()
