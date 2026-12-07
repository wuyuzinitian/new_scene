from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from isaaclab_pipeline.grasp_open_overlap import finish_open_overlap, repair_query


class OpeningOverlapTests(unittest.TestCase):
    def test_adopted_frame_cannot_resubmit_loaded_hint(self):
        from isaaclab_pipeline.grasp_loaded_hint import maybe_prestart_loaded_hint
        task=SimpleNamespace(active_cycle=3,pending_perception=dict(valid=True,cycle=3))
        with patch.dict('os.environ',GRASP_PRESTART_NEXT_LOADED_HINT='1'), patch(
                'isaaclab_pipeline.grasp_loaded_hint.prestart_loaded_hint') as submit:
            maybe_prestart_loaded_hint(task)
        submit.assert_not_called()

    def pending(self, directory, result=None, ready=True):
        future = Future()
        if ready:
            future.set_result(result)
        return dict(future=future, cancel=threading.Event(), q=np.zeros(6),
            directory=Path(directory))

    def test_never_wait_for_unfinished_query(self):
        with tempfile.TemporaryDirectory() as d:
            pending=self.pending(d,ready=False)
            self.assertIsNone(finish_open_overlap(SimpleNamespace(q=lambda:np.zeros(6)),pending))
            self.assertTrue(pending['cancel'].is_set())
            self.assertTrue(pending['future'].cancelled())

    def test_repaired_choice_is_only_a_proposal(self):
        choice=dict(candidate=7)
        with tempfile.TemporaryDirectory() as d:
            pending=self.pending(d,dict(choice=choice,original_curve_check=dict(passed=False)))
            self.assertIs(finish_open_overlap(SimpleNamespace(q=lambda:np.zeros(6)),pending),choice)
            self.assertIn('"execution_authorized": false',(Path(d)/'adoption.json').read_text())

    def test_changed_start_discards_proposal(self):
        with tempfile.TemporaryDirectory() as d:
            pending=self.pending(d,dict(choice=dict(candidate=7)))
            self.assertIsNone(finish_open_overlap(SimpleNamespace(q=lambda:np.ones(6)),pending))

    def test_worker_failure_retains_original_adoption(self):
        with tempfile.TemporaryDirectory() as d:
            pending=self.pending(d,ready=False)
            pending['future'].set_exception(RuntimeError('test worker failure'))
            self.assertIsNone(finish_open_overlap(SimpleNamespace(q=lambda:np.zeros(6)),pending))

    def query(self, proof):
        resources=Future();resources.set_result(SimpleNamespace(planner=SimpleNamespace(model_provenance={})))
        snapshot=SimpleNamespace(planning_cancel=threading.Event(),expected_model_provenance={},
            sync_world=Mock(),select=Mock(return_value=dict(candidate=8)),
            planner=SimpleNamespace(check_execution_curve=Mock(return_value=proof)))
        choice=dict(pregrasp=SimpleNamespace(positions=np.repeat(np.arange(3.)[:,None],6,axis=1)),
            contact=SimpleNamespace(positions=np.repeat(np.arange(2.,5.)[:,None],6,axis=1)))
        with patch('isaaclab_pipeline.grasp_open_overlap.bind_planning_resources'):
            result=repair_query(resources,snapshot,choice,{})
        return snapshot,result

    def test_clear_route_does_not_start_new_selection(self):
        snapshot,result=self.query(dict(passed=True))
        snapshot.select.assert_not_called()
        self.assertIsNone(result['choice'])

    def test_invalid_other_obstacle_route_reselects(self):
        snapshot,result=self.query(dict(passed=False,reason='other_obstacle_or_self_collision'))
        snapshot.select.assert_called_once()
        self.assertEqual(result['choice']['candidate'],8)

    def test_release_contact_repair_remains_original_policy(self):
        snapshot,_=self.query(dict(passed=False,reason='release_contact'))
        snapshot.select.assert_not_called()
