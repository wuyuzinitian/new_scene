from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch
import numpy as np
from isaaclab_pipeline.grasp_loaded_hint import cancel_pending_loaded_hint
from isaaclab_pipeline.lookahead import ProgressiveLoadedHint


def test_enabled_policy_retains_pending_future_for_source_late_handoff(tmp_path,monkeypatch):
    import threading
    from isaaclab_pipeline.grasp_loaded_hint import retain_pending_loaded_hint
    monkeypatch.setenv('GRASP_RETAIN_PENDING_LOADED_HINT','1')
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.planning_cancel=threading.Event()
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path,piper_runtime=Mock())
    retain_pending_loaded_hint(task,dict(name='parcel_00'))
    assert task.source_loaded_hint is hint
    assert not hint.final_future.cancelled() and not hint.planning_cancel.is_set()
    assert not hint.consumed.is_set()
    task.piper_runtime.assert_not_called()


def test_retained_future_can_publish_after_contact(tmp_path,monkeypatch):
    monkeypatch.setenv('GRASP_RETAIN_PENDING_LOADED_HINT','1')
    from isaaclab_pipeline.grasp_loaded_hint import retain_pending_loaded_hint
    from isaaclab_pipeline.lookahead import completed_loaded_route
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path)
    retain_pending_loaded_hint(task,dict(name='parcel_00'))
    prepared=dict(target='parcel_00')
    hint.initial_future.set_result(dict(ok=True,target='parcel_00',prepared_route=prepared))
    assert completed_loaded_route(task.source_loaded_hint,'parcel_00')[0] is prepared


def test_losing_prediction_retires_only_after_checked_actual_route(tmp_path,monkeypatch):
    monkeypatch.setenv('GRASP_RETAIN_PENDING_LOADED_HINT','1')
    import threading
    from isaaclab_pipeline.grasp_loaded_hint import (retain_pending_loaded_hint,
        retire_loaded_hint_after_actual_route)
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.planning_cancel=threading.Event()
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path)
    retain_pending_loaded_hint(task,dict(name='parcel_00'))
    assert not hint.planning_cancel.is_set()
    retire_loaded_hint_after_actual_route(task,dict(name='parcel_00'))
    assert hint.planning_cancel.is_set() and hint.consumed.is_set()
    assert hint.final_future.cancelled()


def test_completed_initial_loaded_query_is_retained_without_waiting(tmp_path):
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.initial_future.set_result(dict(ok=True,target='parcel_00',prepared_route={'target':'parcel_00'}))
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path,piper_runtime=Mock())
    cancel_pending_loaded_hint(task,dict(name='parcel_00'))
    task.piper_runtime.assert_not_called()
    assert task.source_loaded_hint is hint
    assert hint.initial_future.done() and not hint.consumed.is_set()


def test_other_payload_hint_does_not_block_or_bind(tmp_path):
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_01'
    runtime=Mock()
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path,piper_runtime=runtime)
    cancel_pending_loaded_hint(task,dict(name='parcel_00'))
    runtime.assert_not_called()


def test_pending_hint_is_cancelled_immediately_before_actual_state_fallback(tmp_path):
    import threading
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.planning_cancel=threading.Event()
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path,piper_runtime=Mock())
    cancel_pending_loaded_hint(task,dict(name='parcel_00'))
    assert task.source_loaded_hint is None and hint.planning_cancel.is_set()
    task.piper_runtime.assert_not_called()
    assert hint.final_future.cancelled()


def test_prestart_uses_future_world_and_is_adopted_without_a_second_query(tmp_path,monkeypatch):
    monkeypatch.setenv('GRASP_PRESTART_NEXT_LOADED_HINT','1')
    from isaaclab_pipeline.grasp_loaded_hint import prestart_loaded_hint,start_loaded_hint
    snapshot=SimpleNamespace(finished={2})
    executor=SimpleNamespace(submit=Mock(return_value=Future()))
    task=SimpleNamespace(args=SimpleNamespace(),loaded_hint_executor=executor,
        loaded_hint_resources_future=object(),planning_executor=object(),
        loaded_hint_requests=[],cycle_dir=tmp_path,attached=3)
    choice=dict(planning_implementation='PiperSelectionRuntime',target=dict(name='parcel_00',index=0),
        candidate=17,perception_predictions='/saved/frame.npz',pose=np.eye(4),
        contact=SimpleNamespace(positions=np.zeros((2,6))))
    future_boxes=[dict(name='future_world')]
    result=dict(choice=choice,boxes=future_boxes,frame=np.eye(4),directory=str(tmp_path))
    with patch('isaaclab_pipeline.grasp_loaded_hint.detached_snapshot',return_value=snapshot) as detached:
        prestart_loaded_hint(task,result)
        prestart_loaded_hint(task,result)
    executor.submit.assert_called_once()
    assert detached.call_args.args[2] is future_boxes
    assert snapshot.source_loaded_hint is None and snapshot.finished=={2,3}
    hint=task.prestarted_loaded_hint['hint']
    task.attached=None
    assert start_loaded_hint(task,choice) is hint
    executor.submit.assert_called_once()
    assert task.source_loaded_hint is hint and task.prestarted_loaded_hint is None


def test_speculative_next_transfer_is_disabled_by_default(monkeypatch):
    from isaaclab_pipeline.grasp_loaded_hint import prestart_loaded_hint,maybe_prestart_loaded_hint
    monkeypatch.delenv('GRASP_PRESTART_NEXT_LOADED_HINT',raising=False)
    task=SimpleNamespace()
    prestart_loaded_hint(task,{})
    maybe_prestart_loaded_hint(task)
    assert not vars(task)


def test_unsuccessful_initial_hint_does_not_wait_for_final(tmp_path):
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.initial_future.set_result(dict(ok=False))
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path,piper_runtime=Mock())
    cancel_pending_loaded_hint(task,dict(name='parcel_00'))
    assert task.source_loaded_hint is None and hint.final_future.cancelled()
    task.piper_runtime.assert_not_called()


def test_speculative_refinement_stops_before_measured_validation(tmp_path):
    import threading
    from isaaclab_pipeline.grasp_loaded_hint import reuse_loaded_hint
    hint=ProgressiveLoadedHint(Future(),Future());hint.target_name='parcel_00'
    hint.refinement_stop=threading.Event()
    hint.initial_future.set_result(dict(ok=True,target='parcel_00',prepared_route={'target':'parcel_00'}))
    task=SimpleNamespace(source_loaded_hint=hint,cycle_dir=tmp_path)
    def bind(*args):
        assert hint.refinement_stop.is_set() and not hint.consumed.is_set()
        return ('checked_curve',3)
    with patch('isaaclab_pipeline.grasp_piper_planning.bind_actual_loaded_preparation',side_effect=bind):
        assert reuse_loaded_hint(task,dict(name='parcel_00'))==('checked_curve',3)
