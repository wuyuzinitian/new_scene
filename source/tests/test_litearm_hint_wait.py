from concurrent.futures import Future
from types import SimpleNamespace

from litearm_migration import hint_wait


def test_window_releases_on_completion_or_timeout(monkeypatch):
    now = [10.]
    monkeypatch.setattr(hint_wait.time, 'perf_counter', lambda: now[0])
    hint = Future()
    window = hint_wait._HintWindow(hint, 1.)
    assert not window.done()
    now[0] = 11.
    assert window.done() and not window.result() and not hint.cancelled()
    hint.set_result({})
    assert hint_wait._HintWindow(hint, 1.).result()


def test_different_target_never_waits(monkeypatch):
    monkeypatch.setenv('LITEARM_LOADED_HINT_WAIT_S', '1')
    hint = SimpleNamespace(target_name='parcel_00')
    assert hint_wait.wait_for_loaded_hint(None, {'name': 'parcel_01'}, hint) == {}


def test_unbounded_window_keeps_waiting_after_old_deadline(monkeypatch):
    now = [0.]
    monkeypatch.setattr(hint_wait.time, 'perf_counter', lambda: now[0])
    hint = Future()
    window = hint_wait._HintWindow(hint, -1.)
    now[0] = 60.
    assert not window.done()
    hint.set_exception(RuntimeError('explicit worker failure'))
    assert window.done() and window.result()
