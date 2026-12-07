from concurrent.futures import CancelledError
from threading import Event
from types import SimpleNamespace

import pytest

from p1_migration import online_probe
from p1_migration.online_loop import replace_stale_prefetch


@pytest.mark.parametrize('cancelled_before_start', [False, True])
def test_stale_prefetch_requests_stop_then_captures_before_join(cancelled_before_start):
    stop = Event()
    calls = []

    def cancel():
        assert stop.is_set()
        calls.append('cancel')
        return cancelled_before_start

    pending = SimpleNamespace(cancel=cancel, result=lambda: calls.append('join'))
    timing = replace_stale_prefetch(pending, stop, lambda: calls.append('capture'))
    assert calls == (['cancel', 'capture'] if cancelled_before_start else ['cancel', 'capture', 'join'])
    assert timing['stale_prefetch_replacement_wall_s'] >= timing['stale_prefetch_join_wall_s']


def test_stale_inflight_inference_is_drained_without_planning(tmp_path):
    (tmp_path / 'perception_request.json').write_text('{}')
    stop = Event()

    def request(_request, *, retry):
        assert not retry and not stop.is_set()
        stop.set()
        return {}

    def check_cancelled():
        if stop.is_set():
            raise CancelledError()

    with pytest.raises(CancelledError):
        online_probe.prepare(tmp_path, tmp_path, .01, SimpleNamespace(request=request), 0., 0.,
                             check_cancelled=check_cancelled)
    assert not (tmp_path / 'online_plan_timing.json').exists()
