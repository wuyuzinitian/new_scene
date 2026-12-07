"""Observe process-wide Python GC pauses without changing collection policy."""
import gc
import resource
from threading import get_ident
from time import perf_counter


class GCPauseProfile:
    def __init__(self, stage=lambda: None):
        self.events = []
        self.stage = stage
        self.pending = None
        self.callback = self._observe
        gc.callbacks.append(self.callback)

    def _observe(self, phase, info):
        now = perf_counter()
        if phase == 'start':
            self.pending = (now, get_ident(), self.stage())
        elif phase == 'stop' and self.pending is not None:
            started, thread, stage = self.pending
            self.pending = None
            self.events.append(dict(started_monotonic_s=started, wall_s=now-started,
                thread=thread, stage=stage, generation=info['generation'],
                collected=info.get('collected'), uncollectable=info.get('uncollectable')))

    def close(self):
        if self.callback in gc.callbacks:
            gc.callbacks.remove(self.callback)


class TaskGCState:
    """Freeze the warmed persistent graph, not newly allocated task objects."""
    def __init__(self):
        self.owned = False
        self.report = {'mode': 'external_gc_policy_unchanged', 'restored': False}

    def begin(self):
        started = perf_counter()
        self.report['peak_host_rss_bytes_before'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        self.report['previously_frozen_objects'] = gc.get_freeze_count()
        self.report['automatic_collection_enabled'] = gc.isenabled()
        if gc.isenabled() and not self.report['previously_frozen_objects']:
            gc.collect(2)
            gc.freeze()
            self.owned = True
            self.report.update(mode='frozen_warmed_graph_normal_dynamic_collection',
                               frozen_objects=gc.get_freeze_count())
        self.report['pre_task_preparation_wall_s'] = perf_counter()-started

    def close(self):
        if self.owned:
            gc.unfreeze()
            self.owned = False
            self.report['restored'] = True
        self.report['peak_host_rss_bytes_after'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
