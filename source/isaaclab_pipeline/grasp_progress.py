"""Durable task phases: a stationary robot must not look like silent failure."""
import json
from pathlib import Path
import time


class TaskProgress:
    def __init__(self,out,render=None):
        self.out=Path(out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.started=time.perf_counter()
        self.last_emit=0.
        self.stage=None
        self.render=render

    def emit(self,stage,**details):
        now=time.perf_counter()
        if stage==self.stage and now-self.last_emit<1.:
            return
        self.stage=stage;self.last_emit=now
        report=dict(stage=stage,elapsed_wall_s=now-self.started,**details)
        payload=json.dumps(report)
        (self.out/'task_progress.json').write_text(payload+'\n')
        with (self.out/'task_progress.jsonl').open('a') as stream:
            stream.write(payload+'\n')
        print('GRASP_PROGRESS:'+payload,flush=True)
        if self.render is not None:
            self.render()


def report_progress(task,stage,**details):
    progress=getattr(task,'progress',None)
    if progress is not None:
        progress.emit(stage,**details)
