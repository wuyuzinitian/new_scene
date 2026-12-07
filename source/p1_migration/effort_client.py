"""Persistent P1 torque checks in the existing Pinocchio environment."""

import os
import queue
import subprocess
import threading

from isaaclab_pipeline.perception_client import PerceptionWorkerClient, REPO_DIR


DYNAMICS_PYTHON = os.environ.get('P1_DYNAMICS_PYTHON', '/data1/conda_envs/piper_dynamics_py311/bin/python')


class EffortWorker(PerceptionWorkerClient):
    def __init__(self, urdf):
        self.urdf = urdf.resolve()
        self.request_timeout = 20.
        self.sequence = 0
        self.process = subprocess.Popen(
            [DYNAMICS_PYTHON, '-m', 'p1_migration.approach_effort', str(self.urdf), '--worker'],
            cwd=REPO_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.output_queue = queue.Queue()
        self.output_thread = threading.Thread(target=self._pump_output, daemon=True)
        self.output_thread.start()
        try:
            if self._read(self.request_timeout).get('type') != 'ready':
                raise RuntimeError('P1 effort worker did not initialize')
        except BaseException:
            self.close()
            raise

    def screen(self, urdf, candidates, dt, loaded_plan=None):
        if urdf.resolve() != self.urdf:
            raise ValueError('P1 effort check requested a different robot')
        self.sequence += 1
        response = self.request(dict(id=str(self.sequence), candidates=str(candidates), dt=dt,
                                     loaded_plan=None if loaded_plan is None else str(loaded_plan)),
                                retry=False)
        if not response.get('ok'):
            raise RuntimeError(f"P1 effort check failed: {response['error']}")
        return response['results']

    def close(self):
        process = self.process
        if process is None:
            return
        super().close()
        try:
            process.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        self.output_thread.join(timeout=2.)
        process.stdin.close()
        process.stdout.close()
