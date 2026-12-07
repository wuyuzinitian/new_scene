"""Client for the persistent Diffusion-Suction worker."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


PREFIX = "DS_JSON:"
REPO_DIR = Path(__file__).resolve().parents[1]


class PerceptionWorkerClient:
    def __init__(
        self,
        checkpoint,
        python=None,
        startup_timeout=180.0,
        request_timeout=60.0,
    ):
        self.python = Path(
            python
            or os.environ.get(
                "DIFFUSION_SUCTION_PYTHON",
                "/data1/conda_envs/diffusion_suction/bin/python",
            )
        )
        self.checkpoint = Path(checkpoint)
        self.startup_timeout = float(startup_timeout)
        self.request_timeout = float(request_timeout)
        self.process = None
        self.output_queue = None
        self.output_thread = None
        self.ready = None
        self.start()

    def start(self):
        self.close()
        command = [
            str(self.python),
            str(REPO_DIR / "isaaclab_pipeline" / "perception_worker.py"),
            "--checkpoint",
            str(self.checkpoint),
        ]
        cpu_set = os.environ.get("DIFFUSION_SUCTION_CPUSET", "").strip()
        if cpu_set and shutil.which("taskset"):
            command = ["taskset", "--cpu-list", cpu_set, *command]
        nice_value = os.environ.get("DIFFUSION_SUCTION_NICE", "5").strip()
        if nice_value and shutil.which("nice"):
            command = ["nice", "-n", nice_value, *command]
        worker_env = os.environ.copy()
        worker_threads = worker_env.get("DIFFUSION_SUCTION_CPU_THREADS", "4")
        worker_env.setdefault("OMP_NUM_THREADS", worker_threads)
        worker_env.setdefault("MKL_NUM_THREADS", worker_threads)
        worker_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        worker_env.setdefault("NUMEXPR_NUM_THREADS", worker_threads)
        self.process = subprocess.Popen(
            command,
            cwd=REPO_DIR,
            env=worker_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        self.output_queue = queue.Queue()
        self.output_thread = threading.Thread(target=self._pump_output, daemon=True)
        self.output_thread.start()
        self.ready = self._read(self.startup_timeout)
        if self.ready.get("type") != "ready":
            raise RuntimeError(f"perception worker failed to start: {self.ready}")
        self.ready["cpu_set"] = cpu_set or None
        self.ready["nice"] = int(nice_value) if nice_value else 0
        self.ready["cpu_threads"] = int(worker_threads)

    def _pump_output(self):
        if self.process is None or self.process.stdout is None:
            return
        for line in self.process.stdout:
            self.output_queue.put(line.rstrip("\n"))
        self.output_queue.put(None)

    def _read(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.output_queue.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                break
            if line is None:
                raise RuntimeError(f"perception worker exited with {self.process.poll()}")
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX) :])
            print(f"[diffusion] {line}", file=sys.stderr, flush=True)
        raise TimeoutError(f"perception worker timed out after {timeout:.1f}s")

    def request(self, payload, retry=True):
        self.submit(payload)
        return self.receive(payload, retry=retry)

    def submit(self, payload):
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("perception worker is not running")
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()

    def receive(self, payload, retry=True):
        try:
            response = self._read(float(payload.get("timeout", self.request_timeout)))
            if response.get("id") != str(payload["id"]):
                raise RuntimeError(f"perception response id mismatch: {response}")
            return response
        except (BrokenPipeError, RuntimeError, TimeoutError):
            if not retry:
                raise
            self.start()
            self.submit(payload)
            return self.receive(payload, retry=False)

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                if self.process.stdin is not None:
                    self.process.stdin.write(
                        json.dumps({"id": "shutdown", "command": "shutdown"}) + "\n"
                    )
                    self.process.stdin.flush()
                self.process.wait(timeout=5)
            except Exception:
                self.process.terminate()
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
