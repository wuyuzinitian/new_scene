"""GraspGen protocol adapter around Piper's persistent perception client."""
import os
from pathlib import Path
import queue
import shutil
import subprocess
import threading

from .perception_client import PerceptionWorkerClient,PREFIX

ROOT=Path(__file__).resolve().parents[1]


def process_launch_spec(command,env):
    """Same CPU isolation, nice and thread policy as PerceptionWorkerClient.start."""
    command=list(command);env=dict(env)
    cpu_set=env.get('DIFFUSION_SUCTION_CPUSET','').strip()
    if cpu_set and shutil.which('taskset'):command=['taskset','--cpu-list',cpu_set,*command]
    nice_value=env.get('DIFFUSION_SUCTION_NICE','5').strip()
    if nice_value and shutil.which('nice'):command=['nice','-n',nice_value,*command]
    threads=env.get('DIFFUSION_SUCTION_CPU_THREADS','4')
    for key,value in (('OMP_NUM_THREADS',threads),('MKL_NUM_THREADS',threads),
            ('OPENBLAS_NUM_THREADS','1'),('NUMEXPR_NUM_THREADS',threads)):
        env.setdefault(key,value)
    return command,env,dict(cpu_set=cpu_set or None,nice=int(nice_value) if nice_value else 0,
        cpu_threads=int(threads))


class GraspWorker(PerceptionWorkerClient):
    def __init__(self,out):
        self.log=(Path(out)/'grasp_worker.log').open('w')
        self.startup_timeout=180.;self.request_timeout=60.
        self.process=None;self.output_queue=None;self.output_thread=None;self.ready=None
        try:self.start()
        except BaseException:
            self.close();raise

    def _close_process(self):
        process=self.process;thread=self.output_thread
        super().close()
        if process is not None:
            try:process.wait(timeout=5.)
            except subprocess.TimeoutExpired:
                process.kill();process.wait(timeout=5.)
        # Drain the old pump before replacing its queue during a restart.
        if thread is not None:thread.join(timeout=2.)

    def start(self):
        self._close_process()
        env=os.environ.copy()
        repo=env.get('P1_GRASPGEN_REPO','/data1/external_repos/GraspGen')
        env.update(PYTHONNOUSERSITE='1',PYTHONPATH=os.pathsep.join((str(ROOT),repo)))
        env.setdefault('SAM3_TRT_ENGINE','/data1/sam3_trt_cache/piper_four_prompts/sam3_fp16_scores.plan')
        command,env,resources=process_launch_spec([
            env.get('P1_GRASPGEN_PYTHON','/data1/conda_envs/graspgen/bin/python'),
            '-m','isaaclab_pipeline.grasp_perception'],env)
        self.process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
        self.output_queue=queue.Queue()
        self.output_thread=threading.Thread(target=self._pump_output,daemon=True)
        self.output_thread.start()
        self.ready=self._read(self.startup_timeout)
        if self.ready.get('type')!='ready':raise RuntimeError(f'Grasp worker startup failed: {self.ready}')
        self.ready.update(resources)
        self.ready.update(actual_cpu_set=sorted(os.sched_getaffinity(self.process.pid)),
            actual_nice=os.getpriority(os.PRIO_PROCESS,self.process.pid))

    def _pump_output(self):
        process=self.process;output=self.output_queue
        for line in process.stdout:
            if line.startswith('GRASP_JSON:'):
                output.put(PREFIX+line[len('GRASP_JSON:'):])
            else:self.log.write(line);self.log.flush()
        output.put(None)

    def request(self,request,retry=True):
        result=super().request(request,retry=retry)
        if not result.get('ok'):raise RuntimeError(f'Grasp perception failed: {result}')
        return result

    def close(self):
        self._close_process()
        self.log.close()
