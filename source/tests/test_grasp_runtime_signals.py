import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import numpy as np
import yaml

from isaaclab_pipeline.curobo_planner import load_portable_robot_config
from isaaclab_pipeline.grasp_execution import GraspSortingTask
from isaaclab_pipeline.grasp_piper_runtime import GraspPiperRuntime
from isaaclab_pipeline.piper_task_runtime import PiperTaskRuntime
from isaaclab_pipeline.grasp_runtime_signals import GraspRunInterrupted


class RuntimeInterruptContract(unittest.TestCase):
    def check_signal(self,signum):
        source=('import os,sys;from isaaclab_pipeline.grasp_runtime_signals import '
            'install_interrupt_handlers,GraspRunInterrupted,received_interrupt_signal\n'
            'install_interrupt_handlers()\ntry:\n'
            f' os.kill(os.getpid(),{int(signum)})\n'
            'except GraspRunInterrupted as error:\n assert received_interrupt_signal()==error.signal_number\n sys.exit(128+error.signal_number)\n')
        result=subprocess.run([sys.executable,'-c',source],capture_output=True,text=True,timeout=10.)
        self.assertEqual(result.returncode,128+int(signum),result.stderr)

    def test_sigint_is_not_a_successful_exit(self):self.check_signal(signal.SIGINT)

    def test_sigterm_is_not_a_successful_exit(self):self.check_signal(signal.SIGTERM)

    def test_task_interrupt_records_incomplete_state(self):
        with tempfile.TemporaryDirectory() as directory:
            task=SimpleNamespace(assets=list(range(8)),finished=set(),args=SimpleNamespace(max_picks=8),
                out=Path(directory),acquire_choice=Mock(side_effect=GraspRunInterrupted(signal.SIGINT)),
                stop_arm=Mock(),frame=lambda:np.eye(4),conveyor=SimpleNamespace(records=[],failures=[]))
            runtime=GraspPiperRuntime.__new__(GraspPiperRuntime)
            runtime.task=task;runtime.out_dir=task.out
            runtime.pick_rows=[];runtime.failures=[];runtime.diagnostic_futures=[]
            runtime.diagnostic_executor=SimpleNamespace(shutdown=Mock())
            task.piper_runtime=lambda:runtime
            with patch.object(PiperTaskRuntime,'run',side_effect=GraspRunInterrupted(signal.SIGINT)):
                with self.assertRaises(GraspRunInterrupted):GraspSortingTask.run(task)
            report=json.loads((task.out/'run_summary.json').read_text())
            self.assertFalse(report['task_closed_loop'])
            self.assertTrue(report['interrupted'])
            self.assertEqual(report['error_type'],'GraspRunInterrupted')
            task.stop_arm.assert_called_once()


class AlternateCollisionConfigContract(unittest.TestCase):
    def test_relocation_preserves_selected_sphere_file_not_default_cover(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'alternate.yml'
            path.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=dict(
                collision_spheres='/old/server/piper_grasp_convex_clipped_spheres.yml')))))
            loaded=load_portable_robot_config(path)['robot_cfg']['kinematics']
            self.assertEqual(loaded['collision_spheres'],str(path.parent/'piper_grasp_convex_clipped_spheres.yml'))

    def test_embedded_spheres_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'embedded.yml';spheres=dict(link1=[dict(center=[0.,0.,0.],radius=.01)])
            path.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=dict(collision_spheres=spheres)))))
            self.assertEqual(load_portable_robot_config(path)['robot_cfg']['kinematics']['collision_spheres'],spheres)


if __name__=='__main__':unittest.main()
