import os
from pathlib import Path
import shlex
import subprocess
import unittest


class GraspGenGuiLauncherTests(unittest.TestCase):
    script=Path(__file__).resolve().parents[1]/'scripts/run_graspgen_sort_piper_gui.sh'

    def launch(self,*arguments):
        return subprocess.run(['bash',str(self.script),'--print-command',*arguments],
            text=True,capture_output=True,timeout=5,env=dict(os.environ,GRASP_PERCEPTION_BACKEND='graspnet'))

    def test_scaled_pure_grasp_command_keeps_shared_source_profile(self):
        result=self.launch();self.assertEqual(result.returncode,0,result.stderr)
        command=shlex.split(result.stdout)
        self.assertEqual(command[max(i for i,value in enumerate(command) if value=='--parcel-scale')+1],'.8')
        self.assertEqual(command[command.index('--piper-profile')+1],'source')
        self.assertNotIn('--parcel-reposition',command);self.assertNotIn('--headless',command)
        self.assertEqual(command[max(i for i,value in enumerate(command) if value=='--grasp-input-mode')+1],
            'official-filtered-batch')
        start=max(i for i,value in enumerate(command) if value=='--robot-base-offset-world')+1
        self.assertEqual([float(value) for value in command[start:start+3]],[-.05,.055,.30])
        self.assertIn('export GRASP_PERCEPTION_BACKEND=graspgen',self.script.read_text())

    def test_push_and_headless_flags_rejected(self):
        for flag in ('--parcel-reposition','--parcel-edge-push','--parcel-edge-access','--headless=1'):
            with self.subTest(flag=flag):self.assertEqual(self.launch(flag).returncode,2)

    def test_inference_mode_override_is_explicit_and_forwarded(self):
        result=self.launch('--grasp-input-mode','official-filtered-batch')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(shlex.split(result.stdout)[-2:],['--grasp-input-mode','official-filtered-batch'])
